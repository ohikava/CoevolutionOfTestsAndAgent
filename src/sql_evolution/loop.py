"""One measured development round and paired evaluation on generated candidates."""

import argparse
import asyncio
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
import time
from uuid import uuid4

from sql_evolution.agent import run_sample, task_message, validate_sql_context
from sql_evolution.artifacts import load_version, version_hash
from sql_evolution.generator import generate
from sql_evolution.optimizer import optimize, read_jsonl
from sql_evolution.pi import ROOT, run_role
from sql_evolution.sql_server import DatabaseService, DEFAULT_DATA

SYNTHETIC_METRIC = "synthetic-whole-row-multiset-v1"


def compare_rows(pred: dict, gold: dict) -> bool:
    """Strict column positions, NULLs and duplicate rows; ignore row order/aliases."""
    if pred['truncated'] or gold['truncated']:
        raise ValueError('Truncated results cannot be scored')
    rows = lambda r: Counter(json.dumps(row, ensure_ascii=False) for row in r['rows'])
    return len(pred['columns']) == len(gold['columns']) and rows(pred) == rows(gold)


async def run_synthetic(generation_dir: Path, *, agent_version: dict,
                        output_dir: Path, data_dir: Path = DEFAULT_DATA,
                        service_url: str = 'http://127.0.0.1:8000',
                        max_tool_calls: int = 20, max_turns: int = 12) -> dict:
    """Provisional scoring; only tasks, never reference metadata, enter solver context."""
    tasks = json.loads((generation_dir / 'tasks.json').read_text())
    references = json.loads((generation_dir / 'references.json').read_text())
    by_id = {c['instance_id']: c for c in references}
    if (not tasks or len(by_id) != len(references) or len(tasks) != len(by_id)
            or {t['instance_id'] for t in tasks} != set(by_id)):
        raise ValueError('Tasks and references must match uniquely')
    context = json.loads((generation_dir / 'context.json').read_text())
    service = DatabaseService(data_dir)
    for db, digest in context['database_sha256'].items():
        if hashlib.sha256(service.paths[db].read_bytes()).hexdigest() != digest:
            raise ValueError('Synthetic database hash mismatch')
    # Execute references before spending solver tokens, independently of saved results.
    gold = {}
    for task in tasks:
        if set(task) != {'instance_id', 'db', 'question'}:
            raise ValueError('Solver tasks may contain only ID, database and question')
        ref = by_id[task['instance_id']]
        if task['db'] != ref['db'] or task['question'] != ref['question']:
            raise ValueError('Synthetic reference does not match task')
        gold[task['instance_id']] = service.query(task['db'], ref['reference_sql'], 1000, 10)
        if gold[task['instance_id']]['truncated']:
            raise ValueError('Truncated reference cannot be scored')
        validate_sql_context({'db': task['db'], 'url': service_url,
                              'max_tool_calls': max_tool_calls, 'max_turns': max_turns})
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / 'tasks.json').write_text(json.dumps(tasks, ensure_ascii=False, indent=2))
    (output_dir / 'agent-version.json').write_text(json.dumps(agent_version, ensure_ascii=False, indent=2))
    (output_dir / 'manifest.json').write_text(json.dumps({
        'generation_dir': str(generation_dir.resolve()), 'metric': SYNTHETIC_METRIC,
        'agent_version_sha256': version_hash(agent_version), 'database_sha256': context['database_sha256'],
        'max_tool_calls': max_tool_calls, 'max_turns': max_turns, 'sql_service': service_url,
        'semantic_status': 'provisional_generated_references'}, indent=2))
    started = time.monotonic()
    records = []
    summary = {'batch_dir': str(output_dir), 'metric': SYNTHETIC_METRIC,
               'semantic_status': 'provisional_generated_references', 'selected': len(tasks)}
    try:
        for task in tasks:
            task_id = task['instance_id']
            print(f"Synthetic {task_id}", flush=True)
            directory = output_dir / task_id
            message = task_message(task, data_dir) + f'\n\nBudget: {max_tool_calls} tool calls, {max_turns} assistant turns.'
            record = {'instance_id': task_id, 'score': None, 'status': 'evaluation_error'}
            try:
                result = await run_role('agent', message, run_dir=directory,
                    sql_context={'db': task['db'], 'url': service_url, 'max_tool_calls': max_tool_calls, 'max_turns': max_turns},
                    agent_version=agent_version)
                record.update(usage=result.get('usage', {}), turns=result.get('turns'), tool_calls=result.get('tool_calls'))
            except (ValueError, RuntimeError, OSError, TimeoutError) as exc:
                result_path = directory / 'result.json'
                if result_path.exists():
                    record['usage'] = json.loads(result_path.read_text()).get('usage', {})
                record.update(score=0, status='missing_submission', error=str(exc) or type(exc).__name__)
            else:
                try:
                    predicted = service.query(task['db'], result['answer'], 1000, 10)
                    matched = compare_rows(predicted, gold[task_id])
                    record.update(score=int(matched), status='correct' if matched else 'incorrect')
                except sqlite3.Error as exc:
                    record.update(score=0, status='execution_error', error=str(exc))
                except ValueError as exc:
                    record.update(error=str(exc))
            records.append(record)
            with (output_dir / 'evaluation.jsonl').open('a') as stream:
                stream.write(json.dumps(record, ensure_ascii=False) + '\n')
            print(f"  {record['status']}", flush=True)
    finally:
        scored = sum(r['score'] is not None for r in records)
        correct = sum(r['score'] == 1 for r in records)
        summary.update(finished=len(records), correct=correct, scored=scored,
            accuracy=correct / scored if scored else None,
            cost_usd=sum(r.get('usage', {}).get('cost', {}).get('total', 0) for r in records),
            total_tokens=sum(r.get('usage', {}).get('totalTokens', 0) for r in records),
            elapsed_seconds=round(time.monotonic() - started, 2))
        (output_dir / 'summary.json').write_text(json.dumps(summary, indent=2))
    return summary


async def run_cycle(*, output_dir: Path | None = None, batch_dir: Path | None = None,
                    data_dir: Path = DEFAULT_DATA, service_url: str = 'http://127.0.0.1:8000',
                    limit: int = 5, seed: int = 42, count: int = 3) -> dict:
    directory = (output_dir or ROOT / 'runs' / f'{datetime.now(timezone.utc):%Y%m%dT%H%M%S}-cycle-{uuid4().hex[:8]}').resolve()
    directory.mkdir(parents=True, exist_ok=False)
    report = {'run_dir': str(directory), 'status': 'running', 'seed': seed, 'synthetic_count': count}
    started = time.monotonic()
    try:
        if batch_dir is None:
            baseline = await run_sample(data_dir=data_dir, service_url=service_url, limit=limit,
                                        seed=seed, output_dir=directory / 'baseline')
            batch_dir = Path(baseline['batch_dir'])
        else:
            batch_dir = batch_dir.resolve()
            baseline = json.loads((batch_dir / 'summary.json').read_text())
        report['baseline'] = baseline
        optimization = await optimize(batch_dir, data_dir=data_dir, service_url=service_url,
                                      output_dir=directory / 'optimization')
        report['optimization'] = optimization
        if optimization['status'] != 'accepted':
            report['status'] = 'optimization_' + optimization['status']
            return report
        generation = await generate(directory / 'optimization', data_dir=data_dir,
            service_url=service_url, count=count, output_dir=directory / 'generation')
        report['generation'] = generation
        manifest = json.loads((batch_dir / 'manifest.json').read_text())
        versions = {'parent': load_version(batch_dir / 'agent-version.json'),
                    'candidate': load_version(directory / 'optimization/candidate.json')}
        report['synthetic'] = {}
        for name, version in versions.items():
            report['synthetic'][name] = await run_synthetic(directory / 'generation',
                agent_version=version, output_dir=directory / f'synthetic-{name}',
                data_dir=data_dir, service_url=service_url,
                max_tool_calls=manifest['max_tool_calls'], max_turns=manifest['max_turns'])
        before = {r['instance_id']: r for r in read_jsonl(directory / 'synthetic-parent/evaluation.jsonl')}
        after = read_jsonl(directory / 'synthetic-candidate/evaluation.jsonl')
        report['synthetic_paired'] = {
            'fixed': [r['instance_id'] for r in after if before[r['instance_id']]['score'] == 0 and r['score'] == 1],
            'regressed': [r['instance_id'] for r in after if before[r['instance_id']]['score'] == 1 and r['score'] == 0]}
        report['status'] = 'completed_provisional'
        return report
    except BaseException as exc:
        report.update(status='error', error=str(exc) or type(exc).__name__)
        raise
    finally:
        report['elapsed_seconds'] = round(time.monotonic() - started, 2)
        (directory / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch-dir', type=Path, help='Reuse a scored baseline batch')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--data-dir', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--service-url', default='http://127.0.0.1:8000')
    parser.add_argument('--limit', type=int, default=5)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--count', type=int, default=3)
    args = parser.parse_args()
    try:
        print(json.dumps(asyncio.run(run_cycle(**vars(args))), ensure_ascii=False, indent=2))
    except (ValueError, RuntimeError, OSError, TimeoutError, KeyError) as exc:
        print(f'Error: {exc}', file=sys.stderr)
        sys.exit(1)


if __name__ == '__main__':
    main()
