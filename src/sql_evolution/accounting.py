"""Execution-level accounting, preserving unknown and partial provider usage."""
import json
import math
from pathlib import Path
import re
from sql_evolution.datasets import read, save


def execution_usage(result):
    usage = result.get('usage', {})
    subtotal = usage.get('cost', {}).get('total')
    complete = (subtotal is not None and usage.get('cost_complete', True)
                and result.get('status') == 'completed' and not result.get('usage_partial'))
    return {'usage': usage, 'usage_status': 'complete' if complete else 'partial_or_unknown',
            'cost_usd': subtotal if complete else None, 'known_cost_usd': subtotal or 0,
            'cost_status': 'known' if complete else 'unknown'}


def execution_record(directory, meta):
    path = directory / 'result.json'
    if not path.exists():
        path=directory/'pi/result.json'
    try:
        result = read(path) if path.exists() else {}
    except json.JSONDecodeError:
        result = {'status':'uncertain','usage_partial':True}
    # Recover partial usage directly from RPC events, never from batch summaries.
    from sql_evolution.pi import _recover_usage
    events_dir=directory/"pi" if (directory/"pi/events.jsonl").exists() else directory
    _recover_usage(events_dir, result)
    sql_calls = 0
    for name in ('sql-tools.jsonl', 'generator-tools.jsonl'):
        log = directory/name
        if not log.exists():
            log=directory/'pi'/name
        if log.exists():
            for line in log.read_text().splitlines():
                try:
                    event=json.loads(line)
                except json.JSONDecodeError:
                    continue
                sql_calls += event.get('sql_requests', int(event.get('tool') in ('execute_sql','submit_sql')))
    return {**meta, 'status': result.get('status', 'uncertain'),
        **execution_usage(result),
        'trace_id': result.get('trace_id'), 'artifact_path': str(directory),
        'tool_calls': result.get('tool_calls', 0), 'sql_calls':sql_calls,
        'model_calls_observed': result.get('turns', 0)}


def collect(root, *, publish=True):
    records = []
    seen = set()
    for marker in sorted(root.rglob('execution.json')):
        meta = read(marker)
        if meta["execution_id"] in seen:
            raise ValueError("Duplicate execution ID in ledger")
        seen.add(meta["execution_id"])
        records.append(execution_record(marker.parent, meta))
    if publish:
        save(root / 'ledger.json', records)
    return records


def token_breakdown(records):
    return {
        name: sum(r.get('usage', {}).get(key, 0) for r in records)
        for name, key in (('input', 'input'), ('output', 'output'),
                          ('cache_read', 'cacheRead'), ('cache_write', 'cacheWrite'))
    }


def elapsed_seconds(records):
    """Time from first execution start to last finish, including gaps and parallel work."""
    if not records:
        return 0
    first_start, last_finish = math.inf, -math.inf
    for record in records:
        start, duration = record.get('started_at'), record.get('duration_seconds')
        if start is None or duration is None or duration < 0:
            return None
        first_start = min(first_start, start)
        last_finish = max(last_finish, start + duration)
    return last_finish - first_start


def totals(records):
    known = math.fsum(r.get('known_cost_usd', r.get('cost_usd') or 0) for r in records)
    unknown = sum(r.get('cost_usd') is None for r in records)
    worker_seconds = sum(r.get('duration_seconds') or 0 for r in records)
    return {'cost_usd': None if unknown else known, 'known_cost_usd': known,
            'unknown_executions': unknown, 'executions': len(records),
            'tokens': sum(r.get('usage', {}).get('totalTokens', 0) for r in records),
            'token_breakdown': token_breakdown(records),
            'model_calls_observed': sum(r.get('model_calls_observed', 0) for r in records),
            'wall_seconds': worker_seconds, 'worker_seconds': worker_seconds,
            'elapsed_seconds': elapsed_seconds(records),
            'sql_calls': sum(r.get('sql_calls', 0) for r in records)}


def _repeated_stage(record, attempt_field, directory_pattern):
    attempt = record.get(attempt_field)
    if attempt is not None:
        return attempt > 1
    # Older runners wrote zero-based stage numbers only in the execution's parent directory.
    stage_dir = Path(record.get('artifact_path') or '').parent.name
    match = re.fullmatch(directory_pattern, stage_dir)
    return match is not None and int(match[1]) > 0


def retry_costs(records):
    """Classify each additional execution once, even if its logical stage also retried."""
    groups = {kind: [] for kind in ('execution_retry', 'review_retry', 'generation_retry')}
    repairs = []
    for record in records:
        phase = record.get('phase')
        if phase == 'generation_repair':
            repairs.append(record)
        if record.get('attempt', 1) > 1:
            groups['execution_retry'].append(record)
        elif phase == 'semantic_validation' and _repeated_stage(
                record, 'review_attempt', r'(?:solve|critique|reviewer-[0-9a-f]+)-(\d+)'):
            groups['review_retry'].append(record)
        elif phase == 'generation' and _repeated_stage(record, 'generation_attempt', r'generation-(\d+)'):
            groups['generation_retry'].append(record)
    return {'retry_cost': totals([record for group in groups.values() for record in group]),
            'retry_cost_by_kind': {kind: totals(group) for kind, group in groups.items()},
            'generation_repair_cost': totals(repairs)}
