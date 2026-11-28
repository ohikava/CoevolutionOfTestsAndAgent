"""Resumable mixed-source batch evaluation; references never enter solver inputs."""
import asyncio
from collections import Counter
import json
import sqlite3
from pathlib import Path
from sql_evolution import agent
from sql_evolution.artifacts import version_hash
from sql_evolution.datasets import digest, read, save, solver_task, safe_id
from sql_evolution.diagnostics import fixture_original_diagnostic
from sql_evolution.evaluation import Evaluator, FIXTURE_METRIC, METRIC, SYNTHETIC_METRIC, compare_rows
from sql_evolution.progress import log_progress


class BatchEvaluationError(RuntimeError):
    """No valid score exists: keep the solver answer and retry local evaluation."""


def summary(records, provenance):
    def score(rows):
        valid = bool(rows) and all(r.get('score') in (0, 1) for r in rows)
        correct = sum(r.get('score') == 1 for r in rows)
        return dict(total=len(rows), correct=correct, accuracy=correct/len(rows) if valid else None,
                    valid=valid, metrics=sorted({r['metric'] for r in rows}))
    result = score(records)
    result['metric'] = 'mixed-source-diagnostic-v1'
    for source in ('original', 'synthetic'):
        result[source] = score([r for r in records if provenance[r['instance_id']]['source'] == source])
    spider = [r for r in records if r['metric'] == METRIC]
    def spider_counts(rows, key):
        return dict(Counter(r.get('diagnostics', {}).get('spider', {}).get(key, 'unavailable') for r in rows))
    result['diagnostics'] = {
        'spider_required_rows': spider_counts(spider, 'required_rows'),
        'spider_full_rows': spider_counts(spider, 'full_rows'),
        'spider_official_positive_full_rows': spider_counts([r for r in spider if r['score'] == 1], 'full_rows'),
        'fixture_original': dict(Counter(r.get('diagnostics', {}).get('fixture_original', 'unavailable')
                                        for r in records if r['metric'] == FIXTURE_METRIC)),
    }
    return result


async def run_batch(tasks, reference_store, *, output_dir, agent_version, data_dir,
                    service_url, execute, metadata=None, provenance=None,
                    max_tool_calls=100, max_turns=100, langfuse=False, cached=None, environment_hash=None, workers=4):
    if type(workers) is not int or not 1 <= workers <= 64:
        raise ValueError("workers must be an integer between 1 and 64")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tasks = [solver_task(t) for t in tasks]
    provenance = provenance or {t['instance_id']: {'source': 'original'} for t in tasks}
    ids={t['instance_id'] for t in tasks}
    if len(ids) != len(tasks) or set(provenance) != ids or not set(reference_store) <= ids:
        raise ValueError('Batch tasks, references and provenance must match uniquely')
    if any(provenance[i].get('review_status') != 'admitted' or provenance[i].get('source') != 'synthetic' for i in reference_store):
        raise ValueError('Unreviewed synthetic tasks cannot enter the experiment batch')
    manifest = {'agent_version_sha256': version_hash(agent_version),
                'tasks_sha256': digest(tasks), 'references_sha256':digest(reference_store),
                'environment_hash':environment_hash, 'max_tool_calls': max_tool_calls, 'max_turns': max_turns,
                'dataset_sha256': __import__('hashlib').sha256((data_dir/'spider2-lite.jsonl').read_bytes()).hexdigest()}
    if any(ref.get('fixture') is not None for ref in reference_store.values()):
        manifest['fixture_metric'] = FIXTURE_METRIC
    old = output_dir / 'manifest.json'
    if old.exists() and read(old) != manifest:
        raise ValueError('Cannot resume a batch with changed inputs')
    save(old, manifest)
    save(output_dir/'tasks.json', tasks)
    save(output_dir/'agent-version.json', agent_version)
    save(output_dir/'provenance.json', provenance)
    (output_dir/'submissions').mkdir(exist_ok=True)
    evaluator = Evaluator(data_dir)
    gold = {}
    for t in tasks:
        i = safe_id(t['instance_id'])
        if i in reference_store:
            ref = reference_store[i]
            gold[i] = evaluator.service.query(t['db'], ref['reference_sql'], 1000, 10, fixture=ref.get('fixture'))
            if gold[i]['truncated']:
                raise ValueError('Truncated reference')
        else:
            evaluator.references(i)
    metadata = metadata or {}
    label = (f"split={metadata.get('split_seed', '?')} repeat={metadata.get('replicate_id', '?')} "
             f"iteration={metadata.get('iteration', '?')} phase={metadata.get('phase', output_dir.name)}")
    log_progress(output_dir, label=label + f' — начало, workers={workers}')
    processed = 0
    last_logged = -1
    by_index = {}

    async def process(task):
        i = task['instance_id']
        fixture = reference_store.get(i, {}).get('fixture')
        identity = [version_hash(agent_version), task, reference_store.get(i), environment_hash,
                    max_tool_calls, max_turns, manifest['dataset_sha256']]
        if fixture is not None:
            identity.append(FIXTURE_METRIC)
        key = digest(identity)
        directory = output_dir/i
        record_path = directory/'evaluation.json'
        evaluation_attempt = 1
        if record_path.exists():
            record = read(record_path)
            if record.get('score') in (0, 1):
                return record, False
            evaluation_attempt = record.get('evaluation_attempt',1) + 1
        if cached and i in cached:
            if not environment_hash or not (cached[i]/'cache-key.json').exists() or read(cached[i]/'cache-key.json') != key:
                raise ValueError('Cached evaluation identity mismatch')
            directory.mkdir(exist_ok=True)
            for source in cached[i].iterdir():
                if source.is_file():
                    (directory/source.name).write_bytes(source.read_bytes())
            submission = directory/'submission.sql'
            if submission.exists():
                (output_dir/'submissions'/f'{i}.sql').write_text(submission.read_text())
            return read(directory/'evaluation.json'), False
        directory.mkdir(exist_ok=True)
        save(directory/'cache-key.json',key)
        message = agent.task_message(task, data_dir, synthetic_database=fixture is not None)
        message += f'\n\nBudget: {max_tool_calls} tool calls, {max_turns} assistant turns.'
        context = dict(db=task['db'], url=service_url, max_tool_calls=max_tool_calls, max_turns=max_turns)
        if fixture is not None:
            context['fixture'] = fixture
        agent.validate_sql_context(context)
        metric = (FIXTURE_METRIC if fixture is not None else SYNTHETIC_METRIC if i in gold
                  else METRIC)
        # execute allocates a new attempt directory; failed executions stay auditable.
        try:
            result, execution_dir = await execute('agent', message, directory, metadata={**(metadata or {}),
                'task_id': i, 'task_source': provenance[i]['source'], 'metric_version': metric, 'agent_version': version_hash(agent_version)},
                sql_context=context, agent_version=agent_version, langfuse=langfuse)
        except BaseException:
            log_progress(output_dir, label=label + ' — прервано')
            raise
        directory.mkdir(exist_ok=True)
        (directory/'input.txt').write_text(message)
        for filename in ('sql-tools.jsonl', 'result.json'):
            source = execution_dir/filename
            if source.exists():
                (directory/filename).write_bytes(source.read_bytes())
        sql = result.get('answer')
        if sql:
            (output_dir/'submissions'/f'{i}.sql').write_text(sql)
            (directory/'submission.sql').write_text(sql)
        def evaluate():
            if i not in gold:
                record = evaluator.evaluate(i, sql)
            else:
                record = dict(instance_id=i, metric=metric, score=0, status='missing_submission')
                if sql:
                    try:
                        pred = evaluator.service.query(task['db'], sql, 1000, 10, fixture=fixture)
                        matched = not pred['truncated'] and compare_rows(pred, gold[i])
                        record.update(score=int(matched), status='correct' if matched else 'incorrect')
                        if fixture is not None:
                            record['dataset_matches'] = {'fixture': matched}
                            record['diagnostics'] = {'fixture_original': fixture_original_diagnostic(
                                evaluator.service, task['db'], sql, reference_store[i]['reference_sql'])}
                    except sqlite3.Error as exc:
                        record.update(status='execution_error', error=str(exc))
                    except (ValueError, OverflowError) as exc:
                        record.update(score=None, status='evaluation_error', error=str(exc))
            return record
        record = await asyncio.to_thread(evaluate)
        record.update(evaluation_id=digest([str(output_dir), i, result.get('run_id'),evaluation_attempt]),
                      evaluation_attempt=evaluation_attempt,
                      trace_id=result.get('trace_id'), execution_id=result.get('execution_id'))
        save(record_path, record)
        save(directory/'evaluations'/f'{evaluation_attempt}.json',record)
        from sql_evolution.tracing import enqueue_scores
        enqueue_scores(output_dir, record)
        if record['score'] is None:
            raise BatchEvaluationError('Evaluation infrastructure error: ' + i)
        return record, True

    queue = asyncio.Queue()
    for index, task in enumerate(tasks):
        queue.put_nowait((index, task))
    stopped = asyncio.Event()
    failures = []

    async def worker():
        nonlocal processed, last_logged
        while not stopped.is_set():
            try:
                index, task = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            try:
                record, newly_evaluated = await process(task)
                by_index[index] = record
                if newly_evaluated:
                    processed += 1
                    if processed % 5 == 0:
                        log_progress(output_dir, label=label)
                        last_logged = len(by_index)
            except Exception as exc:
                failures.append(exc)
                stopped.set()
                log_progress(output_dir, label=label + ' — ошибка, ожидаем активных воркеров')
            finally:
                queue.task_done()

    running = [asyncio.create_task(worker()) for _ in range(min(workers, len(tasks)))]
    try:
        await asyncio.gather(*running)
    except BaseException:
        for task in running:
            task.cancel()
        await asyncio.gather(*running, return_exceptions=True)
        log_progress(output_dir, label=label + ' — прервано')
        raise
    finally:
        records = [by_index[i] for i in sorted(by_index)]
        # Persist successes even when a sibling failed; resume reads per-task records.
        for filename in ('evaluation.jsonl', 'results.jsonl'):
            (output_dir/filename).write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in records))
    if failures:
        raise failures[0]
    if last_logged != len(records):
        log_progress(output_dir, label=label + ' — завершено')
    result = summary(records, provenance)
    save(output_dir/'summary.json', result)
    return records, result
