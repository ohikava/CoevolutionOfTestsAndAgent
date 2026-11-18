"""Execution-level accounting, preserving unknown and partial provider usage."""
import json
import math
from sql_evolution.datasets import read, save


def collect(root, *, publish=True):
    records = []
    seen = set()
    for marker in sorted(root.rglob('execution.json')):
        meta = read(marker)
        if meta["execution_id"] in seen:
            raise ValueError("Duplicate execution ID in ledger")
        seen.add(meta["execution_id"])
        directory = marker.parent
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
        usage = result.get('usage', {})
        subtotal = usage.get('cost', {}).get('total')
        complete = usage.get('cost_complete', subtotal is not None) and result.get('status') == 'completed' and not result.get('usage_partial')
        cost = subtotal if complete else None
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
        records.append({**meta, 'status': result.get('status', 'uncertain'),
            'usage': usage, 'usage_status':'complete' if complete else 'partial_or_unknown',
            'cost_usd': cost, 'known_cost_usd': subtotal or 0, 'cost_status': 'known' if cost is not None else 'unknown',
            'trace_id': result.get('trace_id'), 'artifact_path': str(directory),
            'tool_calls': result.get('tool_calls', 0), 'sql_calls':sql_calls,
            'model_calls_observed': result.get('turns', 0)})
    if publish:
        save(root / 'ledger.json', records)
    return records


def totals(records):
    known = math.fsum(r.get('known_cost_usd', r.get('cost_usd') or 0) for r in records)
    unknown = sum(r.get('cost_usd') is None for r in records)
    return {'cost_usd': None if unknown else known, 'known_cost_usd': known,
            'unknown_executions': unknown, 'executions': len(records),
            'tokens': sum(r.get('usage', {}).get('totalTokens', 0) for r in records),
            'model_calls_observed': sum(r.get('model_calls_observed', 0) for r in records),
            'wall_seconds': sum(r.get('duration_seconds', 0) for r in records),
            'sql_calls': sum(r.get('sql_calls', 0) for r in records)}
