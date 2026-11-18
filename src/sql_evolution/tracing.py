"""Explicit, opt-in tracing; no network client is created when disabled."""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
import os
import hashlib

from langfuse import Langfuse, LangfuseSpan, propagate_attributes

shared_client = ContextVar("shared_langfuse_client", default=None)
experiment_context = ContextVar("experiment_context", default={})
logging_content = ContextVar("logging_content", default=False)

session_id = ContextVar("langfuse_session_id", default=None)


class PiObservations:
    """Translate RPC lifecycle events without uploading model or tool content."""

    def __init__(self, client, model):
        self.client = client
        self.model = model
        self.generation = None
        self.tools = {}

    def __call__(self, event):
        kind = event.get("type")
        if kind == "turn_start" and self.generation is None:
            self.generation = self.client.start_observation(
                name="llm-turn", as_type="generation", model=self.model)
        elif kind == "message_end" and event.get("message", {}).get("role") == "assistant":
            message = event["message"]
            if self.generation is None:
                self.generation = self.client.start_observation(
                    name="llm-turn", as_type="generation", model=self.model)
            usage = message.get("usage", {})
            tokens = {target: usage[source] for source, target in (
                ("input", "input"), ("output", "output"),
                ("cacheRead", "cache_read_input_tokens"),
                ("cacheWrite", "cache_write_input_tokens")) if source in usage}
            costs = {key: value for key, value in usage.get("cost", {}).items()
                     if isinstance(value, (int, float))}
            self.generation.update(usage_details=tokens, cost_details=costs,
                metadata={"stop_reason": message.get("stopReason")},
                level="ERROR" if message.get("stopReason") in ("error", "aborted") else "DEFAULT")
            self.generation.end()
            self.generation = None
        elif kind == "tool_execution_start":
            self.tools[event["toolCallId"]] = self.client.start_observation(
                name=event["toolName"], as_type="tool",
                **({"input": event.get("args", event.get("arguments"))} if logging_content.get() else {}))
        elif kind == "tool_execution_end":
            tool = self.tools.pop(event["toolCallId"], None)
            if tool is not None:
                tool.update(**({"output": {"excerpt": str(event.get("result"))[:8000], "excerpt_truncated": len(str(event.get("result"))) > 8000}} if logging_content.get() else {}), metadata={"is_error": bool(event.get("isError"))},
                            level="ERROR" if event.get("isError") else "DEFAULT")
                tool.end()

    def close(self):
        for observation in [self.generation, *self.tools.values()]:
            if observation is not None:
                observation.update(level="ERROR", status_message="Execution interrupted")
                observation.end()
        self.generation = None
        self.tools.clear()


@contextmanager
def tracing_client(*, enabled: bool = True, spool_dir=None) -> Iterator[Langfuse | None]:
    """Read LANGFUSE_* from environment and flush events after the run."""
    if not enabled:
        yield None
        return

    if shared_client.get() is not None:
        yield shared_client.get()
        return

    required = ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "LANGFUSE_BASE_URL")
    missing = [name for name in required if not os.environ.get(name)]
    if missing:
        raise ValueError("Langfuse enabled but missing: " + ", ".join(missing))

    options = {}
    if spool_dir is not None:
        from sql_evolution.telemetry import LocalSpanExporter
        options.update(span_exporter=LocalSpanExporter(spool_dir), flush_interval=1, flush_at=128)
    client = Langfuse(
        public_key=os.environ["LANGFUSE_PUBLIC_KEY"],
        secret_key=os.environ["LANGFUSE_SECRET_KEY"],
        base_url=os.environ["LANGFUSE_BASE_URL"],
        timeout=10, **options,
    )
    try:
        yield client
    finally:
        client.flush()


@contextmanager
def task_trace(
    client: Langfuse | None,
    *,
    run_id: str,
    task_id: str,
    iteration: int,
    agent_version: str,
    dataset_version: str,
) -> Iterator[LangfuseSpan | None]:
    """Create one trace per task, grouped into a run session.

    No question, SQL, reference answer or configuration secrets are uploaded here.
    Call from a task context without an enclosing active observation so each task
    has its own root trace. Record trace/span IDs in local predictions.
    """
    if client is None:
        yield None
        return

    with propagate_attributes(
        session_id=run_id,
        tags=["sql-evolution"],
        metadata={
            "run_id": run_id,
            "task_id": task_id,
            "iteration": iteration,
            "agent_version": agent_version,
            "dataset_version": dataset_version,
        },
    ):
        with client.start_as_current_observation(
            name="sql-task", as_type="span"
        ) as span:
            yield span


def enqueue_scores(directory, record):
    """Durable, idempotent scores. Evaluator failures never produce correctness=0."""
    from sql_evolution.datasets import digest, save
    if not record.get('trace_id'):
        return
    values = [('evaluation_status', record['status'], 'CATEGORICAL'),
              ('evaluation_valid', int(record.get('score') in (0, 1)), 'BOOLEAN')]
    if record.get('score') in (0, 1):
        values.append(('correctness', record['score'], 'NUMERIC'))
    for name, value, kind in values:
        score_id = digest([record['evaluation_id'], name])
        path = directory/'telemetry-outbox'/f'{score_id}.json'
        if not path.exists():
            save(path, dict(score_id=score_id, trace_id=record['trace_id'], name=name,
                value=value, data_type=kind, status='pending'))


def deliver_outbox(root, client, *, include_experiments=True, batch_size=100, max_batches=None,
                   max_events=None, max_experiments=None):
    """Batch network work in the sender only; retain IDs until server confirmation."""
    import time
    from sql_evolution.datasets import read, save
    if not 1 <= batch_size <= 100:
        raise ValueError('batch_size must be between 1 and 100')
    if client is None:
        save(root/'telemetry.json', {'telemetry_status':'disabled'})
        return
    pending_items = [(p, read(p)) for p in sorted(root.rglob('telemetry-outbox/*.json'))]
    pending_items = [(p,item) for p,item in pending_items if item['status'] != 'delivered']
    pending = len(pending_items)
    errors = 0
    limit = len(pending_items) if max_batches is None else max_batches * batch_size
    for offset in range(0,min(len(pending_items),limit),batch_size):
        batch = pending_items[offset:offset+batch_size]
        ids = ','.join(item['score_id'] for _,item in batch)
        try:
            existing = {s.id for s in client.api.scores.get_many(id=ids,limit=100).data}
            submitted = []
            for path,item in batch:
                if item['score_id'] in existing:
                    continue
                # Allow indexing time before resubmitting the same stable ID.
                if time.time() - item.get('submitted_at',0) < 60:
                    continue
                args = {k:v for k,v in item.items() if k in ('score_id','trace_id','name','value','data_type')}
                client.create_score(**args)
                item['submitted_at'] = time.time()
                submitted.append(item)
            if submitted:
                client.flush()  # Once per batch, never once per question/score.
                existing.update(s.id for s in client.api.scores.get_many(id=ids,limit=100).data)
            for path,item in batch:
                if item['score_id'] in existing:
                    item['status'] = 'delivered'
                    item.pop('error',None)
                    pending -= 1
                save(path,item)
        except Exception as exc:
            errors += 1
            for path,item in batch:
                item['error'] = str(exc)
                save(path,item)
    pending_events = deliver_events(root,client,max_events=max_events)
    export_status = export_experiments(root,client,max_runs=max_experiments) if include_experiments else 'pending'
    save(root/'telemetry.json',dict(telemetry_status='delivered' if not pending and not pending_events and export_status=='delivered' else 'pending',
        pending_scores=pending,pending_events=pending_events,errors=errors,experiment_export=export_status,
        updated_at=time.time(),mode='background_sender'))


def export_experiments(root, client, *, max_runs=None):
    """SDK v5 local-dataset experiments replay immutable predictions, never call LLMs.

    Export happens only beyond the durable training barrier. Solver executions
    receive input only; expected output is attached here in evaluator-only data.
    Deterministic experiment IDs allow a server-side retry to replace the same run.
    """
    from sql_evolution.datasets import read, save, digest
    from sql_evolution.evaluation import Evaluator
    from langfuse import Evaluation
    state_path=root/'state.json'
    if not state_path.exists() or not read(state_path).get('training_frozen'):
        return 'pending'
    cfg=read(root/'config.json')
    manifest=read(root/'manifest.json')
    from pathlib import Path
    evaluator=Evaluator(Path(manifest['data_dir']))
    status='delivered'
    processed=0
    for split in read(root/'split.json'):
        data=[]
        for task in split['holdout']:
            standard,references=evaluator.references(task['instance_id'])
            data.append({'input':task if cfg['logging_mode']=='content' else {'instance_id':task['instance_id']},'expected_output':{'metric':'spider2-lite-column-v1',
                'standard':standard,'alternatives':[{'table_excerpt':[c[:20] for c in table],
                    'excerpt_truncated':any(len(c)>20 for c in table), 'condition_cols':cols,
                    'artifact_path':str(path),'csv_sha256':hashlib.sha256(path.read_bytes()).hexdigest()} for path,table,cols in references]},
                'metadata':{'dataset_version':split['sha256']}})
        if cfg['logging_mode'] != 'content':
            for item in data:
                item['expected_output']={'dataset_version':split['sha256'],'metric':'spider2-lite-column-v1'}
        for replicate in range(cfg['replicates']):
            for arm in cfg['arms']:
                base=root/f"split-{split['seed']}"/f'replicate-{replicate}'/arm/'holdout'
                for iteration in cfg['checkpoint_iterations']:
                    point=base/f'{iteration}.json'
                    ack=base/f'export-{iteration}.json'
                    if ack.exists() and read(ack).get('status')=='delivered':
                        continue
                    if not point.exists():
                        status='pending'
                        continue
                    if max_runs is not None and processed >= max_runs:
                        return 'pending'
                    processed += 1
                    values=read(point)
                    rows={r['instance_id']:r for r in values['records']}
                    run_id=digest([root.name,split['sha256'],replicate,arm,iteration])[:32]
                    def task(*,item,**kwargs):
                        i=item['input']['instance_id']
                        submission=base/f'batch-{iteration}'/'submissions'/f'{i}.sql'
                        return {'sql':submission.read_text() if submission.exists() and cfg['logging_mode']=='content' else None,
                            'evaluation_id':rows[i]['evaluation_id'], 'solver_trace_id':rows[i].get('trace_id'),
                            'task_id':i}
                    def evaluate(*,output,**kwargs):
                        row=rows[output['task_id']]
                        return Evaluation(name='correctness',value=row['score'])
                    try:
                        import time
                        from datetime import datetime, timezone
                        query = dict(id=run_id,from_start_time=datetime(2020,1,1,tzinfo=timezone.utc),limit=1)
                        found = client.api.experiments.list(**query)
                        if any(e.id==run_id for e in found.data):
                            save(ack,{'status':'delivered','experiment_id':run_id})
                            continue
                        prior = read(ack) if ack.exists() else {}
                        if time.time()-prior.get('submitted_at',0) < 60:
                            status='pending'
                            continue
                        save(ack,{'status':'pending','experiment_id':run_id,'submitted_at':time.time()})
                        result=client.run_experiment(name=f'{root.name}:split-{split["seed"]}',
                            run_name=f'{replicate}:{arm}:{iteration}',experiment_id=run_id,
                            data=data,task=task,evaluators=[evaluate],max_concurrency=1,
                            metadata={'split_hash':split['sha256'],'replicate_id':str(replicate),
                                'arm':arm,'checkpoint_iteration':str(iteration),'dataset_version':digest(data),'replay':'saved_predictions'})
                        client.flush()
                        # Query the experiment API to distinguish local completion from delivery.
                        from datetime import datetime, timezone
                        found=client.api.experiments.list(id=run_id, from_start_time=datetime(2020,1,1,tzinfo=timezone.utc),limit=1)
                        if not any(e.id == run_id for e in found.data):
                            raise RuntimeError('Experiment not yet visible on server')
                        save(ack,{'status':'delivered','experiment_id':run_id,
                            'url':getattr(result,'experiment_url',None)})
                    except Exception as exc:
                        status='pending'
                        save(ack,{**(read(ack) if ack.exists() else {}),'status':'pending','experiment_id':run_id,'error':str(exc)})
    return status


def enqueue_event(root, key, name, metadata, output):
    from sql_evolution.datasets import digest, save
    event_id=digest([root.name,key,name])[:32]
    path=root/'event-outbox'/f'{event_id}.json'
    if not path.exists():
        save(path,dict(event_id=event_id,name=name,metadata=metadata,output=output,status='pending'))


def deliver_events(root,client,*,max_events=None):
    from sql_evolution.datasets import read, save
    pending=0
    processed=0
    for path in sorted((root/'event-outbox').glob('*.json')):
        event=read(path)
        if event['status']=='delivered':
            continue
        if max_events is not None and processed >= max_events:
            pending+=1
            continue
        processed+=1
        try:
            existing=client.api.observations.get_many(trace_id=event['event_id'],limit=1)
            if existing.data:
                event['status']='delivered'
                event.pop('error',None)
                save(path,event)
                continue
            meta={**event['metadata'],'experiment_id':root.name}
            with propagate_attributes(metadata={k:str(v) for k,v in meta.items() if v is not None}):
                with client.start_as_current_observation(name=event['name'],
                    trace_context={'trace_id':event['event_id']},output=event['output']):
                    pass
            client.flush()
            visible=client.api.observations.get_many(trace_id=event['event_id'],limit=1)
            if not visible.data:
                raise RuntimeError('Event trace not yet visible')
            event['status']='delivered'
            event.pop('error',None)
        except Exception as exc:
            pending+=1
            event['error']=str(exc)
        save(path,event)
    return pending
