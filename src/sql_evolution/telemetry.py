"""Durable local trace spool and a detached Langfuse delivery process (no LLM calls)."""
import argparse
import base64
import fcntl
import gzip
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from uuid import uuid4

from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult
from opentelemetry.exporter.otlp.proto.common.trace_encoder import encode_spans
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
    ExportTraceServiceRequest, ExportTraceServiceResponse,
)

from sql_evolution.datasets import read, save


class LocalSpanExporter(SpanExporter):
    """Export completed SDK spans to disk, preserving trace/observation IDs exactly."""
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def export(self, spans):
        if not spans:
            return SpanExportResult.SUCCESS
        path = self.directory/f'{uuid4().hex}.pb'
        temporary = path.with_suffix('.tmp')
        temporary.write_bytes(encode_spans(spans).SerializeToString())
        temporary.replace(path)
        return SpanExportResult.SUCCESS

    def shutdown(self):
        pass

    def force_flush(self, timeout_millis=30000):
        return True


def lock_held(path):
    """Inspect a lock without waiting or retaining it."""
    if not path.exists():
        return False
    with path.open() as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        fcntl.flock(handle, fcntl.LOCK_UN)
    return False


_children = []


def start_sender(root):
    """Return immediately; sender owns networking and survives the trainer's exit."""
    root = Path(root).resolve()
    if lock_held(root/'telemetry-worker.lock'):
        print('[telemetry] background sender already running; training continues', flush=True)
        return None
    log_path = root/'telemetry-worker.log'
    env = os.environ.copy()
    env.pop('OPENROUTER_API_KEY', None)  # Sender cannot perform paid model calls.
    try:
        with log_path.open('ab') as log:
            process = subprocess.Popen([sys.executable, '-u', '-m', 'sql_evolution.telemetry',
                str(root), '--watch'], stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                start_new_session=True, close_fds=True, env=env)
        _children.append(process)
        print(f'[telemetry] sender PID={process.pid}; network delivery is independent of training',flush=True)
        return process.pid
    except OSError as exc:
        print(f'[telemetry] sender could not start: {exc}; queue retained on disk',flush=True)
        return None


def deliver_spans(root, client, *, max_files=20, post=None):
    """Upload native OTLP batches, then verify visibility before acknowledging files."""
    import httpx
    post = post or httpx.post
    outbox = root/'span-outbox'
    if not outbox.exists():
        return 0
    candidates = []
    for path in sorted(outbox.glob('*.pb')):
        ack_path = path.with_suffix('.json')
        ack = read(ack_path) if ack_path.exists() else {'status':'pending'}
        if ack['status'] == 'delivered':
            continue
        candidates.append((ack.get('checked_at', 0), path.name, path, ack_path, ack))
    candidates.sort(key=lambda item: (item[0], item[1]))
    pending = 0
    processed = 0
    for _, _, path, ack_path, ack in candidates:
        if processed >= max_files:
            pending += 1
            continue
        processed += 1
        try:
            request = ExportTraceServiceRequest()
            payload = path.read_bytes()
            request.ParseFromString(payload)
            trace_ids = sorted({span.trace_id.hex() for resource in request.resource_spans
                                for scope in resource.scope_spans for span in scope.spans})
            accepted = ack.get('accepted_at',0)
            if not accepted or time.time()-accepted > 300:
                base = os.environ['LANGFUSE_BASE_URL'].rstrip('/')
                custom = os.environ.get('LANGFUSE_OTEL_TRACES_EXPORT_PATH')
                endpoint = f'{base}/{custom.lstrip("/")}' if custom else f'{base}/api/public/otel/v1/traces'
                public = os.environ['LANGFUSE_PUBLIC_KEY']
                secret = os.environ['LANGFUSE_SECRET_KEY']
                headers = {'Authorization':'Basic '+base64.b64encode(f'{public}:{secret}'.encode()).decode(),
                    'Content-Type':'application/x-protobuf', 'Content-Encoding':'gzip',
                    'x-langfuse-sdk-name':'python', 'x-langfuse-sdk-version':importlib.metadata.version('langfuse'),
                    'x-langfuse-public-key':public, 'x-langfuse-ingestion-version':'4'}
                response = post(endpoint,content=gzip.compress(payload),headers=headers,timeout=10)
                response.raise_for_status()
                if response.content:
                    if response.content.lstrip().startswith(b'{'):
                        partial = response.json().get('partialSuccess',{})
                        rejected = int(partial.get('rejectedSpans',0))
                    else:
                        result = ExportTraceServiceResponse()
                        result.ParseFromString(response.content)
                        rejected = result.partial_success.rejected_spans
                    if rejected:
                        raise RuntimeError(f'OTLP receiver rejected {rejected} spans')
                ack.update(status='accepted',accepted_at=time.time(),trace_ids=trace_ids)
                save(ack_path,ack)
            # Langfuse observations API filters by a single trace_id per request.
            verified = set(ack.get('verified_trace_ids', []))
            for trace_id in trace_ids:
                if trace_id in verified:
                    continue
                observations = client.api.observations.get_many(trace_id=trace_id, limit=1)
                if any(getattr(observation, 'trace_id', None) == trace_id for observation in observations.data):
                    verified.add(trace_id)
            if set(trace_ids) <= verified:
                ack.update(status='delivered',delivered_at=time.time())
                ack.pop('verified_trace_ids',None)
                ack.pop('error',None)
            else:
                if verified:
                    ack['verified_trace_ids'] = sorted(verified)
                pending += 1
        except Exception as exc:
            pending += 1
            ack['error'] = str(exc)
        ack['checked_at'] = time.time()
        save(ack_path,ack)
    return pending


def sync_once(root,client):
    from sql_evolution.tracing import deliver_outbox, holdout_exports
    spans = deliver_spans(root,client)
    state = read(root/'state.json') if (root/'state.json').exists() else {}
    # Experiment replay is retrospective and is not allowed ahead of the barrier.
    include_experiments = state.get('status') == 'complete'
    deliver_outbox(root,client,include_experiments=include_experiments,max_batches=2,
                   max_events=10,max_experiments=1)
    status = read(root/'telemetry.json')
    status['pending_spans'] = spans
    status['pending_experiments'] = None
    if include_experiments:
        targets = holdout_exports(root, read(root/'config.json'))
        status['pending_experiments'] = sum(
            not t.ack.exists() or read(t.ack).get('status') != 'delivered' for t in targets)
    if not include_experiments and not spans and not status.get('pending_scores') and not status.get('pending_events'):
        status['telemetry_status']='caught_up'
    if spans:
        status['telemetry_status'] = 'pending'
    save(root/'telemetry.json',status)
    return status


def run_sender(root, *, watch=False, interval=2.0, orphan_grace=60.0, client_factory=None):
    from sql_evolution.tracing import tracing_client
    root = Path(root).resolve()
    with (root/'telemetry-worker.lock').open('a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            print('[telemetry] another sender owns the queue',flush=True)
            return
        save(root/'telemetry-worker.json',{'pid':os.getpid(),'status':'running','started_at':time.time()})
        orphaned = None
        last_progress=time.monotonic()
        previous_pending=None
        try:
            factory = client_factory or (lambda: tracing_client(enabled=True))
            with factory() as client:
                while True:
                    try:
                        status = sync_once(root,client)
                        print('[telemetry] '+json.dumps(status,ensure_ascii=False),flush=True)
                    except Exception as exc:
                        status = {'telemetry_status':'pending','error':str(exc),'updated_at':time.time()}
                        save(root/'telemetry.json',status)
                        print(f'[telemetry] delivery failed, queue retained: {exc}',flush=True)
                    if not watch:
                        return
                    total_pending=sum(status.get(k) or 0 for k in ('pending_scores','pending_events','pending_spans','pending_experiments'))
                    if previous_pending is None or total_pending < previous_pending:
                        last_progress=time.monotonic()
                    previous_pending=total_pending
                    active = lock_held(root/'runner.lock')
                    if active:
                        orphaned = None
                    elif orphaned is None:
                        orphaned = time.monotonic()
                    # Leave time for the producer's final LOCAL SDK flush to arrive.
                    if orphaned is not None and time.monotonic()-orphaned >= max(interval*2,1):
                        drained = (status.get('pending_scores')==0 and status.get('pending_events')==0
                                   and status.get('pending_spans')==0 and not status.get('error')
                                   and status.get('pending_experiments') in (None,0))
                        if drained:
                            return
                        if time.monotonic()-max(orphaned,last_progress) >= orphan_grace:
                            return
                    time.sleep(interval)
        finally:
            save(root/'telemetry-worker.json',{'pid':os.getpid(),'status':'stopped','stopped_at':time.time()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir',type=Path)
    parser.add_argument('--watch',action='store_true',help='Poll while trainer runs; finish delivery after it exits')
    parser.add_argument('--interval',type=float,default=2)
    args = parser.parse_args()
    if not args.run_dir.is_dir() or args.interval <= 0:
        parser.error('An existing run directory and positive interval are required')
    run_sender(args.run_dir,watch=args.watch,interval=args.interval)


if __name__ == '__main__':
    main()
