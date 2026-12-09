"""Telemetry delivery is durable, batched and independent of the training process."""
import argparse
import asyncio
from contextlib import contextmanager, redirect_stdout
import fcntl
import gzip
import io
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest

import test_experiment as protocol
from sql_evolution.datasets import digest, read, save
from sql_evolution.telemetry import LocalSpanExporter, deliver_spans, run_sender, start_sender, sync_once
from sql_evolution.tracing import enqueue_scores, deliver_outbox, shared_client, tracing_client


class TelemetryTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def spans(self):
        provider = TracerProvider(shutdown_on_exit=False)
        provider.add_span_processor(SimpleSpanProcessor(LocalSpanExporter(self.root/'span-outbox')))
        tracer = provider.get_tracer('test')
        with tracer.start_as_current_span('sql-agent') as span:
            trace_id = f'{span.get_span_context().trace_id:032x}'
            span_id = f'{span.get_span_context().span_id:016x}'
            span.set_attribute('task_id','local001')
        provider.shutdown()
        return trace_id,span_id

    def test_local_export_preserves_identifiers_without_network(self):
        with patch('httpx.post',side_effect=AssertionError('network in producer')):
            trace_id,span_id = self.spans()
        paths = list((self.root/'span-outbox').glob('*.pb'))
        self.assertEqual(len(paths),1)
        request = ExportTraceServiceRequest()
        request.ParseFromString(paths[0].read_bytes())
        span = request.resource_spans[0].scope_spans[0].spans[0]
        self.assertEqual(span.trace_id.hex(),trace_id)
        self.assertEqual(span.span_id.hex(),span_id)
        self.assertEqual(span.name,'sql-agent')

    def test_real_sdk_context_flushes_only_to_local_spool(self):
        env = {'LANGFUSE_PUBLIC_KEY':'pk-test-local-spool','LANGFUSE_SECRET_KEY':'sk-test-local-spool',
               'LANGFUSE_BASE_URL':'http://127.0.0.1:1'}
        with patch.dict(os.environ,env),patch('httpx.Client.send',side_effect=AssertionError('remote HTTP in trainer')):
            with tracing_client(enabled=True,spool_dir=self.root/'span-outbox') as client:
                with client.start_as_current_observation(name='local-only') as span:
                    trace_id=span.trace_id
                    span.update(output='SELECT 1')
            client.shutdown()
        self.assertTrue(list((self.root/'span-outbox').glob('*.pb')))
        request = ExportTraceServiceRequest()
        request.ParseFromString(next((self.root/'span-outbox').glob('*.pb')).read_bytes())
        self.assertEqual(request.resource_spans[0].scope_spans[0].spans[0].trace_id.hex(),trace_id)

    def test_completed_pilot_has_no_holdout_exports(self):
        save(self.root/'state.json', {'status': 'complete', 'training_frozen': True})
        save(self.root/'config.json', {'training_only': True, 'arms': ['gepa','gepa_dynamic']})
        client = MagicMock()
        status = sync_once(self.root, client)
        self.assertEqual(status['pending_experiments'], 0)
        self.assertEqual(status['telemetry_status'], 'delivered')
        client.run_experiment.assert_not_called()

    def test_gepa_replays_each_frozen_hash_once_per_arm(self):
        arms = ['gepa', 'gepa_dynamic']
        cfg = {'training_only': False, 'replicates': 1, 'split_seeds': [42],
               'arms': arms, 'logging_mode': 'metadata'}
        save(self.root/'config.json', cfg)
        save(self.root/'manifest.json', {'data_dir': str(self.root/'unused')})
        save(self.root/'split.json', [{'seed': 42, 'sha256': 'split', 'holdout': [{'instance_id': 'local001'}]}])
        frozen = []
        for arm in arms:
            frozen.append({'split_seed': 42, 'split_sha256': 'split', 'replicate_id': 0, 'arm': arm,
                           'versions': {'0': {'agent_hash': 'aaa'}, '1': {'agent_hash': 'bbb'}},
                           'points': [{'iteration': n, 'candidate_id': min(n, 1)} for n in range(3)]})
            for sha in ('aaa', 'bbb'):
                path = self.root/'split-42/replicate-0'/arm/'holdout'/sha
                save(path/'result.json', {'agent_hash': sha, 'records': [{'instance_id': 'local001',
                     'evaluation_id': arm + sha, 'score': 1, 'trace_id': 'solver'}]})
        save(self.root/'holdout-plan.json', frozen)
        save(self.root/'state.json', {'status': 'complete', 'training_frozen': True,
                                     'holdout_plan_sha256': digest(frozen)})
        sent = set()
        evaluated = set()
        client = MagicMock()
        client.api.experiments.list.side_effect = lambda id, **kw: SimpleNamespace(
            data=[SimpleNamespace(id=id)] if id in sent else [])
        def replay(*, task, data, evaluators, experiment_id, **kwargs):
            self.assertEqual(data[0]['input'], {'instance_id': 'local001'})
            output = task(item=data[0])
            self.assertIsNone(output['sql'])
            self.assertEqual(evaluators[0](output=output).value, 1)
            evaluated.add(output['evaluation_id'])
            sent.add(experiment_id)
            return SimpleNamespace(experiment_url='local')
        client.run_experiment.side_effect = replay
        for remaining in (3, 2, 1, 0, 0):
            self.assertEqual(sync_once(self.root, client)['pending_experiments'], remaining)
        self.assertEqual(evaluated, {arm + sha for arm in arms for sha in ('aaa', 'bbb')})
        self.assertEqual(client.run_experiment.call_count, 4)

    def test_scores_use_one_flush_and_bulk_confirmation_per_batch(self):
        for i in range(7):
            enqueue_scores(self.root,{'evaluation_id':str(i),'trace_id':f'trace-{i}',
                'status':'correct','score':1})
        client = MagicMock()
        confirmed = set()
        queued = set()
        client.create_score.side_effect = lambda **args:queued.add(args['score_id'])
        client.flush.side_effect = lambda:confirmed.update(queued)
        client.api.scores.get_many.side_effect = lambda **args:SimpleNamespace(
            data=[SimpleNamespace(id=i) for i in args['id'].split(',') if i in confirmed])
        deliver_outbox(self.root,client,include_experiments=False)
        self.assertEqual(client.create_score.call_count,21)
        self.assertEqual(client.flush.call_count,1)
        self.assertEqual(client.api.scores.get_many.call_count,2)
        self.assertEqual(read(self.root/'telemetry.json')['pending_scores'],0)
        deliver_outbox(self.root,client,include_experiments=False)
        self.assertEqual(client.create_score.call_count,21)

    def test_failed_bulk_request_retains_every_pending_item(self):
        enqueue_scores(self.root,{'evaluation_id':'x','trace_id':'trace','status':'correct','score':1})
        client = MagicMock()
        client.api.scores.get_many.side_effect = TimeoutError('Langfuse offline')
        deliver_outbox(self.root,client,include_experiments=False)
        self.assertEqual(read(self.root/'telemetry.json')['pending_scores'],3)
        self.assertTrue(all(read(p)['status']=='pending' for p in self.root.rglob('telemetry-outbox/*.json')))
        client.create_score.assert_not_called()

    def test_accepted_span_batch_waits_for_visibility_without_reupload(self):
        trace_id,_ = self.spans()
        client = MagicMock()
        client.api.observations.get_many.return_value = SimpleNamespace(data=[],meta=None)
        response = SimpleNamespace(content=b'',raise_for_status=lambda:None)
        post = MagicMock(return_value=response)
        env={'LANGFUSE_BASE_URL':'http://langfuse.invalid','LANGFUSE_PUBLIC_KEY':'public','LANGFUSE_SECRET_KEY':'secret'}
        with patch.dict(os.environ,env):
            self.assertEqual(deliver_spans(self.root,client,post=post),1)
            client.api.observations.get_many.return_value = SimpleNamespace(data=[SimpleNamespace(trace_id=trace_id)],meta=None)
            self.assertEqual(deliver_spans(self.root,client,post=post),0)
            self.assertEqual(deliver_spans(self.root,client,post=post),0)
        self.assertEqual(post.call_count,1)
        request = ExportTraceServiceRequest()
        request.ParseFromString(gzip.decompress(post.call_args.kwargs['content']))
        self.assertEqual(request.resource_spans[0].scope_spans[0].spans[0].trace_id.hex(),trace_id)
        self.assertEqual(read(next((self.root/'span-outbox').glob('*.json')))['status'],'delivered')

    def test_multi_trace_span_batch_verifies_each_trace_id_individually(self):
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
        provider = TracerProvider(shutdown_on_exit=False)
        provider.add_span_processor(BatchSpanProcessor(LocalSpanExporter(self.root/'span-outbox'),
                                                       schedule_delay_millis=60_000, max_export_batch_size=10))
        tracer = provider.get_tracer('test')
        trace_ids = []
        for i in range(2):
            with tracer.start_as_current_span(f'span-{i}') as span:
                trace_ids.append(f'{span.get_span_context().trace_id:032x}')
        provider.shutdown()
        self.assertEqual(len(list((self.root/'span-outbox').glob('*.pb'))), 1)
        known = set(trace_ids)
        client = MagicMock()
        client.api.observations.get_many.side_effect = lambda **args: SimpleNamespace(
            data=[SimpleNamespace(trace_id=args['trace_id'])] if args.get('trace_id') in known else [], meta=None)
        response = SimpleNamespace(content=b'', raise_for_status=lambda: None)
        post = MagicMock(return_value=response)
        env = {'LANGFUSE_BASE_URL': 'http://langfuse.invalid', 'LANGFUSE_PUBLIC_KEY': 'public', 'LANGFUSE_SECRET_KEY': 'secret'}
        with patch.dict(os.environ, env):
            self.assertEqual(deliver_spans(self.root, client, post=post), 0)
        self.assertEqual(read(next((self.root/'span-outbox').glob('*.json')))['status'], 'delivered')

    def test_stuck_accepted_batches_do_not_starve_pending_batches(self):
        t1, _ = self.spans()
        t2, _ = self.spans()
        files = sorted((self.root/'span-outbox').glob('*.pb'))
        self.assertEqual(len(files), 2)
        first, second = files
        # Determine which trace_id belongs to which file.
        req1 = ExportTraceServiceRequest()
        req1.ParseFromString(first.read_bytes())
        stuck_tid = req1.resource_spans[0].scope_spans[0].spans[0].trace_id.hex()
        good_tid = t2 if stuck_tid == t1 else t1
        client = MagicMock()
        client.api.observations.get_many.side_effect = lambda **args: SimpleNamespace(
            data=[SimpleNamespace(trace_id=good_tid)] if args.get('trace_id') == good_tid else [], meta=None)
        response = SimpleNamespace(content=b'', raise_for_status=lambda: None)
        post = MagicMock(return_value=response)
        env = {'LANGFUSE_BASE_URL': 'http://langfuse.invalid', 'LANGFUSE_PUBLIC_KEY': 'public', 'LANGFUSE_SECRET_KEY': 'secret'}
        with patch.dict(os.environ, env):
            # First poll processes `first` (stays accepted/pending).
            self.assertEqual(deliver_spans(self.root, client, max_files=1, post=post), 2)
            # Second poll must advance to `second` and deliver it instead of repeating `first`.
            self.assertEqual(deliver_spans(self.root, client, max_files=1, post=post), 1)
        self.assertEqual(read(second.with_suffix('.json'))['status'], 'delivered')

    def test_start_sender_detaches_without_model_credentials_or_wait(self):
        with patch.dict(os.environ,{'OPENROUTER_API_KEY':'must-not-reach-sender'}),patch('sql_evolution.telemetry.subprocess.Popen') as create:
            create.return_value.pid=123
            pid=start_sender(self.root)
        self.assertEqual(pid,123)
        args=create.call_args.kwargs
        self.assertTrue(args['start_new_session'])
        self.assertTrue(args['close_fds'])
        self.assertNotIn('OPENROUTER_API_KEY',args['env'])
        create.return_value.wait.assert_not_called()
        create.return_value.communicate.assert_not_called()

    def test_single_sender_lock_prevents_competing_delivery(self):
        with (self.root/'telemetry-worker.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            factory=MagicMock()
            run_sender(self.root,client_factory=factory)
            factory.assert_not_called()


class NonblockingTrainingTests(unittest.IsolatedAsyncioTestCase):
    setUp = protocol.ProtocolTests.setUp
    config = protocol.ProtocolTests.config
    fake = protocol.ProtocolTests.fake
    create_run = protocol.ProtocolTests.create_run

    async def test_both_arms_finish_even_when_network_delivery_would_block(self):
        import threading
        self.good=True
        experiment=await self.create_run(self.config(max_iterations=2,checkpoint_iterations=[0,1,2]))
        release=threading.Event()
        def blocked(*args,**kwargs):
            release.wait(10)
        token=shared_client.set(MagicMock())
        try:
            with redirect_stdout(io.StringIO()),patch('sql_evolution.tracing.deliver_outbox',side_effect=blocked) as deliver:
                running=asyncio.create_task(experiment.run())
                done,_=await asyncio.wait({running},timeout=3)
                finished_before_network=bool(done)
                release.set()
                result=await asyncio.wait_for(running,5)
                self.assertTrue(finished_before_network)
                self.assertEqual(result['status'],'complete')
                deliver.assert_not_called()
                self.assertTrue(list((self.directory/'event-outbox').glob('*.json')))
        finally:
            release.set()
            shared_client.reset(token)

    async def test_launcher_starts_sender_and_never_delivers_or_authenticates_in_foreground(self):
        from sql_evolution.experiment import launch
        await self.create_run()
        client=MagicMock()
        @contextmanager
        def local_client(**kwargs):
            self.assertEqual(kwargs['spool_dir'],self.directory.resolve()/'span-outbox')
            yield client
        async def complete(*args,**kwargs):
            return {'status':'complete'}
        experiment=MagicMock()
        experiment.run.side_effect=complete
        args=argparse.Namespace(resume=self.directory,config=None,output_dir=None,upgrade_runner=False,
            dry_run=False,langfuse=True,static_workers=None,dynamic_workers=None,service_url=None)
        with patch.dict(os.environ,{'OPENROUTER_API_KEY':'fake'}),redirect_stdout(io.StringIO()), \
             patch('sql_evolution.experiment.Experiment',return_value=experiment), \
             patch('sql_evolution.tracing.tracing_client',side_effect=local_client), \
             patch('sql_evolution.telemetry.start_sender') as start, \
             patch('sql_evolution.tracing.deliver_outbox') as deliver:
            await launch(args)
        start.assert_called_once_with(self.directory.resolve())
        deliver.assert_not_called()
        client.auth_check.assert_not_called()
