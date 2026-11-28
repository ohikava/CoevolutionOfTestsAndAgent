"""Operational role failures cannot abort a resilient fixed-horizon trajectory."""
import asyncio
from collections import Counter
from contextlib import redirect_stdout
import copy
import io
import json
import unittest
from unittest.mock import patch

import test_experiment as protocol
from sql_evolution.accounting import collect
from sql_evolution.datasets import read, save, snapshot
from sql_evolution.evaluation import Evaluator
from sql_evolution.experiment import Experiment
from sql_evolution.retries import RateLimitGate
from sql_evolution.tracing import experiment_context


class ResilienceTests(unittest.IsolatedAsyncioTestCase):
    setUp = protocol.ProtocolTests.setUp
    config = protocol.ProtocolTests.config
    fake = protocol.ProtocolTests.fake
    create_run = protocol.ProtocolTests.create_run

    async def experiment(self, **kwargs):
        return await self.create_run(self.config(failure_policy='continue', recovery_wait_seconds=0,
            network_retry_delay_seconds=0, **kwargs))

    async def run_quietly(self, experiment):
        with redirect_stdout(io.StringIO()):
            return await asyncio.wait_for(experiment.run(), 15)

    async def test_persistent_generator_budget_failure_salvages_reviewed_partial_set(self):
        experiment = await self.experiment()
        async def model(role,message,**kwargs):
            result = await self.fake(role,message,**kwargs)
            if role == 'generator':
                raise RuntimeError('Turn budget exhausted (20)')
            return result
        experiment.role_runner = model
        report = await self.run_quietly(experiment)
        self.assertEqual(report['status'],'complete')
        self.assertTrue(report['has_partial_stages'])
        dynamic = next(f for f in report['finals'] if f['arm']=='dynamic')
        self.assertEqual(dynamic['iterations'],3)
        self.assertEqual(dynamic['train_size'],7)
        self.assertEqual(dynamic['degraded_rounds'],3)
        for iteration in range(1,4):
            cp = read(self.directory/f'split-42/replicate-0/dynamic/checkpoints/{iteration}.json')
            self.assertEqual(cp['generation_status'],'partial')
            self.assertEqual(cp['admitted'],1)
        count = len(self.calls)
        await self.run_quietly(Experiment(self.directory,role_runner=model))
        self.assertEqual(len(self.calls),count)

    async def test_optimizer_without_completion_keeps_parent_and_finishes_horizon(self):
        experiment = await self.experiment()
        async def model(role,message,**kwargs):
            if role == 'optimizer':
                kwargs['run_dir'].mkdir()
                raise RuntimeError('Optimizer finished without finish_optimization')
            return await self.fake(role,message,**kwargs)
        experiment.role_runner = model
        report = await self.run_quietly(experiment)
        for final in report['finals']:
            self.assertEqual(final['iterations'],3)
            self.assertEqual(final['unchanged'],3)
            self.assertEqual(final['applied'],0)
            self.assertEqual(final['degraded_rounds'],3)
        cp = read(self.directory/'split-42/replicate-0/static/checkpoints/3.json')
        self.assertEqual(cp['optimizer_status'],'failed_unchanged')
        self.assertEqual(cp['version'],experiment.base)

    async def test_optimizer_partial_valid_edit_is_evaluated_without_invented_diagnosis(self):
        experiment = await self.experiment(max_iterations=1,checkpoint_iterations=[0,1])
        async def model(role,message,**kwargs):
            result = await self.fake(role,message,**kwargs)
            if role == 'optimizer':
                (kwargs['run_dir']/'optimization.json').unlink()
                raise RuntimeError('Tool budget exhausted')
            return result
        experiment.role_runner = model
        await self.run_quietly(experiment)
        cp = read(self.directory/'split-42/replicate-0/static/checkpoints/1.json')
        self.assertEqual(cp['update_status'],'applied')
        self.assertEqual(cp['optimizer_status'],'partial_recovered')
        self.assertNotEqual(cp['version'],experiment.base)
        optimization = read(self.directory/'split-42/replicate-0/static/iteration-1/optimization.json')
        self.assertIsNone(optimization['diagnosis'])
        self.assertIn('harness',optimization['evidence_origin'])
        self.assertTrue(cp['score']['valid'])

    async def test_failed_rpc_recovers_citations_only_for_the_same_finished_edit(self):
        experiment = await self.experiment(max_iterations=4, checkpoint_iterations=[0,1,2,3,4])
        arm = self.directory/'split-42/replicate-0/dynamic'

        async def model(role, message, *, run_dir, **kwargs):
            result = await self.fake(role, message, run_dir=run_dir, **kwargs)
            iteration = experiment_context.get()['iteration']
            if role != 'optimizer' or iteration == 1:
                return result
            # The fixture's optimizer leaves its parent unchanged after the first round.
            if iteration != 3:
                candidate = read(run_dir/'candidate.json')
                candidate['prompt'] += f'\nEdit {iteration}'
                save(run_dir/'candidate.json', candidate)
            context = kwargs['optimizer_context']
            cited = next(c['instance_id'] for c in context['cases']
                         if c['provenance']['source'] == 'synthetic' and c['evaluation']['score'] == 0)
            completion = dict(diagnosis='Fix the observed synthetic failure.', expected_effect='Preserve duplicates.',
                              evidence_ids=[cited])
            save(run_dir/'optimization.json', completion)
            # In round 4 the saved JSON and successful tool invocation disagree.
            args = {**completion, 'diagnosis':'A different diagnosis.'} if iteration == 4 else completion
            event = {'tool':'finish_optimization', 'arguments':args, 'isError':False,
                     'result':{'status':'candidate_ready'}}
            (run_dir/'optimizer-tools.jsonl').write_text(json.dumps(event) + '\n')
            raise RuntimeError('Pi run aborted after finishing')

        experiment.role_runner = model
        experiment.url = 'http://127.0.0.1:8000'
        await experiment.train(read(self.directory/'split.json')[0], 0, 'dynamic')
        first_synthetic, = read(arm/'checkpoints/1.json')['dataset']['references']
        cp = read(arm/'checkpoints/2.json')
        saved = read(arm/'iteration-2/optimization.json')
        self.assertEqual(cp['optimizer_status'], 'partial_recovered')
        self.assertEqual(saved['evidence_origin'], 'recovered_finish_optimization')
        self.assertEqual(saved['evidence_ids'], [first_synthetic])
        self.assertEqual(cp['optimizer_cited_synthetic_failure_ids'], [first_synthetic])
        self.assertTrue(cp['applied_with_synthetic_evidence'])
        for iteration, status in [(3, 'failed_unchanged'), (4, 'partial_recovered')]:
            cp = read(arm/f'checkpoints/{iteration}.json')
            self.assertEqual(cp['optimizer_status'], status)
            self.assertFalse(cp['applied_with_synthetic_evidence'])
            self.assertEqual(cp['optimizer_cited_synthetic_failure_ids'], [])
            self.assertIn('harness', read(arm/f'iteration-{iteration}/optimization.json')['evidence_origin'])

    async def test_reviewer_failures_reject_candidates_and_continue(self):
        experiment = await self.experiment()
        async def model(role,message,**kwargs):
            if role == 'reviewer':
                kwargs['run_dir'].mkdir()
                raise RuntimeError('Turn budget exhausted (12)')
            return await self.fake(role,message,**kwargs)
        experiment.role_runner = model
        report = await self.run_quietly(experiment)
        dynamic = next(f for f in report['finals'] if f['arm']=='dynamic')
        self.assertEqual(dynamic['train_size'],4)
        self.assertEqual(dynamic['iterations'],3)
        self.assertTrue(report['has_partial_stages'])
        cp = read(self.directory/'split-42/replicate-0/dynamic/checkpoints/3.json')
        self.assertEqual(cp['admitted'],0)
        self.assertEqual(cp['rejected'],1)
        self.assertEqual(len(cp['generation_errors']),2)

    async def test_network_retry_batches_keep_waiting_until_provider_recovers(self):
        experiment = await self.experiment(network_max_attempts=1)
        calls = []
        async def model(role,message,*,run_dir,**kwargs):
            run_dir.mkdir()
            calls.append(run_dir)
            if len(calls) <= 4:
                raise RuntimeError('UND_ERR_CONNECT_TIMEOUT')
            return {'status':'completed','answer':'SELECT 1'}
        experiment.role_runner = model
        with redirect_stdout(io.StringIO()) as log:
            result,_ = await asyncio.wait_for(experiment.execute('agent','q',self.directory/'network',
                metadata={'arm':'static','split_seed':42,'replicate_id':0,'phase':'initial_train'}),3)
        self.assertEqual(result['status'],'completed')
        self.assertEqual(len(calls),5)
        self.assertIn('[recovery]',log.getvalue())
        self.assertEqual(len(collect(self.directory)),5)
        self.assertFalse(experiment.state['arms']['42:0:static'].get('waiting'))

    async def test_429_exhaustion_stays_in_shared_cooldown_and_eventually_recovers(self):
        experiment = await self.experiment(rate_limit_max_attempts=2,rate_limit_wait_seconds=1,
                                           rate_limit_max_wait_seconds=2)
        now = [0.0]
        async def sleep(seconds):
            now[0] += seconds
        experiment.rate_limit_gate = RateLimitGate(clock=lambda:now[0],sleep=sleep)
        attempts = []
        async def model(role,message,*,run_dir,**kwargs):
            run_dir.mkdir()
            attempts.append(now[0])
            if len(attempts) <= 3:
                raise RuntimeError('HTTP 429 Too Many Requests')
            return {'status':'completed','answer':'SELECT 1'}
        experiment.role_runner = model
        with redirect_stdout(io.StringIO()):
            result,_ = await asyncio.wait_for(experiment.execute('agent','q',self.directory/'rate',metadata={}),3)
        self.assertEqual(result['status'],'completed')
        self.assertEqual(attempts,[0,1,3,4])

    async def test_evaluator_failure_retries_measurement_without_repeating_model(self):
        experiment = await self.experiment()
        experiment.url = 'http://127.0.0.1:8000'
        tasks = read(self.directory/'split.json')[0]['train']
        dataset = snapshot(tasks)
        first = tasks[0]['instance_id']
        original = Evaluator.evaluate
        failed = False
        def evaluate(evaluator,task_id,sql):
            nonlocal failed
            if task_id == first and not failed:
                failed = True
                return {'instance_id':task_id,'status':'evaluation_error','score':None,
                        'metric':'spider2-lite-column-v1','error':'Temporary evaluator failure'}
            return original(evaluator,task_id,sql)
        experiment.role_runner = self.fake
        batch = self.directory/'eval'
        with redirect_stdout(io.StringIO()),patch.object(Evaluator,'evaluate',evaluate):
            records,score = await asyncio.wait_for(experiment.batch(dataset,experiment.base,batch,
                {'arm':'static','split_seed':42,'replicate_id':0,'iteration':0,'phase':'initial_train'}),3)
        self.assertTrue(score['valid'])
        self.assertEqual(Counter(c['task_id'] for c in self.calls),Counter({t['instance_id']:1 for t in tasks}))
        history = [read(p) for p in (batch/first/'evaluations').glob('*.json')]
        self.assertEqual(len(history),2)
        self.assertEqual(len({r['evaluation_id'] for r in history}),2)
        self.assertTrue(any(r['score'] is None for r in history))

    async def test_unexpected_arm_fault_is_supervised_and_cancel_still_works(self):
        experiment = await self.experiment(max_iterations=1,checkpoint_iterations=[0,1])
        original = experiment.train
        failed = False
        async def train(split,replicate,arm):
            nonlocal failed
            if not failed and arm == 'dynamic':
                failed = True
                raise KeyError('temporary stage fault')
            return await original(split,replicate,arm)
        experiment.train = train
        report = await self.run_quietly(experiment)
        self.assertEqual(report['status'],'complete')
        self.assertTrue((self.directory/'recovery-events.jsonl').exists())

    async def test_indefinite_service_recovery_is_cancellable(self):
        experiment = await self.experiment(network_max_attempts=1)
        experiment.cfg['recovery_wait_seconds'] = 60
        started = asyncio.Event()
        calls = []
        async def model(role,message,*,run_dir,**kwargs):
            run_dir.mkdir()
            calls.append(run_dir)
            started.set()
            raise RuntimeError('UND_ERR_CONNECT_TIMEOUT')
        experiment.role_runner = model
        with redirect_stdout(io.StringIO()):
            pending = asyncio.create_task(experiment.execute('agent','q',self.directory/'cancel',metadata={}))
            await asyncio.wait_for(started.wait(),2)
            await asyncio.sleep(0)
            pending.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await asyncio.wait_for(pending,2)
        self.assertEqual(len(calls),1)

    async def test_resume_recovers_old_generator_partial_without_new_generation_call(self):
        experiment = await self.experiment(max_iterations=1,checkpoint_iterations=[0,1])
        target = self.directory/'split-42/replicate-0/dynamic/iteration-1/generation/generation-0/attempt-0001'
        source = target/'pi'
        source.mkdir(parents=True)
        parent = read(self.directory/'split.json')[0]['train'][0]['instance_id']
        candidate = {'question':'Return each item x value once per item, retaining duplicates.',
            'db':'demo','reference_sql':'SELECT x FROM items','counterexample_sql':'SELECT DISTINCT x FROM items',
            'parent_failure_ids':[parent],'targeted_change':'duplicates','failure_hypothesis':'deduplicates',
            'reference_explanation':'one row per item','difficulty':'easy'}
        save(source/'candidates.json',[candidate])
        save(source/'result.json',{'status':'error','error':'Turn budget exhausted (20)'})
        save(target/'execution.json',{'execution_id':'legacy-generator','role':'generator','attempt':1,
            'arm':'dynamic','split_seed':42,'replicate_id':0,'iteration':1,'phase':'generation'})
        report = await self.run_quietly(experiment)
        self.assertEqual(next(f for f in report['finals'] if f['arm']=='dynamic')['train_size'],5)
        self.assertFalse(any(c['role']=='generator' for c in self.calls))
        self.assertTrue(any(c['role']=='reviewer' for c in self.calls))
