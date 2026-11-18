"""Worker limits, concurrent arm isolation, cancellation/resume and provider throttling."""
import asyncio
from collections import Counter
from contextlib import redirect_stdout
import io
from pathlib import Path
from urllib.error import HTTPError
import unittest

import test_experiment as protocol
from sql_evolution.accounting import collect
from sql_evolution.datasets import read, save
from sql_evolution.experiment import Experiment, configuration
from sql_evolution.retries import RateLimitGate, rate_limited, retry_after_seconds
from sql_evolution.tracing import experiment_context


class ParallelTests(unittest.IsolatedAsyncioTestCase):
    # Reuse the SQLite fixture, without inheriting/re-running its protocol tests.
    setUp = protocol.ProtocolTests.setUp
    config = protocol.ProtocolTests.config
    fake = protocol.ProtocolTests.fake
    create_run = protocol.ProtocolTests.create_run

    async def test_both_arms_overlap_with_separate_worker_limits_and_ordered_results(self):
        self.good = True
        experiment = await self.create_run(self.config(static_workers=2, dynamic_workers=3,
            max_iterations=1, checkpoint_iterations=[0, 1]))
        active = Counter()
        peaks = Counter()
        release = asyncio.Event()

        async def model(role, message, **kwargs):
            meta = experiment_context.get()
            arm = meta['arm']
            active[arm] += 1
            peaks[arm] = max(peaks[arm], active[arm])
            try:
                if meta['phase'] == 'initial_train':
                    if active['static'] == 2 and active['dynamic'] == 3:
                        release.set()
                    await asyncio.wait_for(release.wait(), 2)
                await asyncio.sleep(.005 * (5 - int(meta['task_id'][-1])))
                return await self.fake(role, message, **kwargs)
            finally:
                active[arm] -= 1

        experiment.role_runner = model
        with redirect_stdout(io.StringIO()):
            await experiment.run()
        self.assertEqual(dict(peaks), {'static': 2, 'dynamic': 3})
        for arm in ('static', 'dynamic'):
            root = self.directory/'split-42/replicate-0'/arm/'initial-train'
            expected = [t['instance_id'] for t in read(root/'tasks.json')]
            import json
            records = [json.loads(line) for line in (root/'evaluation.jsonl').read_text().splitlines()]
            self.assertEqual([r['instance_id'] for r in records], expected)
        self.assertEqual(len(collect(self.directory)), len(self.calls))

    async def test_worker_failure_retains_siblings_and_resume_only_retries_missing_question(self):
        self.good = True
        experiment = await self.create_run(self.config(max_iterations=1, checkpoint_iterations=[0, 1]))
        failure_id = read(self.directory/'split.json')[0]['train'][0]['instance_id']
        failed = False

        async def model(role, message, **kwargs):
            nonlocal failed
            meta = experiment_context.get()
            if not failed and meta['arm'] == 'static' and meta['phase'] == 'initial_train' and meta['task_id'] == failure_id:
                failed = True
                await asyncio.sleep(.03)
                kwargs['run_dir'].mkdir()
                save(kwargs['run_dir']/'result.json', {'status': 'error', 'error': 'invalid API key'})
                raise RuntimeError('invalid API key')
            await asyncio.sleep(.005)
            return await self.fake(role, message, **kwargs)

        experiment.role_runner = model
        with redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError, 'interrupted'):
                await experiment.run()
        root = self.directory/'split-42/replicate-0/static/initial-train'
        completed = {p.parent.name for p in root.glob('*/evaluation.json')}
        self.assertEqual(len(completed), 3)
        self.assertEqual(read(self.directory/'state.json')['arms']['42:0:dynamic']['status'], 'trained')
        with redirect_stdout(io.StringIO()):
            await Experiment(self.directory, role_runner=model).run()
        counts = Counter(c['task_id'] for c in self.calls if c['arm'] == 'static' and c['phase'] == 'initial_train')
        self.assertTrue(all(counts[i] == 1 for i in completed))
        self.assertEqual(counts[failure_id], 1)

    async def test_429_pauses_new_attempts_in_both_arms_and_honors_retry_after(self):
        experiment = await self.create_run(self.config(network_max_attempts=1,
            rate_limit_wait_seconds=.01, rate_limit_max_wait_seconds=.02))
        now = [0.0]
        sleeping = asyncio.Event()
        release = asyncio.Event()
        waits = []
        attempts = []

        async def sleep(seconds):
            waits.append(seconds)
            sleeping.set()
            await release.wait()
            now[0] += seconds

        experiment.rate_limit_gate = RateLimitGate(clock=lambda: now[0], sleep=sleep)

        async def model(role, message, *, run_dir, **kwargs):
            run_dir.mkdir()
            attempts.append((message, now[0]))
            if len(attempts) == 1:
                raise HTTPError('https://provider.invalid', 429, 'Too Many Requests', {'Retry-After': '2'}, None)
            return {'status': 'completed', 'answer': 'SELECT 1', 'usage': {'totalTokens': 1}}

        experiment.role_runner = model
        with redirect_stdout(io.StringIO()) as log:
            first = asyncio.create_task(experiment.execute('agent', 'first', self.directory/'first', metadata={'arm':'static'}))
            await asyncio.wait_for(sleeping.wait(), 2)
            second = asyncio.create_task(experiment.execute('agent', 'second', self.directory/'second', metadata={'arm':'dynamic'}))
            await asyncio.sleep(0)
            self.assertEqual(len(attempts), 1)
            release.set()
            await asyncio.gather(first, second)
        self.assertIn('[rate-limit] HTTP 429', log.getvalue())
        self.assertTrue(all(t >= 2 for _, t in attempts[1:]))
        self.assertEqual(waits[0], 2)
        self.assertEqual(len(collect(self.directory)), 3)

    async def test_repeated_429_is_bounded_with_exponential_shared_wait(self):
        experiment = await self.create_run(self.config(network_max_attempts=1,
            rate_limit_max_attempts=3, rate_limit_wait_seconds=1, rate_limit_max_wait_seconds=2))
        now = [0.0]
        waits = []
        async def sleep(seconds):
            waits.append(seconds)
            now[0] += seconds
        experiment.rate_limit_gate = RateLimitGate(clock=lambda: now[0], sleep=sleep)
        calls = []
        async def model(role, message, *, run_dir, **kwargs):
            run_dir.mkdir()
            calls.append(run_dir)
            raise RuntimeError('Too many requests (429)')
        experiment.role_runner = model
        with redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError, '429'):
                await experiment.execute('agent', 'q', self.directory/'limited', metadata={})
        self.assertEqual(len(calls), 3)
        self.assertEqual(waits, [1, 2])
        self.assertEqual(len(collect(self.directory)), 3)

    async def test_changing_worker_count_on_resume_reuses_saved_results(self):
        self.good = True
        experiment = await self.create_run(self.config(max_iterations=1, checkpoint_iterations=[0, 1]))
        with redirect_stdout(io.StringIO()):
            await experiment.run()
        count = len(self.calls)
        original_config = read(self.directory/'config.json')
        with redirect_stdout(io.StringIO()):
            await Experiment(self.directory, role_runner=self.fake, static_workers=1, dynamic_workers=2).run()
        self.assertEqual(len(self.calls), count)
        self.assertEqual(read(self.directory/'config.json'), original_config)
        self.assertEqual(read(self.directory/'execution-settings.json')[-1]['workers'], {'static':1, 'dynamic':2})

    async def test_cancelling_batch_stops_workers_and_resume_keeps_saved_answers(self):
        experiment = await self.create_run()
        experiment.url = 'http://127.0.0.1:8000'
        from sql_evolution.datasets import snapshot
        dataset = snapshot(read(self.directory/'split.json')[0]['train'])
        batch = self.directory/'split-42/replicate-0/static/initial-train'
        meta = {'split_seed':42, 'replicate_id':0, 'arm':'static', 'iteration':0, 'phase':'initial_train'}
        calls = 0
        active = 0
        blocked = asyncio.Event()
        never = asyncio.Event()

        async def model(role, message, **kwargs):
            nonlocal calls, active
            calls += 1
            active += 1
            try:
                if calls > 2:
                    blocked.set()
                    await never.wait()
                return await self.fake(role, message, **kwargs)
            finally:
                active -= 1

        experiment.role_runner = model
        with redirect_stdout(io.StringIO()):
            running = asyncio.create_task(experiment.batch(dataset, experiment.base, batch, meta))
            await asyncio.wait_for(blocked.wait(), 2)
            async def wait_for_results():
                while len(list(batch.glob('*/evaluation.json'))) < 2:
                    await asyncio.sleep(.005)
            await asyncio.wait_for(wait_for_results(), 2)
            saved = {p.parent.name for p in batch.glob('*/evaluation.json')}
            running.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await running
            self.assertEqual(active, 0)
            experiment.role_runner = self.fake
            records, result = await experiment.batch(dataset, experiment.base, batch, meta)
        self.assertEqual(len(records), 4)
        counts = Counter(c['task_id'] for c in self.calls)
        self.assertTrue(all(counts[i] == 1 for i in saved))
        self.assertTrue(result['valid'])

    async def test_cooldown_rechecks_deadline_extended_by_another_429(self):
        now = [0.0]
        waits = []
        async def sleep(seconds):
            waits.append(seconds)
            now[0] += seconds
            if len(waits) == 1:
                gate.defer(3)
        gate = RateLimitGate(clock=lambda:now[0], sleep=sleep)
        gate.defer(2)
        await gate.wait()
        self.assertEqual(waits, [2, 3])
        from datetime import datetime, timezone, timedelta
        from email.utils import format_datetime
        header = format_datetime(datetime.now(timezone.utc) + timedelta(seconds=60), usegmt=True)
        error = HTTPError('https://provider.invalid', 429, 'Too Many Requests', {'Retry-After':header}, None)
        self.assertTrue(58 <= retry_after_seconds(error) <= 60)

    def test_rate_limit_parsing_and_worker_config_validation(self):
        error = HTTPError('https://provider.invalid', 429, 'Too Many Requests', {'Retry-After':'120'}, None)
        self.assertTrue(rate_limited(error))
        self.assertEqual(retry_after_seconds(error), 120)
        self.assertEqual(retry_after_seconds(RuntimeError('429 "retry-after": "3"')), 3)
        self.assertFalse(rate_limited(RuntimeError('401 unauthorized')))
        cfg = self.root/'config.toml'
        for value in ('static_workers = 0', 'dynamic_workers = true', 'rate_limit_wait_seconds = -1'):
            cfg.write_text(value)
            with self.assertRaises(ValueError):
                configuration(cfg)
