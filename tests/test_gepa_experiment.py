"""Exercise the pinned GEPA engine with real SQLite and offline provider responses."""

import asyncio
from contextlib import ExitStack
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from sql_evolution.datasets import make_split, read, save
from sql_evolution.experiment import Experiment, configuration, prepare
from sql_evolution.gepa_experiment import GEPAAdapter, candidate_texts, decode_candidate, run_pairs
from sql_evolution.tracing import experiment_context


def prepare_fixture(tmp_path):
    data = tmp_path/'data'
    dbs = data/'resource/databases'
    dbs.mkdir(parents=True)
    with sqlite3.connect(dbs/'demo.sqlite') as db:
        db.executescript('CREATE TABLE items(x INTEGER); INSERT INTO items VALUES(1),(2),(2);')
    tasks = [dict(instance_id=f'local{i:03}', db='demo', question=f'Return every item x, task {i}.') for i in range(5)]
    (data/'spider2-lite.jsonl').write_text('\n'.join(json.dumps(t) for t in tasks))
    gold = data/'evaluation_suite/gold'
    (gold/'exec_result').mkdir(parents=True)
    (gold/'spider2lite_eval.jsonl').write_text('\n'.join(json.dumps(dict(
        instance_id=t['instance_id'], condition_cols=[], ignore_order=True)) for t in tasks))
    for task in tasks:
        (gold/'exec_result'/f"{task['instance_id']}.csv").write_text('x\n1\n2\n2\n')

    def start(extra='', *, replicates=1):
        config = tmp_path/'test.toml'
        config.write_text(f'arms = ["gepa", "gepa_dynamic"]\nreplicates = {replicates}\nmax_iterations = 3\n'
                          'reflection_minibatch_size = 5\ngepa_components = "prompt"\n'
                          'candidate_repair_attempts = 0\ngenerated_per_iteration = 1\n'
                          'network_max_attempts = 1\n' + extra)
        root = tmp_path/'run'
        prepare(root, configuration(config), data)
        split, = read(root/'split.json')
        calls = []
        injected = {'phase': None, 'arm': None}

        async def fake(role, message, *, run_dir, **kwargs):
            run_dir.mkdir(parents=True)
            meta = experiment_context.get()
            calls.append((dict(meta), message))
            if injected['phase'] == meta['phase'] and injected['arm'] in (None, meta['arm']):
                injected['phase'] = None
                raise RuntimeError('offline provider unavailable')
            usage = {'input': 4, 'output': 3, 'cacheRead': 2, 'cacheWrite': 1,
                     'totalTokens': 10, 'cost': {'total': .01}}
            if role == 'agent':
                assert 'reference_sql' not in message
                fixed = 'preserve all duplicates' in kwargs['agent_version']['prompt']
                answer = 'SELECT x FROM items' if fixed and not meta['task_id'].startswith('syn-') else 'SELECT DISTINCT x FROM items'
                if meta['phase'] == 'checkpoint_holdout':
                    assert read(root/'state.json')['training_frozen']
                    assert (root/'holdout-plan.json').exists()
                (run_dir/'sql-tools.jsonl').write_text(json.dumps(
                    {'tool': 'execute_sql', 'arguments': {'sql': answer}, 'result': f"trace for {meta['task_id']}"}) + '\n')
            elif role == 'reflection':
                assert all(i not in message for i in split['ids']['valset'] + split['ids']['holdout'])
                answer = {1: 'preserve all duplicates', 2: '   ', 3: 'preserve all duplicates for each item'}[meta['iteration']]
            elif role == 'generator':
                ctx = kwargs['generator_context']
                assert ctx['optimization']['diagnosis'] is None
                assert ctx['changes'] and ctx['train_snapshot_sha256']
                assert {c['instance_id'] for c in ctx['cases']} <= set(split['ids']['train_initial'])
                candidate = dict(db='demo', question='Display one x for each item without deduplicating.',
                                 reference_sql='SELECT x FROM items', counterexample_sql='SELECT DISTINCT x FROM items',
                                 parent_failure_ids=[ctx['cases'][0]['instance_id']], targeted_change='Preserve duplicates',
                                 failure_hypothesis='May deduplicate', reference_explanation='One row per item', difficulty='easy')
                duplicate = {**candidate, 'question': ctx['cases'][0]['question']}
                rejected = {**candidate, 'question': 'Question rejected by independent review.'}
                save(run_dir/'candidates.json', [duplicate, rejected, candidate])
                answer = 'done'
            else:
                answer = json.dumps({'independent_sql':'SELECT x FROM items'} if meta['review_stage'] == 'solve' else
                                    {'approved':'Question rejected' not in message, 'reason':'Semantic critique',
                                     'defect_type':'question'})
            return dict(status='completed', answer=answer, usage=usage, run_id=meta['execution_id'])

        experiment = lambda: Experiment(root, role_runner=fake)
        return root, split, calls, injected, experiment

    return start



class GEPAExperimentTests(unittest.TestCase):
    def fixture(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        return prepare_fixture(Path(temporary.name))

    def test_pair_queue_refills_without_waiting_for_slower_pair(self):
        plans = [dict(split_seed=42, replicate_id=replicate, arm=arm)
                 for replicate in range(3) for arm in ('gepa', 'gepa_dynamic')]

        async def exercise():
            gates = [asyncio.Event() for _ in range(3)]
            running = [set() for _ in range(3)]
            ready = [asyncio.Event() for _ in range(3)]

            async def run_arm(plan):
                pair = plan['replicate_id']
                arm = plan['arm']
                running[pair].add(arm)
                if len(running[pair]) == 2:
                    ready[pair].set()
                await gates[pair].wait()
                running[pair].remove(arm)

            task = asyncio.create_task(run_pairs(plans, run_arm, max_parallel_pairs=2))
            for event in ready[:2]:
                await asyncio.wait_for(event.wait(), timeout=5)
            self.assertFalse(ready[2].is_set())
            gates[1].set()
            await asyncio.wait_for(ready[2].wait(), timeout=5)
            self.assertEqual([len(arms) for arms in running], [2, 0, 2])
            gates[0].set()
            gates[2].set()
            await asyncio.wait_for(task, timeout=5)

        asyncio.run(exercise())

    def test_pair_queue_drains_active_pairs_after_failure(self):
        plans = [dict(split_seed=42, replicate_id=replicate, arm=arm)
                 for replicate in range(3) for arm in ('gepa', 'gepa_dynamic')]

        async def exercise():
            both_pairs_started = asyncio.Event()
            failure_triggered = asyncio.Event()
            finish_other_pair = asyncio.Event()
            other_pair_finished = asyncio.Event()
            finish_sibling = asyncio.Event()
            started, finished = set(), set()

            async def run_arm(plan):
                pair = plan['replicate_id']
                arm = plan['arm']
                started.add((pair, arm))
                if len(started) == 4:
                    both_pairs_started.set()
                if (pair, arm) == (0, 'gepa'):
                    await both_pairs_started.wait()
                    failure_triggered.set()
                    raise RuntimeError('pair failed')
                if pair == 1:
                    await finish_other_pair.wait()
                elif pair == 0:
                    await finish_sibling.wait()
                finished.add((pair, arm))
                if (1, 'gepa') in finished and (1, 'gepa_dynamic') in finished:
                    other_pair_finished.set()

            task = asyncio.create_task(run_pairs(plans, run_arm, max_parallel_pairs=2))
            await asyncio.wait_for(failure_triggered.wait(), timeout=5)
            finish_other_pair.set()
            await asyncio.wait_for(other_pair_finished.wait(), timeout=5)
            self.assertFalse(task.done())
            finish_sibling.set()
            with self.assertRaisesRegex(RuntimeError, 'pair failed'):
                await asyncio.wait_for(task, timeout=5)
            self.assertEqual({pair for pair, _ in started}, {0, 1})
            self.assertEqual(finished, {(0, 'gepa_dynamic'), (1, 'gepa'), (1, 'gepa_dynamic')})

        asyncio.run(exercise())

    def test_two_pairs_share_model_slots_and_freeze_before_holdout(self):
        root, _, _, _, experiment = self.fixture()(
            'max_parallel_pairs = 2\nmax_concurrent_model_calls = 4\n',
            replicates=2)

        async def exercise():
            runner = experiment()
            fake = runner.role_runner
            at_baseline = set()
            ready = asyncio.Event()
            active = peak = 0

            async def provider(role, message, **kwargs):
                nonlocal active, peak
                active += 1
                peak = max(peak, active)
                try:
                    meta = experiment_context.get()
                    if meta['phase'] == 'gepa_valset' and meta['iteration'] == 0:
                        at_baseline.add((meta['replicate_id'], meta['arm']))
                        if len(at_baseline) == 4:
                            ready.set()
                        await asyncio.wait_for(ready.wait(), timeout=5)
                    if meta['phase'] == 'checkpoint_holdout':
                        state = read(root/'state.json')
                        self.assertTrue(state['training_frozen'])
                        self.assertEqual(len(state['arms']), 4)
                        self.assertTrue(all(arm['status'] == 'trained' for arm in state['arms'].values()))
                    await asyncio.sleep(0)
                    return await fake(role, message, **kwargs)
                finally:
                    active -= 1

            runner.role_runner = provider
            result = await runner.run()
            self.assertEqual(peak, 4)
            self.assertEqual(result['primary_pairs_complete'], 2)

        asyncio.run(exercise())

    def test_gepa_offline_protocol(self):
        root, split, calls, _, experiment = self.fixture()(
            'max_concurrent_model_calls = 2\n')
        tasks = split['train_initial'] + split['valset'] + split['holdout']
        assert make_split(tasks)['holdout'] == split['holdout']
        assert len(set(sum(split['ids'].values(), []))) == len(tasks)
        assert not calls
        fixed, dynamic = (root/'split-42/replicate-0'/arm for arm in ('gepa', 'gepa_dynamic'))
        async def run_with_concurrency_checks():
            runner = experiment()
            original = runner.role_runner
            phases = ('gepa_valset', 'checkpoint_holdout')
            arrivals = {phase: set() for phase in phases}
            ready = {phase: asyncio.Event() for phase in phases}
            active = peak = 0

            async def provider(role, message, **kwargs):
                nonlocal active, peak
                active += 1
                peak = max(peak, active)
                try:
                    meta = experiment_context.get()
                    phase = meta['phase']
                    if phase in phases and meta['iteration'] == 0:
                        arrivals[phase].add(meta['arm'])
                        if arrivals[phase] == {'gepa', 'gepa_dynamic'}:
                            ready[phase].set()
                        await asyncio.wait_for(ready[phase].wait(), timeout=5)
                    await asyncio.sleep(0)
                    return await original(role, message, **kwargs)
                finally:
                    active -= 1

            runner.role_runner = provider
            result = await runner.run()
            self.assertEqual(peak, 2)
            return result

        result = asyncio.run(run_with_concurrency_checks())
        for arm in (fixed, dynamic):
            self.assertIn('Base program full valset score', (arm/'engine/run_log.txt').read_text())
        assert result['primary_pairs_complete'] == 1
        assert result['primary_delta_accuracy'] == 0
        assert read(fixed/'rounds/0001.json')['accepted']
        perfect = read(fixed/'rounds/0002.json')
        assert perfect['skip_reason'] == 'all_scores_perfect'
        first = read(dynamic/'rounds/0001.json')
        assert len(first['parent_batch']) == 5 and len(set(first['parent_batch'])) == 3
        calls_in_stage = [m['task_id'] for m, _ in calls if m['arm'] == 'gepa_dynamic'
                          and m['phase'] == 'gepa_train_parent' and m['iteration'] == 1]
        assert sorted(calls_in_stage) == sorted(set(first['parent_batch']))
        second = read(dynamic/'rounds/0002.json')
        assert second['invalid_artifact'] and second['rejection'] and not second['accepted']
        assert second['parent_scores'] == [int(not i.startswith('syn-')) for i in second['parent_batch']]
        third = read(dynamic/'rounds/0003.json')
        assert third['rejection'] and 'invalid_artifact' not in third and not third['accepted']
        assert not any(m['arm'] == 'gepa_dynamic' and m['phase'] == 'gepa_train_candidate'
                       and m['iteration'] == 2 for m, _ in calls)
        syn, = {i for i in second['sampled_ids'] if i.startswith('syn-')}
        assert syn in second['reflected_ids']
        assert any(m['role'] == 'reflection' and f'trace for {syn}' in text for m, text in calls)
        admission, = (dynamic/'admissions').glob('*/admission.json')
        assert len(read(admission)['rejected']) == 2
        assert len(read(admission)['admitted']) == 1
        assert len(list((fixed/'holdout').glob('*/result.json'))) == 2
        assert any(r['role'] == 'reflection' for r in read(root/'ledger.json'))
        assert result['stability_pairs'] == 1
        count = len(calls)
        asyncio.run(experiment().run())
        assert len(calls) == count


    def test_gepa_resume_reuses_completed_operations(self):
        for crash in ('before_admission', 'before_sync', 'after_sync', 'provider'):
            with self.subTest(crash=crash):
                self.check_resume(crash)


    def check_resume(self, crash):
        extra = 'failure_policy = "strict"\n' if crash == 'provider' else ''
        root, split, calls, injected, experiment = self.fixture()(extra)
        dynamic = root/'split-42/replicate-0/gepa_dynamic'
        with ExitStack() as stack:
            if crash == 'before_admission':
                import sql_evolution.experiment as runner
                original = runner.save

                def fail(path, value):
                    if path.name == 'admission.json':
                        raise OSError('crash during admission')
                    original(path, value)

                stack.enter_context(patch.object(runner, 'save', fail))
            elif crash in ('before_sync', 'after_sync'):
                original = GEPAAdapter.apply_admission

                def fail(self, *args):
                    if crash == 'after_sync':
                        original(self, *args)
                    raise OSError('crash during admission synchronization')

                stack.enter_context(patch.object(GEPAAdapter, 'apply_admission', fail))
            else:
                injected.update(phase='gepa_reflection', arm='gepa_dynamic')
            with self.assertRaises((RuntimeError, OSError)):
                asyncio.run(experiment().run())
        assert not read(root/'state.json')['training_frozen']
        assert read(root/'summary.json')['status'] == 'incomplete'
        assert not any(m['phase'] == 'checkpoint_holdout' for m, _ in calls)
        arms = read(root/'state.json')['arms']
        assert next(v for k, v in arms.items() if k.endswith(':gepa'))['status'] == 'trained'
        fixed_train_calls = sum(m['arm'] == 'gepa' for m, _ in calls)
        asyncio.run(experiment().run())
        assert sum(m['arm'] == 'gepa' and m['phase'] != 'checkpoint_holdout' for m, _ in calls) == fixed_train_calls
        assert sum(m['role'] == 'generator' for m, _ in calls) == 1
        # The rejected semantic critique is checked twice, including across resume.
        assert sum(m['role'] == 'reviewer' for m, _ in calls) == 5
        admission, = (dynamic/'admissions').glob('*/admission.json')
        task, = read(admission)['admitted']
        trajectory = read(dynamic/'trajectory.json')
        assert len(trajectory['admissions']) == 1
        dataset = read(dynamic/'train-snapshots'/f"{trajectory['final_train_sha256']}.json")
        assert len(dataset['tasks']) == len(split['train_initial']) + 1
        assert task['task']['instance_id'] in dataset['references']
        if crash == 'provider':
            assert any(r['cost_status'] == 'unknown' for r in read(root/'ledger.json'))


    def test_rounds_continue_and_select_versions_with_unknown_cost(self):
        root, _, _, _, experiment = self.fixture()()
        runner = experiment()
        original = runner.role_runner

        async def provider(role, message, **kwargs):
            result = await original(role, message, **kwargs)
            if role == 'reflection' and experiment_context.get()['iteration'] == 1:
                result['usage'].pop('cost')
            return result

        runner.role_runner = provider
        result = asyncio.run(runner.run())
        assert all(a['reason'] == 'round_limit' for a in result['arms'])
        assert result['pairs'][0]['primary']['iteration'] == 3
        assert result['primary_pairs_complete'] == 1
        assert result['mean_stability_delta'] == {'rounds': 0, 'cost_usd': None}
        for arm in ('gepa', 'gepa_dynamic'):
            directory = root/'split-42/replicate-0'/arm
            baseline = read(directory/'versions/0000.json')
            candidate = read(directory/'versions/0001.json')
            assert baseline['training']['cost_usd'] == .01
            assert baseline['training'] == baseline['iteration_cost']
            assert candidate['training']['cost_usd'] is None
            assert candidate['training']['known_cost_usd'] == .08
            assert candidate['training']['tokens'] == 90
            assert candidate['training']['token_breakdown'] == {
                'input': 36, 'output': 27, 'cache_read': 18, 'cache_write': 9}
            assert candidate['iteration_cost']['tokens'] == 80
        assert all([p['candidate_id'] for p in a['points']] == [0, 1, 1, 1] for a in result['arms'])
        assert (root/'holdout-by-round.svg').exists()


    def test_full_artifact_roundtrip(self):
        from sql_evolution.artifacts import TOOL_DESCRIPTIONS
        base = {'prompt': 'base', 'skills': {'keep': 'Old skill'}, 'tool_descriptions': dict(TOOL_DESCRIPTIONS)}
        texts = candidate_texts(base, 'full')
        assert decode_candidate(texts, base, 'full') == base
        texts['skills'] = '{"new": "Revised skill"}'
        texts['tool_submit_sql'] = 'Submit final SQL.'
        updated = decode_candidate(texts, base, 'full')
        assert updated['skills'] == {'new': 'Revised skill'}
        assert updated['tool_descriptions']['submit_sql'] == 'Submit final SQL.'
        with self.assertRaises(ValueError):
            decode_candidate({**texts, 'skills': '{"../bad": "yes"}'}, base, 'full')

    def test_metric_budget_only_starts_affordable_complete_rounds(self):
        for budget, rounds, calls_used in ((2, 0, 1), (11, 0, 1), (12, 1, 12)):
            with self.subTest(budget=budget):
                root, _, calls, _, experiment = self.fixture()(
                    f'max_metric_calls = {budget}\ntraining_only = true\n')
                result = asyncio.run(experiment().run())
                for arm in result['arms']:
                    self.assertEqual(arm['completed_rounds'], rounds)
                    self.assertEqual(arm['logical_metric_calls'], calls_used)
                    self.assertEqual(arm['engine_metric_calls'], calls_used)
                    self.assertEqual(arm['reason'], 'metric_call_limit')
                before = len(calls)
                asyncio.run(experiment().run())
                self.assertEqual(len(calls), before)

    def test_rejects_unaffordable_baseline_before_model_execution(self):
        root, split, calls, _, experiment = self.fixture()('max_metric_calls = 1\n')
        runner = experiment()
        enlarged = {**split, 'valset': split['valset'] + split['holdout'],
                    'ids': {**split['ids'], 'valset': split['ids']['valset'] + split['ids']['holdout']}}
        from sql_evolution.gepa_experiment import train_arm
        with self.assertRaisesRegex(ValueError, 'baseline'):
            asyncio.run(train_arm(runner, enlarged, runner.manifest['planned_runs'][0]))
        self.assertEqual(calls, [])

    def test_pilot_leaves_holdout_for_main_experiment(self):
        root, _, calls, _, experiment = self.fixture()(
            'training_only = true\n')
        result = asyncio.run(experiment().run())
        assert result['training_only'] and result['status'] == 'complete'
        assert result['arms'][-1]['admission_rate'] == 1/3
        assert not any(m['phase'] == 'checkpoint_holdout' for m, _ in calls)
        assert not (root/'paired-tasks.json').exists()

    def test_shared_cooldown_applies_to_attempt_already_queued_for_slot(self):
        from sql_evolution.retries import RateLimitGate

        root, _, _, _, experiment = self.fixture()(
            'max_concurrent_model_calls = 1\n')

        async def exercise():
            runner = experiment()
            first_started = asyncio.Event()
            rate_limit_now = asyncio.Event()
            cooldown_started = asyncio.Event()
            end_cooldown = asyncio.Event()
            attempts = []
            now = 0

            async def wait_for_cooldown(seconds):
                nonlocal now
                cooldown_started.set()
                await end_cooldown.wait()
                now = max(now, seconds)

            async def provider(role, message, *, run_dir, **kwargs):
                run_dir.mkdir(parents=True)
                attempts.append(role)
                if len(attempts) == 1:
                    first_started.set()
                    await rate_limit_now.wait()
                    raise RuntimeError('HTTP 429 Too Many Requests')
                return {'status': 'completed', 'answer': 'done', 'usage': {'cost': {'total': .01}}}

            runner.role_runner = provider
            runner.rate_limit_gate = RateLimitGate(clock=lambda: now, sleep=wait_for_cooldown)
            first = asyncio.create_task(runner.execute('reflection', 'test', root/'first', metadata={'arm': 'gepa'}))
            await asyncio.wait_for(first_started.wait(), timeout=5)
            second = asyncio.create_task(runner.execute('generator', 'test', root/'second', metadata={'arm': 'gepa_dynamic'}))
            await asyncio.sleep(0)
            rate_limit_now.set()
            await asyncio.wait_for(cooldown_started.wait(), timeout=5)
            self.assertEqual(attempts, ['reflection'])
            end_cooldown.set()
            await asyncio.wait_for(asyncio.gather(first, second), timeout=5)
            self.assertCountEqual(attempts, ['reflection', 'reflection', 'generator'])

        asyncio.run(exercise())

    def test_unchanged_agent_version_reuses_cached_task_evaluations(self):
        root, split, calls, _, experiment = self.fixture()('training_only = true\n')
        runner = experiment()
        original_provider = runner.role_runner

        async def always_perfect(role, message, *, run_dir, agent_version=None, **kwargs):
            if role == 'agent':
                # Always return the correct SQL so every round stays on the base version.
                agent_version = {**agent_version, 'prompt': 'IMPROVED'}
            return await original_provider(role, message, run_dir=run_dir, agent_version=agent_version, **kwargs)

        runner.role_runner = always_perfect
        asyncio.run(runner.run())
        for arm in ('gepa', 'gepa_dynamic'):
            train_calls = [(m['agent_version'], m['task_id']) for m, _ in calls
                           if m['arm'] == arm and m['phase'] == 'gepa_train_parent']
            # Each (agent_version, task_id) must be evaluated at most once across all 3 rounds.
            self.assertEqual(len(train_calls), len(set(train_calls)),
                             f'Duplicate model calls for unchanged version in {arm}: {train_calls}')

    def test_cache_runs_only_new_tasks_for_same_version_and_reruns_on_version_change(self):
        root, split, calls, _, experiment = self.fixture()('training_only = true\n')
        asyncio.run(experiment().run())
        dyn = root/'split-42/replicate-0/gepa_dynamic'
        admitted, = (dyn/'admissions').glob('*/admission.json')
        syn = read(admitted)['admitted'][0]['task']['instance_id']
        # In round 1 train_candidate evaluated the accepted version on initial train tasks.
        r1_cand = [m for m, _ in calls if m['arm'] == 'gepa_dynamic'
                   and m['phase'] == 'gepa_train_candidate' and m['iteration'] == 1]
        self.assertEqual(len(r1_cand), len(split['train_initial']))
        accepted_version = r1_cand[0]['agent_version']
        # In round 2 train_parent uses the same accepted version plus the newly admitted task:
        # only the new synthetic task should trigger a model call.
        r2_parent = [m for m, _ in calls if m['arm'] == 'gepa_dynamic'
                     and m['phase'] == 'gepa_train_parent' and m['iteration'] == 2]
        self.assertEqual([m['task_id'] for m in r2_parent], [syn])
        self.assertEqual(r2_parent[0]['agent_version'], accepted_version)
        # Every (agent_version, task_id) across all training evaluations is executed at most once,
        # while a changed agent_version evaluates fresh.
        all_dyn_train = [(m['agent_version'], m['task_id']) for m, _ in calls
                         if m['arm'] == 'gepa_dynamic' and m['phase'] in ('gepa_train_parent', 'gepa_train_candidate')]
        self.assertEqual(len(all_dyn_train), len(set(all_dyn_train)))
        self.assertGreaterEqual(len({v for v, _ in all_dyn_train}), 2)

    def test_gepa_upgrade_runner_allows_orchestration_updates_on_resume(self):
        from sql_evolution.experiment import ROOT, fingerprint, resume_fingerprint, upgrade_runner
        root, _, _, _, _ = self.fixture()('training_only = true\n')
        manifest = read(root/'manifest.json')
        target = str((ROOT/'src/sql_evolution/gepa_experiment.py').resolve())
        changed = {**fingerprint(Path(manifest['data_dir'])), target: 'upgraded-hash'}
        with patch('sql_evolution.experiment.fingerprint', return_value=changed):
            upgrade_runner(root)
        self.assertEqual(resume_fingerprint(root, manifest)[target], 'upgraded-hash')

    def test_decode_candidate_normalizes_skill_slugs(self):
        from sql_evolution.experiment import ROOT
        from sql_evolution.gepa_experiment import candidate_texts, decode_candidate
        from sql_evolution.artifacts import current_version
        base = current_version(ROOT)
        cand = candidate_texts(base, 'full')
        cand['skills'] = json.dumps({
            'Date_Parsing': 'Use DATE() for dates.',
            'haversine_distance': 'Compute great-circle distance.',
            'window functions': 'Prefer ROW_NUMBER().',
        })
        decoded = decode_candidate(cand, base, 'full')
        self.assertEqual(set(decoded['skills']), {'date-parsing', 'haversine-distance', 'window-functions'})

    def test_no_op_mutation_is_rejected_without_accepting_or_running_valset(self):
        root, _, calls, _, experiment = self.fixture()('training_only = true\n')
        runner = experiment()
        original_provider = runner.role_runner

        async def no_op_reflection(role, message, *, run_dir, **kwargs):
            if role == 'reflection':
                run_dir.mkdir(parents=True)
                # Return the exact unchanged base prompt -> no-op mutation.
                return {'status': 'completed', 'answer': f"```\n{runner.base['prompt']}\n```",
                        'usage': {'cost': {'total': .001}}}
            return await original_provider(role, message, run_dir=run_dir, **kwargs)

        runner.role_runner = no_op_reflection
        asyncio.run(runner.run())
        for arm in ('gepa', 'gepa_dynamic'):
            arm_dir = root/'split-42/replicate-0'/arm
            self.assertEqual(list((arm_dir/'accepted').glob('*.json')), [])
            # Only baseline valset (iteration 0) should run; no extra valsets for no-op mutations.
            val_iters = {m['iteration'] for m, _ in calls if m['arm'] == arm and m['phase'] == 'gepa_valset'}
            self.assertEqual(val_iters, {0})
            r1 = read(arm_dir/'rounds/0001.json')
            self.assertTrue(r1.get('no_op_mutation'))
