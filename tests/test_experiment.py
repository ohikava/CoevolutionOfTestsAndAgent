"""Protocol tests use real SQLite/evaluation and fake model calls (no paid calls)."""
import copy
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch, MagicMock

from sql_evolution.datasets import save, read, snapshot, make_split
from sql_evolution.experiment import Experiment, DEFAULTS, prepare, upgrade_runner, fingerprint, resume_fingerprint, ROOT
from sql_evolution.reporting import stability
from sql_evolution.accounting import collect, totals
from sql_evolution.optimizer import build_context
from sql_evolution.tracing import deliver_outbox, enqueue_scores


class ProtocolTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.data=self.root/'data'
        dbs=self.data/'resource/databases'
        dbs.mkdir(parents=True)
        with sqlite3.connect(dbs/'demo.sqlite') as db:
            db.executescript('CREATE TABLE items(x INTEGER); INSERT INTO items VALUES(1),(2),(2);')
        tasks=[dict(instance_id=f'local{i:03}',db='demo',question=f'Return all item x values, case {i}.') for i in range(5)]
        (self.data/'spider2-lite.jsonl').write_text('\n'.join(json.dumps(t) for t in tasks))
        gold=self.data/'evaluation_suite/gold'
        (gold/'exec_result').mkdir(parents=True)
        (gold/'spider2lite_eval.jsonl').write_text('\n'.join(json.dumps(dict(instance_id=t['instance_id'],condition_cols=[],ignore_order=True)) for t in tasks))
        for task in tasks:
            (gold/'exec_result'/f"{task['instance_id']}.csv").write_text('x\n1\n2\n2\n')
        self.calls=[]
        self.fail_at=None
        self.good=False
        self.regress=False
        self.reject_review=False
        self.use_fixture=False

    def config(self, **overrides):
        return {**DEFAULTS,'candidate_repair_attempts':0,'failure_policy':'strict','replicates':1,'max_iterations':3,'checkpoint_iterations':[0,1,2,3],
                'generated_per_iteration':1,**overrides}

    async def fake(self,role,message,*,run_dir,**kwargs):
        run_dir.mkdir(parents=True)
        context=__import__('sql_evolution.tracing',fromlist=['experiment_context']).experiment_context.get()
        self.calls.append(dict(context))
        if self.fail_at and context.get('phase')==self.fail_at:
            self.fail_at=None
            save(run_dir/'result.json',{'status':'error','usage':{'totalTokens':2}})
            raise RuntimeError('provider unavailable')
        usage={'totalTokens':10,'input':6,'output':4,'cost':{'total':.01}}
        if role=='agent':
            self.assertNotIn('reference_sql',message)
            self.assertNotIn('failure_hypothesis',message)
            answer='SELECT x FROM items' if self.good else 'SELECT DISTINCT x FROM items'
            if self.regress and 'local001' in message and 'A valid change' not in kwargs['agent_version']['prompt']:
                answer='SELECT x FROM items'
            if 'syn-' in message:
                if self.use_fixture:
                    self.assertEqual(kwargs['sql_context']['fixture'],
                                     [{'table':'items','columns':['x'],'rows':[[3],[4]]}])
                    self.assertIn('synthetic database assigned', message)
                    answer='SELECT x FROM items'
                else:
                    self.assertNotIn('fixture', kwargs['sql_context'])
                    answer='SELECT DISTINCT x FROM items'
            if context['phase']=='checkpoint_holdout':
                self.assertTrue(read(self.directory/'state.json')['training_frozen'])
                arms=read(self.directory/'state.json')['arms']
                self.assertTrue(all(a['status']=='trained' for a in arms.values()))
            # Long Unicode result for optimizer pagination; no gold context.
            (run_dir/'sql-tools.jsonl').write_text(json.dumps({'tool':'execute_sql','arguments':{'sql':answer},'result':'😀Ж'*5000})+'\n')
            return dict(status='completed',answer=answer,usage=usage,run_id=context['execution_id'])
        if role=='optimizer':
            ctx=kwargs['optimizer_context']
            self.assertTrue(all(c['instance_id'] not in {t['instance_id'] for t in read(self.directory/'split.json')[0]['holdout']} for c in ctx['cases']))
            candidate=copy.deepcopy(ctx['version'])
            if context['iteration']==1:
                candidate['prompt']+='\nA valid change that may regress.'
            save(run_dir/'candidate.json',candidate)
            save(run_dir/'optimization.json',dict(diagnosis='test',expected_effect='test',evidence_ids=[c['instance_id'] for c in ctx['cases'] if c['evaluation']['score']==0]))
            return dict(status='completed',answer='done',usage=usage)
        if role=='generator':
            ctx=kwargs['generator_context']
            failures=[c for c in ctx['cases'] if c['evaluation']['score']==0]
            candidate=dict(db='demo',question=f'Return x for every item, preserving duplicates, generated iteration {context["iteration"]}.',
                reference_sql='SELECT x FROM items',counterexample_sql='SELECT DISTINCT x FROM items',
                parent_failure_ids=[failures[0]['instance_id']],targeted_change='Preserve duplicates',
                failure_hypothesis='May deduplicate',reference_explanation='One value per item',difficulty='easy')
            if self.use_fixture:
                candidate.update(question='Return x for all items whose x value is at least 3.',
                                 reference_sql='SELECT x FROM items WHERE x >= 3',
                                 counterexample_sql='SELECT x FROM items WHERE x > 3',
                                 fixture=[{'table':'items','columns':['x'],'rows':[[3],[4]]}])
            save(run_dir/'candidates.json',[candidate])
            return dict(status='completed',answer='done',usage=usage)
        independent = 'SELECT x FROM items WHERE x >= 3' if self.use_fixture else 'SELECT x FROM items'
        review = ({'independent_sql': independent} if json.loads(message)['stage'] == 'solve' else
                  {'approved': not self.reject_review, 'reason': 'One row per item', 'defect_type':'question'})
        return dict(status='completed', answer=json.dumps(review), usage=usage)

    async def create_run(self, cfg=None):
        self.directory=self.root/'experiment'
        prepare(self.directory,cfg or self.config(),self.data)
        return Experiment(self.directory,role_runner=self.fake)

    async def test_old_synthetic_provenance_is_private_in_optimizer_observations(self):
        experiment = await self.create_run(self.config(max_iterations=1, checkpoint_iterations=[0, 1]))
        experiment.url = 'http://127.0.0.1:8000'
        await experiment.train(read(self.directory/'split.json')[0], 0, 'dynamic')
        cp = read(self.directory/'split-42/replicate-0/dynamic/checkpoints/1.json')
        batch = Path(cp['batch'])
        origins = read(batch/'provenance.json')
        synthetic_id, = cp['dataset']['references']
        self.assertIn('review', origins[synthetic_id])
        origins[synthetic_id]['private_extension'] = 'answer key'
        save(batch/'provenance.json', origins)
        case = next(c for c in build_context(batch)['cases'] if c['instance_id'] == synthetic_id)
        self.assertEqual(set(case['provenance']), {'source','parent_failure_ids','created_iteration','agent_version','review_status'})

    async def test_resume_restores_accuracy_for_unchanged_checkpoint(self):
        self.regress = True
        experiment = await self.create_run(self.config(network_max_attempts=1))
        split = read(self.directory/'split.json')[0]
        experiment.url = 'http://127.0.0.1:8000'
        async def interrupt(role, message, **kwargs):
            from sql_evolution.tracing import experiment_context
            if role == 'optimizer' and experiment_context.get()['iteration'] == 2:
                raise RuntimeError('interrupted during round two')
            return await self.fake(role, message, **kwargs)
        experiment.role_runner = interrupt
        with self.assertRaisesRegex(RuntimeError, 'interrupted during round two'):
            await experiment.train(split, 0, 'static')
        resumed = Experiment(self.directory, role_runner=self.fake)
        resumed.url = experiment.url
        await resumed.train(split, 0, 'static')
        checkpoints = self.directory/'split-42/replicate-0/static/checkpoints'
        final = read(checkpoints/'3.json')
        self.assertNotEqual(read(checkpoints/'0.json')['score'], read(checkpoints/'1.json')['score'])
        self.assertEqual(final['score'], read(Path(final['batch'])/'summary.json'))

    async def test_attempt_accounting_reads_each_events_file_once(self):
        from sql_evolution import pi
        experiment = await self.create_run()
        recovered = []
        async def model(role, message, *, run_dir, **kwargs):
            run_dir.mkdir()
            (run_dir/'events.jsonl').write_text('')
            return {'status': 'completed', 'answer':'ok', 'usage':{'cost':{'total':.1}}}
        experiment.role_runner = model
        meta = dict(arm='static',split_seed=42,replicate_id=0,phase='optimization')
        with patch.object(pi, '_recover_usage', side_effect=lambda path, result: recovered.append(path)):
            for number in range(3):
                await experiment.execute('optimizer','test',self.directory/str(number),metadata=meta)
            records = experiment.training_records(meta)
        self.assertEqual(len(records), 3)
        self.assertEqual(len(recovered), 3)
        self.assertEqual(totals(records), totals(collect(self.directory)))

    async def test_provider_budget_exhaustion_is_not_a_scored_solver_failure(self):
        experiment = await self.create_run(self.config(network_max_attempts=1))
        async def unavailable(role, message, **kwargs):
            raise RuntimeError('Provider budget exhausted')
        experiment.role_runner = unavailable
        execution = self.directory/'provider-budget'
        with self.assertRaisesRegex(RuntimeError, 'Provider budget exhausted'):
            await experiment.execute('agent', 'question', execution, metadata={})
        self.assertFalse((execution/'completed.json').exists())

    async def test_full_protocol_unchanged_growth_barrier_and_resume(self):
        experiment=await self.create_run()
        report=await experiment.run()
        self.assertEqual(report['status'],'complete')
        final={r['arm']:r for r in report['finals']}
        self.assertEqual(final['static']['train_size'],4)
        self.assertEqual(final['dynamic']['train_size'],7)
        self.assertEqual(final['dynamic']['optimizer_calls'],3)
        self.assertEqual(final['dynamic']['unchanged'],2)
        self.assertIsNone(final['dynamic']['stable_iteration'])
        root=self.directory/'split-42/replicate-0/dynamic'
        ctx=build_context(Path(read(root/'checkpoints/3.json')['batch']))
        self.assertTrue(any(c['instance_id'].startswith('syn-') and c['evaluation']['score']==0 for c in ctx['cases']))
        self.assertGreater(ctx['cases'][0]['trace'][0]['total_length'],8000)
        ledger=collect(self.directory)
        self.assertEqual(len(ledger),len(self.calls))
        calls=len(self.calls)
        await Experiment(self.directory,role_runner=self.fake).run()
        self.assertEqual(len(self.calls),calls)
        self.assertEqual(len(collect(self.directory)),calls)
        self.assertTrue((self.directory/'holdout-iteration.svg').exists())

    async def test_perfect_initial_score_consumes_full_horizon_without_optimizer(self):
        self.good=True
        experiment=await self.create_run(self.config(max_iterations=30,checkpoint_iterations=[0,5,10,15,20,25,30],
                                                     challenge_solved_train=True))
        report=await experiment.run()
        self.assertFalse(any(c['role'] in ('optimizer','generator') for c in self.calls))
        self.assertTrue(all(r['iterations']==30 and r['unchanged']==30 for r in report['finals']))
        self.assertTrue(all(r['stable_iteration']==0 for r in report['finals']))
        self.assertTrue((self.directory/'split-42/replicate-0/dynamic/checkpoints/30.json').exists())

    async def test_saturated_dynamic_train_can_supply_evidence_in_the_same_round(self):
        experiment = await self.create_run(self.config(max_iterations=2, checkpoint_iterations=[0,1,2],
                                                       challenge_solved_train=True))
        from sql_evolution.tracing import experiment_context

        async def model(role, message, *, run_dir, **kwargs):
            result = await self.fake(role, message, run_dir=run_dir, **kwargs)
            meta = experiment_context.get()
            if role == 'agent' and kwargs['agent_version'] != experiment.base:
                misses_new_task = meta['phase'] == 'train_extension' and meta['iteration'] == 2
                result['answer'] = 'SELECT DISTINCT x FROM items' if misses_new_task else 'SELECT x FROM items'
            if role == 'optimizer' and meta['iteration'] == 2:
                candidate = read(run_dir/'candidate.json')
                candidate['prompt'] += '\nUse the evidence from the new synthetic failure.'
                save(run_dir/'candidate.json', candidate)
            return result

        experiment.role_runner = model
        report = await experiment.run()
        base = self.directory/'split-42/replicate-0'
        first = read(base/'dynamic/checkpoints/1.json')
        second = read(base/'dynamic/checkpoints/2.json')
        self.assertEqual(first['score']['accuracy'], 1)
        self.assertEqual(second['generation_source_iteration'], 1)
        self.assertEqual(second['generation_timing'], 'before_optimization')
        failed_id, = second['newly_failed_synthetic_ids']
        self.assertEqual(second['optimizer_input_synthetic_failure_ids'], [failed_id])
        self.assertEqual(second['optimizer_cited_synthetic_failure_ids'], [failed_id])
        self.assertEqual(second['comparison']['fixed'], [failed_id])
        self.assertTrue(second['applied_with_synthetic_evidence'])
        self.assertEqual(second['score']['accuracy'], 1)
        self.assertEqual([c['iteration'] for c in self.calls if c['role']=='generator'], [1,2])
        self.assertEqual(read(base/'static/checkpoints/1.json')['generation_status'], 'disabled_by_protocol')
        finals = {f['arm']: f for f in report['finals']}
        self.assertEqual(finals['dynamic']['applied_rounds_with_synthetic_evidence'], 1)
        self.assertEqual(finals['static']['optimizer_rounds'], 1)

    async def test_fixture_admission_and_scoring_in_dynamic_train(self):
        self.use_fixture = True
        experiment = await self.create_run(self.config(max_iterations=1, checkpoint_iterations=[0, 1]))
        await experiment.run()
        checkpoint = read(self.directory/'split-42/replicate-0/dynamic/checkpoints/1.json')
        task_id, = checkpoint['dataset']['references']
        self.assertIn('fixture', checkpoint['dataset']['references'][task_id])
        evaluation = read(Path(checkpoint['batch'])/task_id/'evaluation.json')
        self.assertEqual(evaluation['metric'], 'synthetic-mutation-fixture-v2')
        # The unfiltered submission matches on the fixture, but includes extra rows on the original data.
        self.assertEqual(evaluation['score'], 1)
        context = build_context(Path(checkpoint['batch']))
        case = next(c for c in context['cases'] if c['instance_id'] == task_id)
        self.assertEqual(case['evaluation']['dataset_matches'], {'fixture': True})

    async def test_provider_failure_preserves_other_arm_and_resume(self):
        experiment=await self.create_run(self.config(network_max_attempts=1, network_retry_delay_seconds=0))
        self.fail_at='candidate_validation'
        with self.assertRaisesRegex(RuntimeError,'interrupted'):
            await experiment.run()
        state=read(self.directory/'state.json')
        self.assertFalse(state['training_frozen'])
        self.assertEqual(state['arms']['42:0:dynamic']['status'],'trained')
        self.assertFalse(any(c['phase']=='checkpoint_holdout' for c in self.calls))
        report=await Experiment(self.directory,role_runner=self.fake).run()
        self.assertEqual(report['status'],'complete')
        ledger=collect(self.directory)
        self.assertEqual(len(ledger),len(self.calls))
        self.assertIsNone(totals(ledger)['cost_usd'])
        self.assertGreater(totals(ledger)['known_cost_usd'],0)
        self.assertTrue(any(r['attempt']==2 for r in ledger))

    async def test_transient_provider_error_retries_and_accounts_for_both_attempts(self):
        experiment=await self.create_run(self.config(network_retry_delay_seconds=0))
        self.fail_at='initial_train'
        result=await experiment.run()
        self.assertEqual(result['status'],'complete')
        failures=[r for r in collect(self.directory) if r['status']=='error']
        self.assertEqual(len(failures),1)
        self.assertTrue(any(r['attempt']==2 for r in collect(self.directory)))
        self.assertEqual(len(collect(self.directory)),len(self.calls))
        finished=len(self.calls)
        await Experiment(self.directory,role_runner=self.fake).run()
        self.assertEqual(len(self.calls),finished)

    async def test_bounded_retries_stop_after_three_attempts(self):
        experiment=await self.create_run(self.config(network_retry_delay_seconds=0))
        calls=[]
        async def unavailable(role,message,*,run_dir,**kwargs):
            run_dir.mkdir()
            calls.append(run_dir)
            save(run_dir/'result.json',{'status':'error','usage':{'totalTokens':1}})
            raise RuntimeError('UND_ERR_CONNECT_TIMEOUT')
        experiment.role_runner=unavailable
        with self.assertRaisesRegex(RuntimeError,'CONNECT_TIMEOUT'):
            await experiment.execute('agent','question',self.directory/'unavailable',metadata={})
        self.assertEqual(len(calls),3)
        self.assertEqual(len(collect(self.directory)),3)

    async def test_runner_upgrade_keeps_partial_results_and_frozen_manifest(self):
        experiment=await self.create_run(self.config(network_retry_delay_seconds=0))
        manifest_path=self.directory/'manifest.json'
        manifest=read(manifest_path)
        current=manifest['files'].copy()
        manifest['files'][str(ROOT/'src/sql_evolution/batch.py')]='old-batch-hash'
        manifest['files'].pop(str(ROOT/'src/sql_evolution/progress.py'),None)
        save(manifest_path,manifest)
        legacy=manifest['files'].copy()
        failed=False
        original=self.fake
        async def partially_fail(role,message,**kwargs):
            nonlocal failed
            context=__import__('sql_evolution.tracing',fromlist=['experiment_context']).experiment_context.get()
            if not failed and role=='agent' and context['arm']=='static' and len(self.calls)==1:
                failed=True
                kwargs['run_dir'].mkdir()
                raise ValueError('Permanent test failure')
            return await original(role,message,**kwargs)
        with patch('sql_evolution.experiment.fingerprint',return_value=legacy):
            with self.assertRaisesRegex(RuntimeError,'interrupted'):
                await Experiment(self.directory,role_runner=partially_fail).run()
        static_calls=[c for c in self.calls if c['arm']=='static']
        completed_id=static_calls[0]['task_id']
        with self.assertRaisesRegex(ValueError,'changed'):
            await Experiment(self.directory,role_runner=self.fake).run()
        upgrade_runner(self.directory)
        self.assertEqual(read(manifest_path),manifest)
        self.assertEqual(resume_fingerprint(self.directory,manifest),current)
        result=await Experiment(self.directory,role_runner=self.fake).run()
        self.assertEqual(result['status'],'complete')
        count=sum(c['task_id']==completed_id and c['arm']=='static' and c['phase']=='initial_train' for c in self.calls)
        self.assertEqual(count,1)
        self.assertTrue((self.directory/'runner-upgrades.json').exists())
        changed=current.copy()
        changed[str(self.data/'spider2-lite.jsonl')]='changed-data'
        with patch('sql_evolution.experiment.fingerprint',return_value=changed):
            with self.assertRaisesRegex(ValueError,'Cannot upgrade'):
                upgrade_runner(self.directory)

    def test_retry_classification_avoids_permanent_and_solver_failures(self):
        from sql_evolution.retries import transient_error
        for message in ('UND_ERR_CONNECT_TIMEOUT','HTTP 503','429 Too many requests','ECONNRESET',
                        'Upstream error from Relace: The model stopped before completing the response.'):
            self.assertTrue(transient_error(RuntimeError(message)))
        for message in ('Turn budget exhausted (12)','Invalid API key','HTTP 401 unauthorized','SQL syntax error','No such file'):
            self.assertFalse(transient_error(RuntimeError(message)))

    async def test_regression_applies_and_last_version_persists(self):
        self.regress=True
        experiment=await self.create_run()
        await experiment.run()
        root=self.directory/'split-42/replicate-0/static/checkpoints'
        first=read(root/'1.json')
        self.assertIn('local001',first['comparison']['regressed'])
        self.assertEqual(first['update_status'],'applied')
        self.assertEqual(first['version'],read(root/'3.json')['version'])
        self.assertNotEqual(first['version'],read(root/'0.json')['version'])

    async def test_zero_semantic_admissions_and_multiple_repeat_barrier(self):
        self.reject_review=True
        experiment=await self.create_run(self.config(split_seeds=[42,43],replicates=2,max_iterations=1,checkpoint_iterations=[0,1]))
        result=await experiment.run()
        self.assertEqual(len(result['finals']),8)
        self.assertTrue(all(r['train_size']==4 for r in result['finals']))
        self.assertTrue(all(r['iterations']==1 for r in result['finals']))
        self.assertEqual(result['manual_rejection_audit'], {'sample_size':1, 'reviewed':0, 'disagreements':0})
        import csv
        from sql_evolution.reporting import audit_counts, write_csv
        audit_path = self.directory/'semantic-rejection-audit.csv'
        with audit_path.open(newline='') as file:
            entry, = list(csv.DictReader(file))
        self.assertEqual(entry['automated_decision'], 'rejected')
        self.assertTrue((self.directory/entry['candidate_path']).is_file())
        write_csv(audit_path, [{**entry, 'manual_decision':'approve'}])
        self.assertEqual(audit_counts(audit_path)['disagreements'], 1)
        first_holdout=next(i for i,c in enumerate(self.calls) if c['phase']=='checkpoint_holdout')
        self.assertFalse(any(c['phase']!='checkpoint_holdout' for c in self.calls[first_holdout:]))

    def test_stability_exact_threshold_late_regression_and_incomplete(self):
        def points(scores):
            return [dict(iteration=i*5,score={'valid':s is not None,'accuracy':s},training={'cost_usd':i}) for i,s in enumerate(scores)]
        self.assertEqual(stability(points([.7,.8,.8,.8]))['stable_iteration'],5)
        self.assertIsNone(stability(points([.8,.8,.7,.8]))['stable_iteration'])
        self.assertEqual(stability(points([.7,.7,.8]))['stability_reason'],'insufficient_subsequent_checkpoints')
        self.assertEqual(stability(points([.8,None,.8]))['stability_status'],'incomplete')
        self.assertEqual(stability(points([.8,.8,.8]))['training_cost_to_stability'],0)

    async def test_saved_pi_result_recovers_without_new_model_call(self):
        experiment=await self.create_run()
        directory=self.directory/'recovery'
        target=directory/'attempt-0001'
        (target/'pi').mkdir(parents=True)
        save(target/'execution.json',{'execution_id':'previous','attempt':1,'role':'agent'})
        save(target/'pi/result.json',{'status':'completed','answer':'SELECT x FROM items','usage':{'cost':{'total':.01}}})
        result, path=await experiment.execute('agent','same message',directory,metadata={})
        self.assertEqual(result['execution_id'],'previous')
        self.assertEqual(path,target)
        self.assertEqual(len(self.calls),0)
        self.assertEqual(len(collect(self.directory)),1)

    def test_partial_turn_cost_is_unknown_with_known_subtotal(self):
        target=self.root/'attempt'
        target.mkdir()
        save(target/'execution.json',{'execution_id':'partial','attempt':1,'role':'agent'})
        save(target/'result.json',{'status':'completed'})
        messages=[{'type':'message_end','message':{'role':'assistant','usage':{'totalTokens':10,'cost':{'total':.02}}}},
                  {'type':'message_end','message':{'role':'assistant','usage':{'totalTokens':5}}}]
        (target/'events.jsonl').write_text(''.join(json.dumps(m)+'\n' for m in messages))
        value=totals(collect(self.root))
        self.assertIsNone(value['cost_usd'])
        self.assertEqual(value['known_cost_usd'],.02)
        self.assertEqual(value['tokens'],15)
        with (target/'events.jsonl').open('a') as out:
            out.write('{"type":')
        self.assertIsNone(totals(collect(self.root))['cost_usd'])

    def test_split_and_admission_guards(self):
        tasks=[dict(instance_id=str(i),db=str(i//2),question='q') for i in range(8)]
        split=make_split(tasks,mode='database')
        self.assertFalse({t['db'] for t in split['train']} & {t['db'] for t in split['holdout']})
        with self.assertRaises(ValueError):
            snapshot(tasks[:1],{'0':{'reference_sql':'SELECT 1'}},{'0':{'source':'synthetic','review_status':'pending_semantic_review'}})

    def test_event_outbox_confirms_existing_observation_without_resending(self):
        from sql_evolution.tracing import enqueue_event, deliver_events
        enqueue_event(self.root,'key','iteration-summary',{'arm':'dynamic'},{'accuracy':.8})
        client=MagicMock()
        client.api.observations.get_many.return_value.data=[object()]
        self.assertEqual(deliver_events(self.root,client),0)
        client.start_as_current_observation.assert_not_called()
        self.assertEqual(deliver_events(self.root,client),0)
        self.assertEqual(client.api.observations.get_many.call_count,1)

    def test_score_outbox_retries_stable_id_and_verifies_delivery(self):
        row=dict(evaluation_id='id',instance_id='task',trace_id='trace',status='evaluation_error',score=None)
        enqueue_scores(self.root,row)
        enqueue_scores(self.root,row)
        paths=list((self.root/'telemetry-outbox').glob('*.json'))
        self.assertEqual(len(paths),2)
        client=MagicMock()
        client.api.scores.get_many.side_effect=lambda **kwargs: type('Response',(),{'data':[type('Score',(),{'id':i})() for i in kwargs['id'].split(',')]})()
        with patch('sql_evolution.tracing.export_experiments',return_value='delivered'):
            deliver_outbox(self.root,client)
            self.assertEqual(read(self.root/'telemetry.json')['telemetry_status'],'delivered')
            count=client.create_score.call_count
            deliver_outbox(self.root,client)
            self.assertEqual(client.create_score.call_count,count)
        self.assertTrue(all(read(p)['name']!='correctness' for p in paths))

    async def test_resume_relocates_missing_data_dir_and_execution_dir(self):
        directory = self.root / 'portable-run'
        prepare(directory, self.config(), self.data)
        manifest_path = directory / 'manifest.json'
        manifest = read(manifest_path)
        manifest['data_dir'] = '/nonexistent/other-machine/data/spider2/spider2-lite'
        save(manifest_path, manifest)
        with patch('sql_evolution.experiment.DEFAULT_DATA', self.data):
            exp = Experiment(directory, role_runner=self.fake)
        self.assertEqual(exp.data_dir, self.data.resolve())
        task_dir = directory / 'split-42/replicate-0/static/initial-train/local000'
        attempt_dir = task_dir / 'attempt-0001'
        attempt_dir.mkdir(parents=True)
        save(task_dir / 'completed.json', {
            'result': {'status': 'completed', 'answer': 'SELECT 1'},
            'execution_dir': '/nonexistent/other-machine/runs/portable-run/split-42/replicate-0/static/initial-train/local000/attempt-0001',
        })
        result, resolved = await exp._execute_attempt('agent', 'msg', task_dir, metadata={})
        self.assertEqual(result['answer'], 'SELECT 1')
        self.assertEqual(resolved, attempt_dir)

    def test_gepa_resume_warns_instead_of_failing_on_env_mismatch(self):
        from sql_evolution.experiment import GEPA_DEFAULTS
        directory = self.root / 'gepa-portable'
        cfg = {**DEFAULTS, **GEPA_DEFAULTS, 'arms': ['gepa', 'gepa_dynamic'], 'replicates': 1, 'max_iterations': 1}
        prepare(directory, cfg, self.data)
        manifest_path = directory / 'manifest.json'
        manifest = read(manifest_path)
        manifest['python'] = '3.11.0-other-os'
        manifest['node'] = 'v18.0.0'
        manifest['python_packages'] = {'gepa': '0.1.4'}
        save(manifest_path, manifest)
        exp = Experiment(directory, role_runner=self.fake)
        self.assertEqual(exp.root, directory.resolve())
        # Strict integrity checks still fail if gepa_version mismatches
        manifest['gepa_version'] = '0.0.0-mismatch'
        save(manifest_path, manifest)
        with self.assertRaises(ValueError):
            Experiment(directory, role_runner=self.fake)

    async def test_launch_with_s3_sync_pulls_missing_resume_and_wraps_with_sync(self):
        import argparse
        from contextlib import asynccontextmanager
        from sql_evolution.experiment import launch

        directory = self.root / 'remote-only-run'
        pulled = []
        synced = []

        def fake_pull(run_dir):
            pulled.append(Path(run_dir))
            prepare(Path(run_dir), self.config(), self.data)
            return {'downloaded': 1, 'skipped': 0, 'bytes': 10}

        @asynccontextmanager
        async def fake_periodic(run_dir, *, enabled=True, interval=300.0):
            synced.append((Path(run_dir), enabled, interval))
            yield

        args = argparse.Namespace(
            config=None, output_dir=None, resume=directory, upgrade_runner=False,
            static_workers=None, dynamic_workers=None, service_url=None,
            dry_run=True, langfuse=False, s3_sync=True, s3_sync_interval=45.0,
        )
        with patch('sql_evolution.s3.pull_if_missing', side_effect=fake_pull), \
             patch('sql_evolution.s3.periodic_s3_sync', side_effect=fake_periodic):
            await launch(args)
        self.assertEqual(pulled, [directory.resolve()])
        self.assertEqual(synced, [(directory.resolve(), False, 45.0)])
