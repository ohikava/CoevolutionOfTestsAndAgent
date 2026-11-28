"""Transport retries and author correction/re-review are separate, resumable paths."""
from collections import Counter
from contextlib import redirect_stdout
import copy
import io
import json
import unittest
from unittest.mock import patch

import test_experiment as protocol
from sql_evolution.datasets import read, save
from sql_evolution.experiment import Experiment
from sql_evolution.tracing import experiment_context


class CandidateRepairTests(unittest.IsolatedAsyncioTestCase):
    setUp = protocol.ProtocolTests.setUp
    config = protocol.ProtocolTests.config
    fake = protocol.ProtocolTests.fake
    create_run = protocol.ProtocolTests.create_run

    async def setup_experiment(self):
        return await self.create_run(self.config(failure_policy='continue', recovery_wait_seconds=0,
            network_retry_delay_seconds=0, candidate_repair_attempts=2,
            max_iterations=1, checkpoint_iterations=[0,1]))

    async def run_quietly(self,experiment):
        with redirect_stdout(io.StringIO()):
            return await experiment.run()

    def admission(self):
        return read(self.directory/'split-42/replicate-0/dynamic/iteration-1/generation/admission.json')

    async def test_historical_review_records_are_not_model_inputs(self):
        experiment = await self.create_run(self.config(max_iterations=2,checkpoint_iterations=[0,1,2]))
        experiment.url = 'http://127.0.0.1:8000'
        arm = self.directory/'split-42/replicate-0/dynamic'
        save(arm/'generation-history.json', [{
            'question': 'Previously reviewed question', 'status': 'admitted',
            'review': {'independent_sql':'PRIVATE_HISTORICAL_SQL'},
            'rejection_codes': [{'nested':'PRIVATE_HISTORICAL_SQL'}],
            'reason': {'unexpected':'PRIVATE_HISTORICAL_SQL'},
        }])
        observed = []
        async def model(role, message, **kwargs):
            if role in ('optimizer', 'generator'):
                context = kwargs[role+'_context']
                contents = json.dumps(context) + message
                self.assertNotIn('PRIVATE_HISTORICAL_SQL', contents)
                self.assertNotIn('independent_sql', contents)
                observed.append(role)
            return await self.fake(role, message, **kwargs)
        experiment.role_runner = model
        await experiment.train(read(self.directory/'split.json')[0],0,'dynamic')
        self.assertEqual(observed, ['optimizer','generator','optimizer','generator'])

    async def test_blind_solution_and_critique_retry_invalid_json_separately(self):
        experiment = await self.create_run(self.config(max_iterations=1, checkpoint_iterations=[0,1]))
        experiment.url = 'http://127.0.0.1:8000'
        requests = []
        async def model(role, message, **kwargs):
            result = await self.fake(role, message, **kwargs)
            if role == 'reviewer':
                payload = json.loads(message)
                stage = payload.get('stage')
                requests.append(stage)
                if stage == 'solve':
                    self.assertEqual(set(payload), {'stage','db','question','schema'})
                if requests.count(stage) == 1:
                    result['answer'] = '[]'
                elif stage == 'solve':
                    result['answer'] = json.dumps({'independent_sql':'SELECT x FROM items'})
                else:
                    self.assertIn('reference_sql', payload)
                    result['answer'] = json.dumps({'approved':True,'reason':'One row per item.'})
            return result
        experiment.role_runner = model
        await experiment.train(read(self.directory/'split.json')[0], 0, 'dynamic')
        self.assertEqual(requests, ['solve','solve','critique','critique'])
        self.assertEqual(len(self.admission()['admitted']), 1)

    async def test_403_retries_identical_review_and_does_not_request_task_repair(self):
        experiment = await self.setup_experiment()
        requests = []
        async def model(role,message,**kwargs):
            if role == 'reviewer':
                requests.append(message)
                if len(requests) <= 2:
                    kwargs['run_dir'].mkdir()
                    raise RuntimeError('403 "Access denied by security policy."')
            return await self.fake(role,message,**kwargs)
        experiment.role_runner = model
        result = await self.run_quietly(experiment)
        self.assertEqual(result['status'],'complete')
        self.assertEqual(len(requests),4)
        self.assertEqual(len(set(requests[:3])),1)
        self.assertEqual(json.loads(requests[-1])['stage'], 'critique')
        self.assertEqual(len(self.admission()['admitted']),1)
        self.assertFalse(any(c['phase']=='generation_repair' for c in self.calls))
        self.assertFalse(self.admission()['stage_errors'])

    async def test_resume_after_critique_failure_reuses_blind_answer(self):
        experiment = await self.create_run(self.config(max_iterations=1, checkpoint_iterations=[0,1],
                                                       network_max_attempts=1))
        split = read(self.directory/'split.json')[0]
        experiment.url = 'http://127.0.0.1:8000'
        stages = []
        async def model(role, message, **kwargs):
            if role == 'reviewer':
                stage = json.loads(message)['stage']
                stages.append(stage)
                if stages == ['solve','critique']:
                    raise RuntimeError('interrupted during critique')
            return await self.fake(role, message, **kwargs)
        experiment.role_runner = model
        with self.assertRaisesRegex(RuntimeError, 'interrupted during critique'):
            await experiment.train(split, 0, 'dynamic')
        resumed = Experiment(self.directory, role_runner=model)
        resumed.url = experiment.url
        await resumed.train(split, 0, 'dynamic')
        self.assertEqual(stages, ['solve','critique','critique'])
        self.assertEqual(len(self.admission()['admitted']), 1)

    async def test_semantic_rejection_is_returned_to_generator_and_revised_case_is_reviewed(self):
        experiment = await self.setup_experiment()
        reviews = 0
        feedbacks = []
        async def model(role,message,**kwargs):
            nonlocal reviews
            result = await self.fake(role,message,**kwargs)
            if role == 'reviewer' and json.loads(message)['stage'] == 'critique':
                reviews += 1
                if reviews == 1:
                    result['answer'] = json.dumps({'approved':False,'reason':'Clarify duplicate handling.'})
            if role == 'generator' and experiment_context.get()['phase']=='generation_repair':
                feedback = kwargs['generator_context']['repair_feedback']
                feedbacks.append(feedback)
                self.assertIn('Clarify duplicate handling',message)
                corrected = copy.deepcopy(feedback['rejected_candidate'])
                corrected['question'] += ' Explicitly retain every duplicate value, one row per item.'
                save(kwargs['run_dir']/'candidates.json',[corrected])
            return result
        experiment.role_runner = model
        await self.run_quietly(experiment)
        self.assertEqual(reviews,2)
        self.assertEqual(len(feedbacks),1)
        self.assertFalse(feedbacks[0]['rejection']['review']['approved'])
        self.assertTrue(feedbacks[0]['rejection']['independent_result_matches_reference'])
        admitted = self.admission()['admitted']
        self.assertEqual(len(admitted),1)
        self.assertIn('Explicitly retain',admitted[0]['task']['question'])
        self.assertEqual(len(admitted[0]['provenance']['review']['repair_history']),1)
        count = len(self.calls)
        await self.run_quietly(Experiment(self.directory,role_runner=model))
        self.assertEqual(len(self.calls),count)

    async def test_invalid_sql_returns_execution_error_and_allows_same_question_with_fixed_sql(self):
        experiment = await self.setup_experiment()
        repair_questions = []
        async def model(role,message,**kwargs):
            result = await self.fake(role,message,**kwargs)
            if role == 'generator':
                context = kwargs['generator_context']
                if 'repair_feedback' in context:
                    feedback = context['repair_feedback']
                    self.assertIn('no such column',feedback['rejection']['reason'])
                    candidate = copy.deepcopy(feedback['rejected_candidate'])
                    repair_questions.append(candidate['question'])
                    candidate['reference_sql'] = 'SELECT x FROM items'
                else:
                    candidate = read(kwargs['run_dir']/'candidates.json')[0]
                    candidate['reference_sql'] = 'SELECT missing_column FROM items'
                save(kwargs['run_dir']/'candidates.json',[candidate])
            return result
        experiment.role_runner = model
        await self.run_quietly(experiment)
        admitted = self.admission()['admitted']
        self.assertEqual(len(admitted),1)
        self.assertEqual(admitted[0]['task']['question'],repair_questions[0])
        self.assertEqual(sum(c['role']=='reviewer' for c in self.calls),2)

    async def test_duplicate_task_feedback_does_not_remove_training_question_from_dedup(self):
        experiment = await self.setup_experiment()
        duplicate = read(self.directory/'split.json')[0]['train'][0]['question']
        async def model(role,message,**kwargs):
            result = await self.fake(role,message,**kwargs)
            if role == 'generator':
                context = kwargs['generator_context']
                candidate = read(kwargs['run_dir']/'candidates.json')[0]
                if 'repair_feedback' in context:
                    self.assertIn(duplicate,context['existing_questions'])
                    self.assertIn('duplicate',context['repair_feedback']['rejection']['reason'])
                    candidate['question'] = 'For each item output x, keeping one row for every item including duplicates.'
                else:
                    candidate['question'] = duplicate
                save(kwargs['run_dir']/'candidates.json',[candidate])
            return result
        experiment.role_runner = model
        await self.run_quietly(experiment)
        self.assertEqual(len(self.admission()['admitted']),1)
        self.assertNotEqual(self.admission()['admitted'][0]['task']['question'],duplicate)

    async def test_repair_exhaustion_is_bounded_and_keeps_arm_running(self):
        experiment = await self.setup_experiment()
        async def model(role,message,**kwargs):
            result = await self.fake(role,message,**kwargs)
            if role == 'generator' and 'repair_feedback' in kwargs['generator_context']:
                feedback = kwargs['generator_context']['repair_feedback']
                candidate = copy.deepcopy(feedback['rejected_candidate'])
                candidate['question'] += f" Revision {feedback['repair_attempt']}."
                save(kwargs['run_dir']/'candidates.json',[candidate])
            if role == 'reviewer' and json.loads(message)['stage'] == 'critique':
                result['answer'] = json.dumps({'approved':False,'reason':'Still ambiguous.'})
            return result
        experiment.role_runner = model
        report = await self.run_quietly(experiment)
        self.assertEqual(report['status'],'complete')
        self.assertEqual(sum(c['phase']=='generation_repair' for c in self.calls),2)
        self.assertEqual(sum(c['role']=='reviewer' for c in self.calls),6)
        self.assertEqual(len(self.admission()['admitted']),0)
        self.assertEqual(len(self.admission()['rejected'][0]['repair_history']),2)

    async def test_independent_result_mismatch_is_reported_as_actual_repair_reason(self):
        experiment = await self.setup_experiment()
        reviews = 0
        async def model(role,message,**kwargs):
            nonlocal reviews
            result = await self.fake(role,message,**kwargs)
            if role == 'reviewer' and json.loads(message)['stage'] == 'solve':
                reviews += 1
                if reviews == 1:
                    result['answer'] = json.dumps({'independent_sql':'SELECT DISTINCT x FROM items'})
            if role == 'generator' and 'repair_feedback' in kwargs['generator_context']:
                feedback = kwargs['generator_context']['repair_feedback']
                self.assertIn('independent_sql_result_mismatch',feedback['rejection']['reason'])
                candidate = copy.deepcopy(feedback['rejected_candidate'])
                candidate['question'] += ' Include duplicate x values explicitly.'
                save(kwargs['run_dir']/'candidates.json',[candidate])
            return result
        experiment.role_runner = model
        await self.run_quietly(experiment)
        self.assertEqual(reviews,2)
        self.assertEqual(len(self.admission()['admitted']),1)

    async def test_stage_restart_reuses_completed_revision_and_review(self):
        experiment = await self.setup_experiment()
        reviews = 0
        failed = False
        async def model(role,message,**kwargs):
            nonlocal reviews
            result = await self.fake(role,message,**kwargs)
            if role == 'reviewer' and json.loads(message)['stage'] == 'critique':
                reviews += 1
                if reviews == 1:
                    result['answer'] = json.dumps({'approved':False,'reason':'Clarify output.'})
            if role == 'generator' and 'repair_feedback' in kwargs['generator_context']:
                candidate = copy.deepcopy(kwargs['generator_context']['repair_feedback']['rejected_candidate'])
                candidate['question'] += ' Output exactly one column x for each item.'
                save(kwargs['run_dir']/'candidates.json',[candidate])
            return result
        def interrupted_save(path,value):
            nonlocal failed
            if path.name == 'admission.json' and not failed:
                failed = True
                raise RuntimeError('simulated restart after repaired review')
            return save(path,value)
        experiment.role_runner = model
        with patch('sql_evolution.experiment.save',side_effect=interrupted_save):
            await self.run_quietly(experiment)
        self.assertEqual(reviews,2)
        self.assertEqual(sum(c['phase']=='generation_repair' for c in self.calls),1)
        self.assertEqual(len(self.admission()['admitted']),1)
