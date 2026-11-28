"""Dataset selection, task isolation and batch failure handling, without LLM calls."""

import asyncio
import io
import json
import sqlite3
from pathlib import Path
import tempfile
import unittest
from unittest.mock import AsyncMock, patch

from sql_evolution.agent import run_sample, select_tasks, task_message, validate_sql_context
from sql_evolution.evaluation import evaluate_run
from sql_evolution.optimizer import build_context


class SampleTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.data = self.root / 'data'
        (self.data / 'resource/documents').mkdir(parents=True)
        (self.data / 'resource/documents/guide.md').write_text('Task-specific formula.')
        self.tasks = [dict(instance_id=f'local{i:03}', db='demo', question=f'Question {i}',
                           external_knowledge='guide.md' if i == 1 else None) for i in range(1, 5)]
        rows = self.tasks + [dict(instance_id='bq001', db='cloud')]
        (self.data / 'spider2-lite.jsonl').write_text('\n'.join(json.dumps(t) for t in rows))
        (self.data / 'resource/databases').mkdir()
        with sqlite3.connect(self.data / 'resource/databases/demo.sqlite') as conn:
            conn.execute('CREATE TABLE items(id INTEGER)')
        gold = self.data / 'evaluation_suite/gold'
        (gold / 'exec_result').mkdir(parents=True)
        (gold / 'spider2lite_eval.jsonl').write_text('\n'.join(json.dumps(
            dict(instance_id=t['instance_id'], condition_cols=[], ignore_order=True))
            for t in self.tasks))
        for task in self.tasks:
            (gold / 'exec_result' / f"{task['instance_id']}.csv").write_text('answer\n2\n')

    def tearDown(self):
        self.temp.cleanup()

    async def test_reproducible_selection_and_explicit_order(self):
        first = select_tasks(self.data, limit=2, seed=42)
        self.assertEqual(first, select_tasks(self.data, limit=2, seed=42))
        self.assertEqual(len(first), 2)
        self.assertEqual(len(select_tasks(self.data, limit=None)), 4)
        self.assertEqual([t['instance_id'] for t in select_tasks(self.data, ids=['local003', 'local001'])],
                         ['local003', 'local001'])
        for ids in [['bq001'], ['local001', 'local001'], []]:
            with self.assertRaises(ValueError):
                select_tasks(self.data, ids=ids)

    async def test_context_includes_only_task_and_document(self):
        task = dict(self.tasks[0], gold_sql='SECRET_REFERENCE')
        message = task_message(task, self.data)
        self.assertIn('Task-specific formula.', message)
        self.assertNotIn('SECRET_REFERENCE', message)
        with self.assertRaises(ValueError):
            task_message(dict(task, external_knowledge='../../../gold.sql'), self.data)

    async def test_dry_run_never_calls_model(self):
        with patch('sql_evolution.agent.run_role', new_callable=AsyncMock) as role:
            result = await run_sample(data_dir=self.data, limit=2, dry_run=True,
                                      output_dir=self.root / 'dry')
            role.assert_not_awaited()
        self.assertEqual(result['statuses'], {'prepared': 2})
        self.assertTrue((self.root / 'dry/tasks.json').is_file())

    async def test_one_failed_task_does_not_skip_remaining_tasks(self):
        async def execute(role, message, *, sql_context, run_dir, langfuse, agent_version):
            self.assertEqual(role, 'agent')
            self.assertEqual(sql_context['db'], 'demo')
            run_dir.mkdir()
            if 'local001' in message:
                raise RuntimeError('provider failed')
            if 'local003' in message:
                raise RuntimeError('Turn budget exhausted (12)')
            return {'status': 'completed', 'answer': 'SELECT 2',
                    'usage': {'totalTokens': 17, 'cost': {'total': 0.01}}}
        health = io.BytesIO(b'{"read_only":true}')
        catalog = io.BytesIO(b'{"databases":[{"db":"demo"}]}')
        with patch.dict('os.environ', {'OPENROUTER_API_KEY': 'test'}), \
             patch('sql_evolution.agent.urlopen', side_effect=[health, catalog]), \
             patch('sql_evolution.agent.run_role', side_effect=execute):
            result = await run_sample(data_dir=self.data, ids=['local001', 'local002', 'local003'],
                                      output_dir=self.root / 'batch')
        self.assertEqual(result['statuses'], {'error': 2, 'completed': 1})
        self.assertEqual(result['total_tokens'], 17)
        self.assertFalse(result['correctness_evaluated'])
        self.assertIsNone(result['evaluation']['accuracy'])
        self.assertEqual(result['evaluation']['statuses'], {'evaluation_error': 1, 'missing_submission': 1, 'correct': 1})
        self.assertEqual((self.root / 'batch/submissions/local002.sql').read_text(), 'SELECT 2\n')
        records = (self.root / 'batch/results.jsonl').read_text().splitlines()
        self.assertEqual(len(records), 3)
        offline = evaluate_run(self.root / 'batch', data_dir=self.data)
        self.assertEqual(offline, result['evaluation'])
        with self.assertRaisesRegex(ValueError, 'infrastructure'):
            build_context(self.root / 'batch')

    async def test_interrupted_sample_marks_partial_summary_incomplete(self):
        health = io.BytesIO(b'{"read_only":true}')
        catalog = io.BytesIO(b'{"databases":[{"db":"demo"}]}')
        with patch.dict('os.environ', {'OPENROUTER_API_KEY': 'test'}), \
             patch('sql_evolution.agent.urlopen', side_effect=[health, catalog]), \
             patch('sql_evolution.agent.run_role', side_effect=[
                 {'status': 'completed', 'answer': 'SELECT 2'}, asyncio.CancelledError()]):
            with self.assertRaises(asyncio.CancelledError):
                await run_sample(data_dir=self.data, ids=['local001', 'local002'],
                                 output_dir=self.root / 'partial')
        summary = json.loads((self.root / 'partial/summary.json').read_text())
        self.assertFalse(summary['correctness_evaluated'])
        self.assertIsNone(summary['evaluation']['accuracy'])
        rescored = evaluate_run(self.root / 'partial', data_dir=self.data)
        self.assertFalse(rescored['correctness_evaluated'])
        self.assertIsNone(rescored['accuracy'])
        self.assertEqual(rescored['statuses'], {'correct': 1, 'evaluation_error': 1})

    async def test_service_must_be_local_and_budgets_positive(self):
        context = {'db': 'demo', 'url': 'http://127.0.0.1:8000', 'max_turns': 12, 'max_tool_calls': 20}
        for override in [{'url': 'https://example.com'}, {'max_turns': 0}, {'max_tool_calls': True}]:
            with self.assertRaises(ValueError):
                validate_sql_context(dict(context, **override))


if __name__ == '__main__':
    unittest.main()
