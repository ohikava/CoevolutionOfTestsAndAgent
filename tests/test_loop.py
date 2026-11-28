"""Synthetic scoring preserves rows and keeps references outside solver input."""
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import AsyncMock, patch

from sql_evolution.artifacts import current_version
from sql_evolution.loop import compare_rows, run_cycle, run_synthetic
from sql_evolution.pi import ROOT


class LoopTests(unittest.IsolatedAsyncioTestCase):
    def test_whole_row_comparison(self):
        def table(rows):
            return {'columns': ['x', 'y'], 'rows': rows, 'truncated': False}
        gold = table([[1, None], [2, 0], [2, 0]])
        self.assertTrue(compare_rows(table([[2, 0], [1, None], [2, 0]]), gold))
        self.assertFalse(compare_rows(table([[1, 0], [2, None], [2, 0]]), gold))
        self.assertFalse(compare_rows(table([[1, None], [2, 0]]), gold))
        with self.assertRaises(ValueError):
            compare_rows({**gold, 'truncated': True}, gold)

    async def test_synthetic_inputs_and_failure_accounting(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / 'resource/databases').mkdir(parents=True)
            with sqlite3.connect(root / 'resource/databases/demo.sqlite') as db:
                db.executescript('CREATE TABLE t(x INT); INSERT INTO t VALUES(1),(1),(NULL);')
            (root / 'spider2-lite.jsonl').write_text(json.dumps({'instance_id': 'local001', 'db': 'demo'}) + '\n')
            generation = root / 'generation'
            generation.mkdir()
            tasks = [{'instance_id': 'synth-demo-001', 'db': 'demo', 'question': 'Return all x values.'}]
            (generation / 'tasks.json').write_text(json.dumps(tasks))
            (generation / 'references.json').write_text(json.dumps([{**tasks[0], 'reference_sql': 'SELECT x FROM t',
                'failure_hypothesis': 'PRIVATE HYPOTHESIS'}]))
            import hashlib
            digest = hashlib.sha256((root / 'resource/databases/demo.sqlite').read_bytes()).hexdigest()
            (generation / 'context.json').write_text(json.dumps({'database_sha256': {'demo': digest}}))
            async def solve(role, message, **kwargs):
                self.assertNotIn('PRIVATE', message)
                self.assertNotIn('SELECT x FROM t', message)
                self.assertEqual(set(kwargs['sql_context']), {'db', 'url', 'max_tool_calls', 'max_turns'})
                return {'answer': 'SELECT x FROM t', 'usage': {'totalTokens': 42, 'cost': {'total': 0.01}}}
            with patch('sql_evolution.loop.run_role', side_effect=solve):
                result = await run_synthetic(generation, agent_version=current_version(ROOT), output_dir=root / 'success', data_dir=root)
            self.assertEqual(result['correct'], 1)
            self.assertEqual(result['total_tokens'], 42)
            with patch('sql_evolution.loop.run_role', side_effect=RuntimeError('Budget exhausted')):
                result = await run_synthetic(generation, agent_version=current_version(ROOT), output_dir=root / 'failure', data_dir=root)
            self.assertEqual(result['correct'], 0)
            self.assertEqual(result['scored'], 1)
            oversized = 'WITH RECURSIVE n(x) AS (VALUES(1) UNION ALL SELECT x+1 FROM n WHERE x<1001) SELECT x FROM n'
            with self.subTest('oversized answer'), patch('sql_evolution.loop.run_role', return_value={'answer': oversized}):
                result = await run_synthetic(generation, agent_version=current_version(ROOT),
                                             output_dir=root / 'oversized', data_dir=root)
                self.assertEqual(result['scored'], 1)
                self.assertEqual(result['accuracy'], 0)
            with self.subTest('provider failure'), patch('sql_evolution.loop.run_role', side_effect=TimeoutError()):
                result = await run_synthetic(generation, agent_version=current_version(ROOT),
                                             output_dir=root / 'timeout', data_dir=root)
                self.assertEqual(result['scored'], 0)
                self.assertFalse(result['correctness_evaluated'])
                self.assertIsNone(result['accuracy'])
                record = json.loads((root / 'timeout/evaluation.jsonl').read_text())
                self.assertEqual((record['status'], record['score']), ('evaluation_error', None))
            fixture = [{'table': 't', 'columns': ['x'], 'rows': [[7]]}]
            (generation / 'references.json').write_text(json.dumps([
                {**tasks[0], 'reference_sql': 'SELECT x FROM t', 'fixture': fixture}]))

            async def solve_on_fixture(role, message, **kwargs):
                self.assertEqual(kwargs['sql_context']['fixture'], fixture)
                self.assertIn('synthetic database assigned', message)
                return {'answer': 'SELECT x FROM t WHERE x = 7'}

            with patch('sql_evolution.loop.run_role', side_effect=solve_on_fixture):
                result = await run_synthetic(generation, agent_version=current_version(ROOT),
                                             output_dir=root / 'fixture', data_dir=root)
            self.assertEqual(result['correct'], 1)

    async def test_rejected_optimization_does_not_generate(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            batch = root / 'baseline'
            batch.mkdir()
            (batch / 'summary.json').write_text(json.dumps({'correct': 1}))
            with patch('sql_evolution.loop.optimize', new_callable=AsyncMock, return_value={'status': 'rejected'}), \
                 patch('sql_evolution.loop.generate', new_callable=AsyncMock) as generator:
                report = await run_cycle(batch_dir=batch, output_dir=root / 'cycle')
            self.assertEqual(report['status'], 'optimization_rejected')
            generator.assert_not_awaited()
            self.assertTrue((root / 'cycle/report.json').exists())

    async def test_cycle_runs_only_updated_solver_on_synthetic_tasks(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            batch = root / 'baseline'
            batch.mkdir()
            (batch / 'summary.json').write_text(json.dumps({'correct': 0}))
            (batch / 'manifest.json').write_text(json.dumps({'max_tool_calls': 20, 'max_turns': 12}))
            candidate = current_version(ROOT)
            candidate['prompt'] += '\nUpdated solver.'
            async def accepted(*args, output_dir, **kwargs):
                self.assertTrue(kwargs['langfuse'])
                from sql_evolution.tracing import session_id
                self.assertEqual(session_id.get(), 'cycle')
                output_dir.mkdir()
                (output_dir / 'candidate.json').write_text(json.dumps(candidate))
                return {'status': 'accepted'}
            with patch('sql_evolution.loop.optimize', side_effect=accepted), \
                 patch('sql_evolution.loop.generate', new_callable=AsyncMock, return_value={'status': 'pending_semantic_review'}) as generator, \
                 patch('sql_evolution.loop.run_synthetic', new_callable=AsyncMock, return_value={'correct': 1, 'correctness_evaluated': True}) as synthetic:
                report = await run_cycle(batch_dir=batch, output_dir=root / 'cycle', langfuse=True)
            self.assertTrue(generator.await_args.kwargs['langfuse'])
            from sql_evolution.tracing import session_id
            self.assertIsNone(session_id.get())
            synthetic.assert_awaited_once()
            call = synthetic.await_args
            self.assertEqual(call.kwargs['agent_version'], candidate)
            self.assertTrue(call.kwargs['langfuse'])
            self.assertEqual(call.kwargs['output_dir'], (root / 'cycle/synthetic-candidate').resolve())
            self.assertEqual(set(report['synthetic']), {'candidate'})
            self.assertNotIn('synthetic_paired', report)
            self.assertFalse((root / 'cycle/synthetic-parent').exists())
            with patch('sql_evolution.loop.optimize', side_effect=accepted), \
                 patch('sql_evolution.loop.generate', return_value={'status': 'pending_semantic_review'}), \
                 patch('sql_evolution.loop.run_synthetic', return_value={'accuracy': None, 'correctness_evaluated': False}):
                report = await run_cycle(batch_dir=batch, output_dir=root / 'incomplete/cycle', langfuse=True)
            self.assertEqual(report['status'], 'incomplete')
