"""Execution scoring with real SQLite and gold CSV fixtures; no LLM calls."""

import io
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from sql_evolution.evaluation import Evaluator, compare_rows, compare_tables, evaluate_run, read_table
from sql_evolution.batch import summary
from sql_evolution.diagnostics import fixture_original_diagnostic, spider_table_diagnostics


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / 'resource/databases').mkdir(parents=True)
        self.db = self.root / 'resource/databases/demo.sqlite'
        with sqlite3.connect(self.db) as conn:
            conn.executescript('CREATE TABLE items(id INTEGER, name TEXT);'
                               "INSERT INTO items VALUES (1,'a'),(2,'b'),(2,'b');")
        self.tasks = [{'instance_id': 'local001', 'db': 'demo'}]
        (self.root / 'spider2-lite.jsonl').write_text(json.dumps(self.tasks[0]) + '\n')
        self.gold = self.root / 'evaluation_suite/gold'
        (self.gold / 'exec_result').mkdir(parents=True)
        self.standard = {'instance_id': 'local001', 'condition_cols': [], 'ignore_order': True}
        self.configure('expected\n1\n2\n2\n')

    def tearDown(self):
        self.temp.cleanup()

    def configure(self, content):
        (self.gold / 'spider2lite_eval.jsonl').write_text(json.dumps(self.standard) + '\n')
        (self.gold / 'exec_result/local001.csv').write_text(content)

    def test_execution_equivalence_and_duplicates(self):
        evaluator = Evaluator(self.root)
        self.assertEqual(evaluator.evaluate('local001', 'SELECT id AS renamed FROM items ORDER BY id DESC')['score'], 1)
        self.assertEqual(evaluator.evaluate('local001', 'SELECT DISTINCT id FROM items')['status'], 'incorrect')
        self.assertEqual(evaluator.evaluate('local001', 'SELECT 999')['score'], 0)
        self.assertEqual(evaluator.evaluate('local001', '```sql\nSELECT id FROM items\n```')['score'], 1)

    def test_column_selection_and_benchmark_semantics(self):
        self.standard['condition_cols'] = [1]
        self.configure('ignored,value\nx,1\ny,2\nz,2\n')
        evaluator = Evaluator(self.root)
        self.assertEqual(evaluator.evaluate('local001', 'SELECT name, id FROM items')['score'], 1)
        # Benchmark compares columns independently, even when row associations differ.
        self.assertTrue(compare_tables([[1, 2], ['b', 'a']], [[1, 2], ['a', 'b']], ignore_order=True))
        self.assertFalse(compare_tables([[2, 1]], [[1, 2]], ignore_order=False))
        self.assertTrue(compare_tables([[1.009]], [[1.0]]))
        self.assertFalse(compare_tables([[1.02]], [[1.0]]))
        self.assertEqual(read_table(io.StringIO('a,b\nNULL,"a,b"\n')), [[0], ['a,b']])

    def test_alternative_gold_and_per_alternative_conditions(self):
        (self.gold / 'exec_result/local001.csv').unlink()
        (self.gold / 'exec_result/local001_a.csv').write_text('a,b\nwrong,99\n')
        (self.gold / 'exec_result/local001_b.csv').write_text('a,b\n1,x\n2,y\n2,z\n')
        self.standard['condition_cols'] = [[1], [0]]
        (self.gold / 'spider2lite_eval.jsonl').write_text(json.dumps(self.standard))
        result = Evaluator(self.root).evaluate('local001', 'SELECT id FROM items')
        self.assertEqual(result['matched_gold'], 'local001_b.csv')
        self.assertEqual(result['diagnostics']['spider']['required_rows'], 'match')
        self.assertEqual(result['diagnostics']['spider']['full_rows'], 'mismatch')
        self.assertEqual(result['diagnostics']['spider']['alternatives'][1]['full_reason'], 'missing_columns')

    def test_spider_diagnostics_distinguish_marginals_from_complete_rows(self):
        self.standard['condition_cols'] = [1]
        self.configure('name,id\na,2\nb,1\nb,2\n')
        result = Evaluator(self.root).evaluate('local001', 'SELECT id, name FROM items')
        self.assertEqual(result['score'], 1)
        diagnostic = result['diagnostics']['spider']
        self.assertEqual(diagnostic['required_rows'], 'match')
        self.assertEqual(diagnostic['full_rows'], 'mismatch')
        self.assertEqual(diagnostic['alternatives'][0]['condition_cols'], [1])
        self.standard['condition_cols'] = []
        self.configure('name,id\na,2\nb,1\nb,2\n')
        result = Evaluator(self.root).evaluate('local001', 'SELECT id, name FROM items')
        self.assertEqual(result['score'], 1)
        self.assertEqual(result['diagnostics']['spider']['required_rows'], 'mismatch')

    def test_full_rows_accepts_other_gold_reordered_columns_duplicates_extras_and_tolerance(self):
        refs = [(Path('a.csv'), [['x', 'y', 'y'], [1, 2, 2]], [1]),
                (Path('b.csv'), [['a', 'b', 'b'], [1, 2, 2]], [1])]
        pred = [[2.009, 1.001, 2.0], ['unused'] * 3, ['b', 'a', 'b']]
        result = spider_table_diagnostics(pred, refs, ignore_order=True)
        self.assertEqual(result['full_rows'], 'match')
        self.assertEqual([a['full_rows'] for a in result['alternatives']], ['mismatch', 'match'])
        self.assertEqual(result['predicted_columns'], 3)
        self.assertEqual(result['alternatives'][1]['gold_columns'], 2)
        self.assertEqual(spider_table_diagnostics(pred, refs, ignore_order=False)['full_rows'], 'mismatch')

    def test_diagnostic_reports_resource_limits_without_marking_official_failure(self):
        ref = [list(range(1000)), list(range(999, -1, -1))]
        refs = [(Path('a.csv'), ref, [])]
        self.assertEqual(spider_table_diagnostics(ref, refs, ignore_order=True)['full_rows'], 'inconclusive')
        refs.append((Path('b.csv'), [[0], [1]], []))
        self.assertEqual(spider_table_diagnostics(ref, refs, ignore_order=True)['full_rows'], 'inconclusive')

    def test_fixture_original_and_legacy_summary(self):
        service = Evaluator(self.root).service
        # These two return the same rows on a fixture containing only id=2.
        reference = 'SELECT id FROM items WHERE id = 2'
        self.assertEqual(fixture_original_diagnostic(service, 'demo', 'SELECT id FROM items', reference),
                         'mismatch')
        missing = fixture_original_diagnostic(service, 'demo', 'SELECT * FROM missing', reference)
        self.assertEqual(missing, 'inconclusive')
        empty = 'SELECT id FROM items WHERE 0'
        self.assertEqual(fixture_original_diagnostic(service, 'demo', empty, empty), 'both_empty')
        records = [{'instance_id': 'local1', 'score': 1, 'metric': 'spider2-lite-column-v1'},
                   {'instance_id': 'syn1', 'score': 1, 'metric': 'synthetic-mutation-fixture-v2',
                    'diagnostics': {'fixture_original': 'mismatch'}}]
        value = summary(records, {'local1': {'source': 'original'}, 'syn1': {'source': 'synthetic'}})
        self.assertEqual(value['accuracy'], 1)
        self.assertEqual(value['diagnostics']['spider_official_positive_full_rows'], {'unavailable': 1})
        self.assertEqual(value['diagnostics']['fixture_original'], {'mismatch': 1})

    def test_missing_reference_is_an_evaluation_error(self):
        (self.gold / 'exec_result/local001.csv').unlink()
        self.assertEqual(Evaluator(self.root).evaluate('local001', 'SELECT 1')['status'], 'evaluation_error')
        self.assertEqual(Evaluator(self.root).evaluate('../local001', 'SELECT 1')['status'], 'evaluation_error')

    def test_read_only_errors_timeout_and_row_limit(self):
        evaluator = Evaluator(self.root)
        for sql in ['DELETE FROM items', 'DROP TABLE items', "ATTACH ':memory:' AS other",
                    "SELECT load_extension('bad')", 'SELECT * FROM missing', 'SELECT 1; SELECT 2']:
            self.assertEqual(evaluator.evaluate('local001', sql)['status'], 'execution_error', sql)
        with sqlite3.connect(self.db) as conn:
            self.assertEqual(conn.execute('SELECT COUNT(*) FROM items').fetchone()[0], 3)
        recursive = ('WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM n) '
                     'SELECT SUM(x) FROM n')
        self.assertEqual(Evaluator(self.root, timeout_seconds=0.001).evaluate(
            'local001', recursive)['status'], 'execution_error')
        self.assertEqual(Evaluator(self.root, max_rows=2).evaluate(
            'local001', 'SELECT id FROM items')['status'], 'evaluation_error')

    def test_empty_tables_and_null_zero_compatibility(self):
        self.configure('answer\n')
        self.assertEqual(Evaluator(self.root).evaluate('local001', 'SELECT id FROM items WHERE 0')['score'], 1)
        self.configure('answer\n0\n')
        self.assertEqual(Evaluator(self.root).evaluate('local001', 'SELECT NULL')['score'], 1)

    def test_oversized_answer_known_to_exceed_all_references_is_incorrect(self):
        self.configure('answer\n1\n2\n')
        result = Evaluator(self.root, max_rows=2).evaluate('local001', 'SELECT id FROM items')
        self.assertEqual((result['status'], result['score']), ('incorrect', 0))

    def test_synthetic_numeric_equality_preserves_sqlite_storage_classes(self):
        service = Evaluator(self.root).service
        def query(sql):
            return service.query('demo', sql)
        self.assertTrue(compare_rows(query('SELECT SUM(id), 0 FROM items'),
                                     query('SELECT TOTAL(id), -0.0 FROM items')))
        self.assertFalse(compare_rows(query("SELECT '5'"), query('SELECT 5')))
        self.assertFalse(compare_rows(query('SELECT 9007199254740993'), query('SELECT 9007199254740992.0')))
        self.assertTrue(compare_rows(query("SELECT X'41'"), query("SELECT X'41'")))
        self.assertFalse(compare_rows(query("SELECT X'41'"), query("SELECT 'A'")))

    def test_full_result_beyond_http_preview_limit(self):
        with sqlite3.connect(self.db) as conn:
            conn.executemany('INSERT INTO items(id) VALUES (?)', [(i,) for i in range(3, 1200)])
        self.configure('answer\n1\n2\n2\n' + ''.join(f'{i}\n' for i in range(3, 1200)))
        result = Evaluator(self.root).evaluate('local001', 'SELECT id FROM items')
        self.assertEqual(result['score'], 1)
        self.assertEqual(result['row_count'], 1200)

    def test_saved_run_counts_missing_and_preserves_agent_artifacts(self):
        run = self.root / 'run'
        (run / 'submissions').mkdir(parents=True)
        (run / 'tasks.json').write_text(json.dumps(self.tasks))
        (run / 'summary.json').write_text('original')
        summary = evaluate_run(run, data_dir=self.root)
        self.assertEqual(summary['accuracy'], 0)
        self.assertEqual(summary['statuses'], {'missing_submission': 1})
        self.assertEqual((run / 'summary.json').read_text(), 'original')
        (run / 'submissions/local001.sql').write_text('SELECT id FROM items')
        self.assertEqual(evaluate_run(run, data_dir=self.root)['accuracy'], 1)
        records = (run / 'evaluation.jsonl').read_text().splitlines()
        self.assertEqual(len(records), 1)


if __name__ == '__main__':
    unittest.main()
