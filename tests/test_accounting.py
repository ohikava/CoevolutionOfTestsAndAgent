import unittest

from sql_evolution.accounting import retry_costs, totals
from sql_evolution.reporting import _checkpoint_elapsed


class AccountingTests(unittest.TestCase):
    def test_elapsed_time_handles_parallel_executions_and_idle_gaps(self):
        records = [
            {'started_at': 110, 'duration_seconds': 5},
            {'started_at': 100, 'duration_seconds': 8},
            {'started_at': 100, 'duration_seconds': 8},
        ]
        cost = totals(records)
        self.assertEqual(cost['elapsed_seconds'], 15)
        self.assertEqual(cost['worker_seconds'], 21)
        self.assertEqual(cost['wall_seconds'], 21)
        self.assertEqual(totals([])['elapsed_seconds'], 0)
        self.assertIsNone(totals([*records, {'duration_seconds': 3}])['elapsed_seconds'])
        self.assertIsNone(totals([*records, {'started_at': 120}])['elapsed_seconds'])

    def test_legacy_checkpoint_needs_complete_ledger_to_recover_elapsed_time(self):
        records = [{'started_at': 11, 'duration_seconds': 3}, {'started_at': 10, 'duration_seconds': 2}]
        self.assertEqual(_checkpoint_elapsed({'executions': 2}, iter(records)), 4)
        self.assertIsNone(_checkpoint_elapsed({'executions': 3}, iter(records)))
        self.assertIsNone(_checkpoint_elapsed({'elapsed_seconds': None}, iter(records)))

    def test_retry_cost_counts_overlaps_once_and_recovers_legacy_stage_attempts(self):
        def record(phase, price, *, path='', attempt=1, **metadata):
            return dict(phase=phase, attempt=attempt, artifact_path=path, cost_usd=price, **metadata)

        records = [
            record('semantic_validation', 1, path='candidate/solve-0/attempt-0001'),
            record('semantic_validation', 2, path='candidate/solve-1/attempt-0001'),
            record('semantic_validation', 3, review_attempt=2, attempt=2),
            record('semantic_validation', None, path='reviewer-abcd-1/attempt-0001', known_cost_usd=4),
            record('generation', 5, path='generation-1/attempt-0001'),
            record('generation', 6, generation_attempt=2),
            record('generation', 7, generation_attempt=1),
            record('generation_repair', 8, repair_attempt=1),
            record('generation_repair', 9, repair_attempt=1, attempt=2),
            record('generation_repair', 10, repair_attempt=2),
        ]
        result = retry_costs(records)
        overall = result['retry_cost']
        self.assertEqual(overall['executions'], 6)
        self.assertIsNone(overall['cost_usd'])
        self.assertEqual(overall['known_cost_usd'], 29)
        self.assertEqual(overall['unknown_executions'], 1)
        groups = result['retry_cost_by_kind']
        self.assertEqual({kind: group['executions'] for kind, group in groups.items()}, {
            'execution_retry': 2, 'review_retry': 2, 'generation_retry': 2,
        })
        self.assertEqual(sum(group['known_cost_usd'] for group in groups.values()), overall['known_cost_usd'])
        self.assertEqual(result['generation_repair_cost']['known_cost_usd'], 27)
