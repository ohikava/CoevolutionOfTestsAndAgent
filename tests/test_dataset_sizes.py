import argparse
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from sql_evolution.datasets import make_gepa_split, make_split, read, save
from sql_evolution.experiment import (
    DEFAULTS, GEPA_ARMS, experiment_splits, run_sizes, size_directory,
)


class DatasetSizeTests(unittest.IsolatedAsyncioTestCase):
    def test_samples_are_nested_reproducible_and_share_evaluation(self):
        tasks = [dict(instance_id=f'local{i:03}', db='demo', question=str(i)) for i in range(135)]
        for arms in (DEFAULTS['arms'], GEPA_ARMS):
            cfg = {**DEFAULTS, 'arms': arms, 'validation_fraction': .2}
            gepa = arms == GEPA_ARMS
            full = make_gepa_split(tasks, 42, .8, .2) if gepa else make_split(tasks)
            key = 'train_initial' if gepa else 'train'
            previous = set()
            for percent in (5, 25, 50, 75, 100):
                cfg['dataset_percent'] = percent
                split, = experiment_splits(tasks, cfg)
                self.assertEqual([split], experiment_splits(tasks[::-1], cfg))
                ids = {t['instance_id'] for t in split[key]}
                self.assertEqual(len(ids), (len(full[key]) * percent + 99) // 100)
                self.assertLess(previous, ids)
                self.assertEqual(split['holdout'], full['holdout'])
                if gepa:
                    self.assertEqual(split['valset'], full['valset'])
                    self.assertEqual(set(split['ids'][key]), ids)
                previous = ids
            self.assertEqual(split, full)

    async def test_resume_collects_results_without_repeating_finished_sizes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sizes = [5, 25, 50, 75, 100]
            cfg = {**DEFAULTS, 'dataset_percentages': sizes}
            for percent in sizes:
                child = size_directory(root, percent)
                save(child/'config.json', {**DEFAULTS, 'dataset_percent': percent})
                save(child/'split.json', [dict(seed=42, train=list(range(percent)))])
                save(child/'state.json', {'status': 'prepared'})
            started = []
            interrupted = False

            async def simulate(child, args):
                nonlocal interrupted
                percent = read(child/'config.json')['dataset_percent']
                started.append(percent)
                if percent == 50 and not interrupted:
                    interrupted = True
                    raise RuntimeError('interrupted')
                save(child/'comparison.json', dict(finals=[{'final_holdout_accuracy': .75}], aggregate={}))
                save(child/'state.json', {'status': 'complete'})

            args = argparse.Namespace(dry_run=False)
            with patch('sql_evolution.experiment.run_prepared', simulate):
                with self.assertRaisesRegex(RuntimeError, 'interrupted'):
                    await run_sizes(root, cfg, args)
                self.assertEqual([r['dataset_percent'] for r in read(root/'size-comparison.json')], [5, 25])
                await run_sizes(root, cfg, args)
            self.assertEqual(started, [5, 25, 50, 50, 75, 100])
            rows = read(root/'size-comparison.json')
            self.assertEqual([r['initial_train_sizes']['42'] for r in rows], sizes)
            self.assertTrue(all((root/r['report']).is_file() for r in rows))
