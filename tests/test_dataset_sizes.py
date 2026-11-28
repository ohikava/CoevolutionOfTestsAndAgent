import argparse
import asyncio
import fcntl
import os
import sys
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

            args = argparse.Namespace(dry_run=False, langfuse=False)
            with patch('sql_evolution.experiment.run_prepared', simulate):
                with self.assertRaisesRegex(RuntimeError, 'interrupted'):
                    await run_sizes(root, cfg, args)
                self.assertEqual([r['dataset_percent'] for r in read(root/'size-comparison.json')], [5, 25])
                await run_sizes(root, cfg, args)
            self.assertEqual(started, [5, 25, 50, 50, 75, 100])
            rows = read(root/'size-comparison.json')
            self.assertEqual([r['initial_train_sizes']['42'] for r in rows], sizes)
            self.assertTrue(all((root/r['report']).is_file() for r in rows))

    async def test_resume_updates_manual_decisions_in_completed_size_report(self):
        for arms in (DEFAULTS['arms'], GEPA_ARMS):
            with self.subTest(arms=arms), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                cfg = {**DEFAULTS, 'arms': arms, 'dataset_percentages': [100]}
                child = size_directory(root, 100)
                save(child/'config.json', {**DEFAULTS, 'arms': arms, 'dataset_percent': 100})
                save(child/'split.json', [dict(seed=42, train=[1], train_initial=[1])])
                save(child/'state.json', {'status': 'complete'})
                save(child/'manifest.json', {'planned_runs': []})
                old = {'sample_size': 2, 'reviewed': 0, 'disagreements': 0}
                name = 'summary.json' if arms == GEPA_ARMS else 'comparison.json'
                save(child/name, {'finals': [], 'aggregate': {}, 'arms': [], 'manual_semantic_audit': old})
                (child/'semantic-audit.csv').write_text('manual_decision,notes\napprove,x\nreject,y\n')
                with patch('sql_evolution.experiment.run_prepared', side_effect=AssertionError('training replayed')):
                    with (child/'runner.lock').open('a') as active_trainer:
                        fcntl.flock(active_trainer, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        with self.assertRaisesRegex(RuntimeError, 'Another runner'):
                            await run_sizes(root, cfg, argparse.Namespace(dry_run=False, langfuse=False))
                        self.assertEqual(read(child/name)['manual_semantic_audit'], old)
                    await run_sizes(root, cfg, argparse.Namespace(dry_run=False, langfuse=False))
                self.assertEqual(read(child/name)['manual_semantic_audit'],
                                 {'sample_size': 2, 'reviewed': 2, 'disagreements': 1})
                self.assertEqual(read(root/'size-comparison.json')[0]['manual_semantic_audit']['disagreements'], 1)

    async def test_langfuse_sizes_deliver_spans_to_their_own_run(self):
        # Exercise the installed SDK in each trainer, replacing its paid work with one span.
        from sql_evolution.tracing import tracing_client
        from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = {**DEFAULTS, 'dataset_percentages': [5, 100]}
            children = [size_directory(root, percent) for percent in (5, 100)]
            for percent, child in zip((5, 100), children):
                save(child/'config.json', {**DEFAULTS, 'dataset_percent': percent})
                save(child/'state.json', {'status': 'prepared'})
                save(child/'split.json', [dict(seed=42, train=['example'])])
                save(child/'comparison.json', {'finals': [], 'aggregate': {}})
            probe = (
                'import sys\nfrom pathlib import Path\nfrom sql_evolution.tracing import tracing_client\n'
                'child = Path(sys.argv[1])\n'
                'with tracing_client(spool_dir=child/"span-outbox") as client:\n'
                '    with client.start_as_current_observation(name=child.name): pass\n'
            )
            async def inline(child, args):
                with tracing_client(spool_dir=child/'span-outbox') as client:
                    with client.start_as_current_observation(name=child.name):
                        pass

            spawn = asyncio.create_subprocess_exec
            async def probe_in_child(*cmd):
                child = cmd[cmd.index('--resume') + 1]
                return await spawn(sys.executable, '-c', probe, child)

            args = argparse.Namespace(langfuse=True, dry_run=False, upgrade_runner=False,
                                      static_workers=None, dynamic_workers=None, service_url=None)
            with patch.dict(os.environ, {'LANGFUSE_PUBLIC_KEY': 'pk-grid-spool-test',
                    'LANGFUSE_SECRET_KEY': 'sk-test', 'LANGFUSE_BASE_URL': 'http://127.0.0.1:1'}), \
                 patch('sql_evolution.experiment.run_prepared', side_effect=inline), \
                 patch('asyncio.create_subprocess_exec', side_effect=probe_in_child):
                await run_sizes(root, cfg, args)
            for child in children:
                spans = []
                for f in (child/'span-outbox').glob('*.pb'):
                    batch = ExportTraceServiceRequest.FromString(f.read_bytes())
                    spans.extend(span.name for resource in batch.resource_spans
                                 for scope in resource.scope_spans for span in scope.spans)
                self.assertEqual(spans, [child.name])
