from pathlib import Path
import unittest

from sql_evolution.experiment import configuration

ROOT = Path(__file__).resolve().parent.parent


class CiConfigTests(unittest.TestCase):
    def test_ci_experiment_config_is_valid(self):
        cfg_path = ROOT / "configs" / "ci-experiment.toml"
        self.assertTrue(cfg_path.is_file(), f"Missing {cfg_path}")
        cfg = configuration(cfg_path)
        self.assertEqual(cfg["arms"], ["gepa", "gepa_dynamic"])
        self.assertEqual(cfg["failure_policy"], "continue")

    def test_ci_workflow_targets_qfex_vps_with_safe_sync_and_langfuse(self):
        wf_path = ROOT / ".github" / "workflows" / "ci-cd.yml"
        self.assertTrue(wf_path.is_file(), f"Missing {wf_path}")
        wf = wf_path.read_text()
        self.assertIn("qfex-vps", wf)
        self.assertIn("cancel-in-progress: false", wf)
        self.assertIn("--langfuse", wf)
        self.assertIn("--s3-sync", wf)
        self.assertIn("configs/ci-experiment.toml", wf)
        self.assertIn("--exclude=.env", wf)
        self.assertIn("--exclude=data/", wf)
        self.assertIn("--exclude=runs/", wf)
        self.assertNotIn("pull_request", wf)
