"""Offline batch tests. No models, planner or credentials required."""
import csv
import json
import unittest
from contextlib import nullcontext, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from rec_vis_steering_frozen_vlas.harness_vla import run_rpent as runner


class BatchTest(unittest.TestCase):
    def test_resume(self):
        calls = []

        def fake_plan(url, episode, output):
            calls.append(episode)
            suite, task, seed = episode
            result = dict(task=dict(suite=suite, task=task, seed=seed),
                          valid=len(calls) != 2, environment_success=seed == 1,
                          termination_reason="budget", elapsed_s=1)
            (output / "planner").mkdir()
            (output / "planner/result.json").write_text(json.dumps(result))
            return 0

        rpc = Mock()
        with (TemporaryDirectory() as tmp, redirect_stdout(StringIO()) as stdout,
              patch.multiple(runner, WORK=Path(tmp), EPISODES_PER_TASK=2,
                             BASE_SUITES=("object",), TASKS=(0,), PERTURBATIONS=("task", "swap")),
              patch.object(runner, "simulator_service", return_value=nullcontext((rpc, "local"))) as service,
              patch.object(runner, "plan", fake_plan)):
            self.assertEqual(runner.batch("mujoco", dry_run=True), 0)
            service.assert_not_called()
            with self.assertRaisesRegex(SystemExit, "No valid result"):
                runner.batch("mujoco")
            runner.batch("mujoco")
            runner.batch("mujoco")
            self.assertEqual(service.call_count, 2)
            self.assertEqual(rpc.call.call_count, 5)
            self.assertEqual(calls, runner.schedule()[:2] + runner.schedule()[1:])
            folder = Path(tmp) / "batches" / runner.BATCH_NAME / "mujoco" / runner.RUN_TAG
            config = json.loads((folder / "config.json").read_text())
            self.assertEqual(config["replan_steps"], runner.SETTINGS["replan_steps"])
            self.assertEqual(config["num_inference_steps"], runner.SETTINGS["num_inference_steps"])
            with patch.object(runner, "RUN_TAG", "another-setting"):
                runner.batch("mujoco", dry_run=True)
                self.assertIn("4 pending", stdout.getvalue().split("episodes |")[-1])
            with (folder / "episodes.csv").open() as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 4)
            with (folder / "summary.csv").open() as stream:
                scores = list(csv.DictReader(stream))
            self.assertEqual(len(scores), 7)
            self.assertTrue(all(float(row["success_rate"]) == 0.5 for row in scores))
