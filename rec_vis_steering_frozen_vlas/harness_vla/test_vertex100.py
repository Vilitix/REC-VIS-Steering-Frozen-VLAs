"""Offline regression tests for the long Vertex batch."""
import csv
import json
import math
import unittest
from collections import Counter
from contextlib import nullcontext, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from rec_vis_steering_frozen_vlas.harness_vla import vertex100 as batch


def result(attempt, episode, valid=True, success=False):
    suite, task, seed = episode
    planner = attempt / "planner"
    planner.mkdir(parents=True)
    data = dict(task=dict(suite=suite, task=task, seed=seed), valid=valid,
                environment_success=success, termination_reason="tool_limit", elapsed_s=1.)
    batch.atomic_json(planner / "result.json", data)


class VertexBatchTest(unittest.TestCase):
    def test_schedule(self):
        self.assertEqual(len(set(batch.PLAN)), 100)
        self.assertEqual(Counter(s for s, _, _ in batch.PLAN), {
            f"libero_{base}_{kind}": 25 for base in ("object", "goal") for kind in ("task", "swap")})
        self.assertEqual(len(set((s, t) for s, t, _ in batch.PLAN)), 40)
        self.assertEqual({(s.rsplit("_", 1)[0], t, i) for s, t, i in batch.PLAN if s.endswith("task")},
                         {(s.rsplit("_", 1)[0], t, i) for s, t, i in batch.PLAN if s.endswith("swap")})

    def test_pause_resume_and_retry(self):
        calls = []
        episodes = batch.PLAN[:3]

        def execute(root, attempt, url, episode, *args):
            calls.append(episode)
            record = dict(seconds=1, usage=dict(prompt_tokens=1000, completion_tokens=100))
            with (attempt / "usage.jsonl").open("w") as stream:
                print(json.dumps(record), file=stream)
                if len(calls) == 2:
                    stream.write('{"usage":')
                    raise ConnectionError("connection lost after sleep")
            result(attempt, episode, valid=len(calls) != 3, success=len(calls) == 4)
            if len(calls) == 1:
                (root / "PAUSE").touch()

        with (TemporaryDirectory() as tmp, redirect_stdout(StringIO()),
              patch.object(batch, "PLAN", episodes), patch.object(batch, "execute", execute),
              patch.object(batch.vertex, "credentials", return_value=lambda: "offline") as credentials,
              patch.object(batch.run, "simulator_service", return_value=nullcontext((Mock(), "local"))),
              patch.object(batch.time, "sleep")):
            root = Path(tmp)
            batch.batch(root, False, math.inf)
            self.assertEqual(calls, episodes[:1])
            (root / "PAUSE").unlink()
            batch.batch(root, False, math.inf)
            self.assertEqual(calls, [episodes[0], episodes[1], episodes[1], episodes[1], episodes[2]])
            self.assertEqual(credentials.call_count, 4)
            (root / "episodes.csv").write_text("interrupted summary")
            batch.batch(root, False, math.inf)
            self.assertEqual(credentials.call_count, 4)
            with (root / "episodes.csv").open() as f:
                self.assertEqual([r["success"] for r in csv.DictReader(f)], ["0", "1", "0"])
            self.assertAlmostEqual(batch.scan(root)[1], 5 * .00042)
            with self.assertRaisesRegex(SystemExit, "Settings mismatch"):
                batch.batch(root, True, math.inf)

    def test_crash_after_result_before_summary(self):
        episode = batch.PLAN[0]
        with (TemporaryDirectory() as tmp, redirect_stdout(StringIO()),
              patch.object(batch, "PLAN", [episode]), patch.object(batch.vertex, "credentials") as adc):
            root = Path(tmp)
            batch.manifest(root, False)
            attempts = root / "attempts" / batch.episode_name(episode)
            broken = attempts / "a" / "planner"
            broken.mkdir(parents=True)
            (broken / "result.json").write_text('{"valid":')
            self.assertFalse(batch.scan(root)[0])
            result(attempts / "b", episode, success=True)
            batch.batch(root, False, math.inf)
            adc.assert_not_called()
            self.assertTrue(batch.scan(root)[0][episode]["success"])

    def test_stop_does_not_count_partial_episode(self):
        def stop(root, *args):
            (root / "STOP").touch()
        with (TemporaryDirectory() as tmp, redirect_stdout(StringIO()),
              patch.object(batch, "execute", stop), patch.object(batch.vertex, "credentials"),
              patch.object(batch.run, "simulator_service", return_value=nullcontext((Mock(), "local")))):
            root = Path(tmp)
            batch.batch(root, False, math.inf)
            self.assertEqual(batch.scan(root)[0], {})
            self.assertEqual(len(list(root.glob("attempts/*/*"))), 1)
