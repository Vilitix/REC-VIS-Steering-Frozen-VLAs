"""Offline regression tests for the long Vertex batch."""
import csv
import json
import math
import unittest
from contextlib import nullcontext, redirect_stdout
from io import BytesIO, StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from types import SimpleNamespace
from unittest.mock import Mock, patch

from rec_vis_steering_frozen_vlas.harness_vla import vertex100 as batch
from rec_vis_steering_frozen_vlas.harness_vla.retry_report import received_retries


def result(attempt, episode, valid=True, success=False):
    suite, task, seed = episode
    planner = attempt / "planner"
    planner.mkdir(parents=True)
    data = dict(task=dict(suite=suite, task=task, seed=seed), valid=valid,
                environment_success=success, termination_reason="tool_limit", elapsed_s=1.)
    batch.atomic_json(planner / "result.json", data)


class VertexBatchTest(unittest.TestCase):
    def test_exclude_retries_after_planner_exit(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "planner").mkdir()
            transcript = root / "planner/transcript_test.json"
            usage = [dict(retry=i, tool_called=i > 0, usage=dict(prompt_tokens=n, completion_tokens=5))
                     for i, n in [(0, 10), (1, 15), (0, 30), (0, 60), (1, 70)]]
            (root / "usage.jsonl").write_text("\n".join(map(json.dumps, usage)))
            stats = dict(usage_observed=True, total_input_tokens=45, total_output_tokens=10)
            transcript.write_text(json.dumps(dict(stats=stats)))
            self.assertEqual(received_retries(root),
                             dict(received_retries=1, recovered_turns=1, undelivered_retries=1))
            stats["total_output_tokens"] = 11
            transcript.write_text(json.dumps(dict(stats=stats)))
            self.assertIsNone(received_retries(root))

    def test_adapter_retries_and_counts_only_scored_attempts(self):
        episode = batch.PLAN[0]
        request = json.dumps(dict(input=[], tools=[dict(type="function", name="release")])).encode()

        def response(tool):
            message = dict(content="Releasing.")
            if tool:
                message["tool_calls"] = [dict(id="call", function=dict(name="release", arguments="{}"))]
            reply = dict(choices=[dict(message=message, finish_reason="tool_calls" if tool else "stop")],
                         usage=dict(prompt_tokens=100, completion_tokens=20, total_tokens=120))
            return Mock(status_code=200, json=lambda: reply)

        with (TemporaryDirectory() as tmp, redirect_stdout(StringIO()),
              patch.object(batch.vertex.httpx, "post") as post):
            root = Path(tmp)
            parent = root / "attempts" / batch.episode_name(episode)
            handler = batch.Handler.__new__(batch.Handler)
            handler.server = SimpleNamespace(key="test", offline=False, reminders=True, require_tools=False,
                token=lambda: "offline", model=batch.MODEL, reasoning_effort="xhigh",
                spent=0, stop_at=math.inf, lock=Lock())
            handler.path = "/v1/responses"
            handler.headers = {"Content-Length": str(len(request)), "Authorization": "Bearer test"}
            handler.send_response = handler.send_header = handler.end_headers = Mock()
            for attempt, replies in [("a", [False, True]), ("b", [True]), ("b", [False, False, True]),
                                     ("b", [False] * 4)]:
                folder = parent / attempt
                folder.mkdir(parents=True, exist_ok=True)
                handler.server.folder = folder
                handler.rfile, handler.wfile = BytesIO(request), BytesIO()
                post.reset_mock()
                post.side_effect = [response(flag) for flag in replies]
                handler.do_POST()
                self.assertEqual(post.call_count, len(replies))
                if len(replies) > 1:
                    self.assertEqual(post.call_args.kwargs["json"]["messages"][-1]["content"],
                                     batch.vertex.REMINDER)
                self.assertEqual(b'"function_call"' in handler.wfile.getvalue(), replies[-1])
            result(folder, episode)
            batch.scan(root, save=True, plan=[episode])
            self.assertEqual(json.loads((root / "retry_summary.json").read_text()),
                             dict(episodes=1, episodes_with_retries=1, retries=5, retried_turns=2,
                                  recovered_turns=1, exhausted_turns=1, all_attempt_retries=6))
            self.assertEqual(len((folder / "reminders.jsonl").read_text().splitlines()), 5)
            self.assertEqual(batch.usage(folder)["calls"], 8)

    def test_schedule_matches_harness_object100(self):
        expected = [(suite, task, seed) for seed in range(10)
                    for suite in ("libero_object_task", "libero_object_swap")
                    for task in range(5)]
        self.assertEqual(batch.PLAN, expected)
        with patch.multiple(batch.run, schedule=batch.run.schedule, **batch.vertex.BATCH):
            batch.vertex.configure_batch()
            self.assertEqual(batch.PLAN, batch.run.schedule())

    def test_report50_launch_and_resume(self):
        expected = [(suite, task, seed) for seed in range(1, 6)
                    for suite in ("libero_object_task", "libero_object_swap")
                    for task in range(5)]
        calls = []

        def execute(root, attempt, url, episode, *args):
            calls.append(episode)
            result(attempt, episode)

        with (TemporaryDirectory() as tmp, redirect_stdout(StringIO()),
              patch.object(batch.run, "WORK", Path(tmp)),
              patch("sys.argv", ["vertex100", "--report50"]), patch.object(batch.signal, "signal"),
              patch.object(batch, "execute", execute), patch.object(batch.vertex, "credentials"),
              patch.object(batch.run, "simulator_service", return_value=nullcontext((Mock(), "local")))):
            batch.main()
            batch.main()
            self.assertEqual(calls, expected)
            root = Path(tmp) / "batches" / "vertex50-toolcall" / "guided" / batch.run.RUN_TAG
            config = json.loads((root / "config.json").read_text())
            self.assertEqual(config["episodes"], list(map(list, expected)))
            self.assertEqual(config["reasoning_effort"], "xhigh")
            calls.clear()
            with patch("sys.argv", ["vertex100", "--report50", "--medium"]):
                batch.main()
                batch.main()
            self.assertEqual(calls, expected)
            medium = Path(tmp) / "batches" / "vertex50-toolcall-medium" / "guided" / batch.run.RUN_TAG
            self.assertEqual(json.loads((medium / "config.json").read_text()),
                             dict(config, reasoning_effort="medium"))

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
