"""Offline checks for the separate 50-episode interface experiment."""
import json
import unittest
from contextlib import redirect_stdout
from io import BytesIO, StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from pydantic import ValidationError
from robots.libero import tools
from robots.libero.prompts import evaluate
from robots.libero.toolkit import LiberoToolkit

from rec_vis_steering_frozen_vlas.harness_vla import vertex_tools as experiment

batch = experiment.batch


class InterfaceTest(unittest.TestCase):
    def test_registered_tools_validate_and_return_original_geometry(self):
        original = tools.back_project
        state = Mock()
        state.get.return_value = SimpleNamespace(step_idx=0, artifacts={"agentview_world_high.npz"})
        state.load.return_value = np.arange(300).reshape(10, 10, 3) * .001
        with (patch.dict(vars(tools)), patch.object(evaluate, "ROLE", evaluate.ROLE),
              patch.object(evaluate, "STANDARD_TOOLS", evaluate.STANDARD_TOOLS),
              patch.object(batch.subtask_vls, "INSTRUCTIONS", batch.subtask_vls.INSTRUCTIONS)):
            experiment.configure_planner()
            prompt = evaluate.system_prompt()
            self.assertIn(experiment.RULE, prompt["ROLE AND TASK"])
            self.assertIn("back_project_pixel(", str(prompt))
            registry = {}
            cls = batch.subtask_vls.primitives_for(Mock())
            kit = SimpleNamespace(_state=state, _policy_kind="vla", _mode="evaluation",
                                  _primitives=cls.__new__(cls), _execute_primitive=Mock(),
                                  add_tool=lambda t: registry.update({t.name: t}))
            LiberoToolkit._register_libero_tools(kit, generic_tools=False)
            self.assertNotIn("back_project", registry)
            pixel, region = registry["back_project_pixel"], registry["back_project_region"]
            for t, args in [(pixel, dict(row=4, col=7)),
                            (region, dict(row_range=[2, 6], col_range=[1, 7]))]:
                self.assertEqual(set(t.input_schema["required"]), set(args))
                self.assertTrue(t.readonly)
                self.assertIn("Example", t.description)
                self.assertEqual(t(**args).data, original(**args, state=state).data)
            for t, args in [(pixel, dict(row=500)), (pixel, dict(row=500, col=8, row_range=[1, 3])),
                            (region, dict(row_range=470, col_range=790)),
                            (region, dict(row_range=[1], col_range=[3, 5]))]:
                with self.assertRaises(ValidationError):
                    t.args_schema.model_validate(args)
            for name, args in experiment.EXAMPLES.items():
                registry[name].args_schema.model_validate(args)
        self.assertIs(tools.back_project, original)

    def test_required_on_first_call_and_reminder(self):
        body = json.dumps(dict(input=[], tools=[
            dict(type="namespace", name="robot", tools=[
                dict(type="function", name="move_to", description="Move", parameters={})])])).encode()
        with (TemporaryDirectory() as tmp, redirect_stdout(StringIO()),
              patch.object(batch.vertex.httpx, "post") as post):
            handler = experiment.RequiredHandler.__new__(experiment.RequiredHandler)
            handler.server = SimpleNamespace(key="test", offline=False, reminders=True, require_tools=False,
                token=lambda: "offline", model=batch.MODEL, reasoning_effort="xhigh", folder=Path(tmp),
                spent=0, stop_at=float("inf"), lock=Lock())
            handler.path = "/v1/responses"
            handler.headers = {"Content-Length": str(len(body)), "Authorization": "Bearer test"}
            handler.send_response = handler.send_header = handler.end_headers = Mock()
            handler.rfile, handler.wfile = BytesIO(body), BytesIO()
            messages = [dict(content="Moving."), dict(content=None, tool_calls=[
                dict(id="1", function=dict(name="robot__move_to", arguments='{"xyz":[0,0,0.2]}'))])]
            post.side_effect = [Mock(status_code=200, json=Mock(return_value=dict(
                choices=[dict(message=msg)], usage=dict(prompt_tokens=5, completion_tokens=1, total_tokens=6))))
                for msg in messages]
            handler.do_POST()
            self.assertEqual(post.call_count, 2)
            for request in post.call_args_list:
                payload = request.kwargs["json"]
                self.assertEqual(payload["tool_choice"], "required")
                self.assertEqual(payload["tools"][0]["function"]["description"].count("Example only"), 1)
            self.assertIn(b'"function_call"', handler.wfile.getvalue())
            self.assertEqual(batch.usage(Path(tmp))["retries"], 1)

    def test_separate_launch_and_matching_plan(self):
        expected = [(s, t, i) for i in range(1, 6)
                    for s in ("libero_object_task", "libero_object_swap") for t in range(5)]
        with (TemporaryDirectory() as tmp, redirect_stdout(StringIO()), patch("sys.argv", ["vertex_tools"]),
              patch.object(batch.run, "WORK", Path(tmp)), patch.object(batch, "batch") as run,
              patch.object(batch, "MODULE", batch.MODULE), patch.object(batch, "Handler", batch.Handler),
              patch.object(experiment.signal, "signal")):
            experiment.main()
            root = Path(tmp) / "batches" / "vertex50-required" / "guided" / batch.run.RUN_TAG
            self.assertEqual(json.loads((root / "interface.json").read_text())["tool_choice"], "required")
            run.assert_called_once_with(root, False, float("inf"), plan=expected, effort="xhigh")
            run.reset_mock()
            with patch("sys.argv", ["vertex_tools", "--medium"]):
                experiment.main()
            medium = Path(tmp) / "batches" / "vertex50-required-medium" / "guided" / batch.run.RUN_TAG
            run.assert_called_once_with(medium, False, float("inf"), plan=expected, effort="medium")
            self.assertEqual((root / "interface.json").read_bytes(), (medium / "interface.json").read_bytes())
            self.assertIs(batch.Handler, experiment.RequiredHandler)
            self.assertEqual(batch.MODULE, experiment.MODULE)
