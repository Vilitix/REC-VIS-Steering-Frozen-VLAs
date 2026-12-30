"""Matched 50-episode Harness + VLS experiment with explicit tool calls.

Run via vertex_tools.sh. Only the new planner subprocess changes RPent's
tool registry. The original evaluation and its checkpoints are independent.
"""
import argparse
import fcntl
import json
import math
import os
import signal
import sys
from typing import Annotated, Literal

from pydantic import Field
from rpent.tools import tool

from rec_vis_steering_frozen_vlas.harness_vla import vertex100 as batch
from rec_vis_steering_frozen_vlas.harness_vla.retry_report import report

MODULE = "rec_vis_steering_frozen_vlas.harness_vla.vertex_tools"
COHORT = "vertex50-required"
PLAN = [ep for ep in batch.PLAN if 1 <= ep[2] <= 5]
RULE = """Every response must include a tool call. If you describe a next action,
call its tool in the same response. If uncertain, inspect the latest observation.
When the episode is over, call finish once with the observed outcome.
Use back_project_pixel for one pixel and back_project_region for a window,
including when a memory file refers to the old back_project tool."""

Camera = Literal["agentview", "wrist"]
Resolution = Literal["high", "low"]
Pixel = Annotated[int, Field(ge=0, le=1023, strict=True)]
Window = Annotated[list[Annotated[int, Field(ge=0, le=1024, strict=True)]],
                   Field(min_length=2, max_length=2)]


def projection_tools(original):
    """Keep the original RPent conversion and state binding under two typed interfaces."""
    @tool(readonly=True, exclude=("state",), json_schema_extra={"additionalProperties": False})
    def back_project_pixel(row: Pixel, col: Pixel, *, state, camera: Camera = "agentview",
                           step: int = -1, resolution: Resolution = "high"):
        """Get world XYZ in meters at one pixel. Row increases down, col increases right.
        Match the observed image (high 1024, low 256). Step -1 uses the latest image.
        Example call {"row":470,"col":790,"camera":"agentview","step":0}
        """
        return original(row=row, col=col, camera=camera, step=step, resolution=resolution, state=state)

    @tool(readonly=True, exclude=("state",), json_schema_extra={"additionalProperties": False})
    def back_project_region(row_range: Window, col_range: Window, *, state, camera: Camera = "agentview",
                            step: int = -1, resolution: Resolution = "high",
                            z_min: float | None = None, z_max: float | None = None):
        """Estimate world center of a region from two [start, end) pixel ranges.
        Use for a cavity or flat area. Optional z bounds are in world meters.
        Match the image (high 1024, low 256). Step -1 uses the latest image.
        Example call {"row_range":[460,490],"col_range":[770,810],"camera":"agentview"}
        """
        return original(row_range=row_range, col_range=col_range, camera=camera, step=step,
                        resolution=resolution, z_min=z_min, z_max=z_max, state=state)

    return back_project_pixel, back_project_region


def configure_planner():
    """Called once in each disposable planner process, before RPent builds its toolkit."""
    from robots.libero import tools
    from robots.libero.prompts import evaluate

    tools.back_project_pixel, tools.back_project_region = projection_tools(tools.back_project)
    # Keep direct Python callers working while hiding the combined tool from iter_tools.
    tools.back_project = tools.back_project.handler
    evaluate.STANDARD_TOOLS = evaluate.STANDARD_TOOLS.replace("back_project(", "back_project_pixel(")
    evaluate.ROLE += "\n" + RULE
    batch.subtask_vls.INSTRUCTIONS = batch.subtask_vls.INSTRUCTIONS.replace(
        "and back_project", "and either back_project_pixel or back_project_region")


EXAMPLES = {
    "segment": {"camera": "agentview", "point": [470, 790]},
    "move_to": {"xyz": [0.1, 0.2, 0.16], "gripper": 1, "step_clip": 0.015},
    "pi0_pick": {"prompt": "pick up the can", "max_chunks": 12, "reward_spec": [
        {"metric": "xy", "target": [0.1, 0.2, 0.04]},
        {"metric": "xyz", "target": [0.1, 0.2, 0.04]},
        {"metric": "lift", "target": [0.1, 0.2, 0.16]}]},
    "pi0_doubled": {"prompt": "press the button", "reward_spec": [
        {"metric": "xyz", "target": [0.1, 0.2, 0.04]}]},
}


class RequiredHandler(batch.Handler):
    def ask(self, payload, retry=0):
        # The adapter flattens Codex namespaces. Keep the actual names and
        # schemas intact when enriching descriptions, including on reminders.
        if payload.get("tools"):
            tools = []
            for item in payload["tools"]:
                fn = item["function"]
                example = EXAMPLES.get(fn["name"].rsplit("__", 1)[-1])
                if example:
                    description = (fn.get("description", "") +
                                   "\nExample only. Use this scene's observations for coordinates. " +
                                   json.dumps(example, separators=(",", ":")))
                    item = dict(item, function=dict(fn, description=description))
                tools.append(item)
            payload = dict(payload, tools=tools, tool_choice="required")
        return super().ask(payload, retry)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "status", "pause", "stop"), default="run", nargs="?")
    parser.add_argument("--medium", action="store_true", help="Request medium reasoning in a separate batch")
    parser.add_argument("--max-usd", type=float, default=math.inf, help="Estimated cumulative spend limit")
    args = parser.parse_args()
    if not args.max_usd > 0:
        parser.error("--max-usd must be positive")
    effort = "medium" if args.medium else batch.REASONING_EFFORT
    cohort = COHORT + ("-medium" if args.medium else "")
    root = batch.run.WORK / "batches" / cohort / "guided" / batch.run.RUN_TAG
    print(f"{root} | {batch.MODEL} | reasoning={effort} | tool_choice=required | {len(PLAN)} episodes", flush=True)
    if args.action == "status":
        completed, _ = batch.scan(root, plan=PLAN)
        print("Codex transcript check", json.dumps(report(completed)))
        if batch.paused(root):
            print("Stop requested." if (root / "STOP").exists() else "Pause requested.")
        return
    root.mkdir(exist_ok=True, parents=True)
    if args.action in ("pause", "stop"):
        (root / args.action.upper()).touch()
        print("Pause after this episode." if args.action == "pause" else "Stop the current attempt.")
        return
    with (root / "batch.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("This batch is already running.")
        interface = dict(tool_choice="required", rule=RULE, examples=EXAMPLES,
                         projection_tools=["back_project_pixel", "back_project_region"])
        path = root / "interface.json"
        if path.exists() and json.loads(path.read_text()) != interface:
            raise SystemExit(f"Tool settings changed since {path}. Refusing to combine runs.")
        batch.atomic_json(path, interface)
        for flag in ("PAUSE", "STOP"):
            (root / flag).unlink(missing_ok=True)
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, lambda *_: (root / "STOP").touch())
        # Only this supervisor launches the experimental planner and adapter.
        batch.MODULE = MODULE
        batch.Handler = RequiredHandler
        batch.batch(root, False, args.max_usd, plan=PLAN, effort=effort)


if __name__ == "__main__":
    if sys.argv[1:2] == ["_planner"]:
        configure_planner()
        sys.exit(batch.planner(*sys.argv[2:]))
    sys.exit(main())
