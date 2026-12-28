"""One RPent episode with planner-specified, per-skill VLS rewards.

From the repository root, run
    .venv/bin/python -m rec_vis_steering_frozen_vlas.harness_vla.subtask_vls --local-check
Omit --local-check for Codex + OpenCode Go. Add --plain for the same tool
schemas and prompt with ordinary PI05. No changes to the stock RPent launcher.
"""
import argparse
import json
import math
import os
import sys
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from rec_vis_steering_frozen_vlas.harness_vla import run_rpent as run


class Stage(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    metric: Literal["xy", "xyz", "lift"]
    target: Annotated[list[float], Field(min_length=3, max_length=3)]
    tolerance: float = Field(default=0.025, gt=0, le=0.1)

    def reached(self, state):
        if self.metric == "lift":
            return state[2] >= self.target[2] - self.tolerance
        n = 2 if self.metric == "xy" else 3
        return math.dist(state[:n], self.target[:n]) <= self.tolerance

    def reward(self, points, trajectory):
        # Shared by gradient guidance (batched) and FKD (one particle at a time).
        end = trajectory[:, -1, :3]
        if self.metric == "lift":
            return -(points[0, 2] - end[:, 2]).relu().mean()
        n = 2 if self.metric == "xy" else 3
        return -(end[:, :n] - points[0, :n]).norm(dim=-1).mean()


RewardSpec = Annotated[list[Stage], Field(min_length=1, max_length=6)]
SPEC = TypeAdapter(RewardSpec)
INSTRUCTIONS = """
Each pi0_pick and pi0_doubled call must include reward_spec for ONLY that
sub-instruction. Supply 1-6 ordered stages. Each has metric, target (desired
gripper XYZ in world meters), and optional tolerance in meters (default 0.025).
Use current observations and back_project to estimate targets, including grasp
offsets. Never reuse coordinates from memory. xy aligns horizontally, xyz
approaches a 3D waypoint, lift raises to target Z after finger closure. PI05
controls the fingers and orientation. For a pick, align, descend, then lift.
Example shape only, replace coordinates with this scene's values:
[{"metric":"xy","target":[0.1,0.2,0.04]},
 {"metric":"xyz","target":[0.1,0.2,0.04]},
 {"metric":"lift","target":[0.1,0.2,0.16]}]
For contact use xyz waypoints at the contact and along the intended motion.
Do not include subsequent carry or placement goals in a grasp. Each skill
discards its reward on return. Only environment termination confirms success.
"""


def primitives_for(rpc, plain=False):
    from robots.libero.tools import LiberoPrimitives
    from rpent.tools import tool, ToolResult

    class SubtaskPrimitives(LiberoPrimitives):
        def _skill(self, handler, prompt, reward_spec, **kwargs):
            stages = SPEC.validate_python(reward_spec, strict=True)
            spec = [s.model_dump() for s in stages]
            print(f"{handler.name} {prompt!r} reward_spec={spec} plain={plain}", flush=True)
            if plain:
                return handler(prompt, **kwargs)
            try:
                rpc.call("vla.subtask", args=(spec,))
                return handler(prompt, **kwargs)
            finally:
                rpc.call("vla.subtask", args=(None,))

        @tool(requires_action_model=True)
        def pi0_pick(self, prompt: str, reward_spec: RewardSpec, *,
                     max_chunks: Annotated[int, Field(ge=1)] = 24, lift_thresh: float = 0.05,
                     gripper_closed_thresh: float = 0.06, gripper_open_thresh: float = 0.0,
                     descent_thresh: float = 0.1) -> ToolResult:
            """Grasp with PI05. Use move_to and release for subsequent placement.

            Args:
                prompt: Short grasp instruction.
                reward_spec: Ordered gripper goals for this grasp only, typically xy, xyz, lift.
                max_chunks: Prediction budget (default 24).
                lift_thresh: Required ascent in meters (default 0.05).
                gripper_closed_thresh: Upper separation for a grasp (default 0.06).
                gripper_open_thresh: Lower separation for a grasp (default 0).
                descent_thresh: Required descent in meters (default 0.1).
            """
            return self._skill(super().pi0_pick, prompt, reward_spec, max_chunks=max_chunks,
                               lift_thresh=lift_thresh, gripper_closed_thresh=gripper_closed_thresh,
                               gripper_open_thresh=gripper_open_thresh, descent_thresh=descent_thresh)

        @tool(requires_action_model=True)
        def pi0_doubled(self, prompt: str, reward_spec: RewardSpec, *,
                        max_chunks: Annotated[int, Field(ge=1)] = 20) -> ToolResult:
            """PI05 contact skill for knobs, doors, buttons or pushes. Success mirrors termination.

            Args:
                prompt: Short contact instruction.
                reward_spec: Ordered gripper goals for this contact only, typically xyz waypoints.
                max_chunks: Prediction budget (default 20).
            """
            return self._skill(super().pi0_doubled, prompt, reward_spec, max_chunks=max_chunks)

    return SubtaskPrimitives


def serve():
    import numpy as np
    import torch

    from rec_vis_steering_frozen_vlas.harness_vla.rpent_libero import LiberoService, main
    from rec_vis_steering_frozen_vlas.harness_vla.rpent_libero_vls import GUIDE, PARTICLES
    from rec_vis_steering_frozen_vlas.harness_vla.vls_steering import MiniAdapter, PI05PolicySteer

    class SubtaskService(LiberoService):
        policy_options = {"policy_class": PI05PolicySteer}

        def load_policy(self):
            super().load_policy()
            cfg = self.policy.config
            self.policy.post_init(adapter=MiniAdapter(self), postprocessor=self.post,
                                  sample_batch_size=PARTICLES, policy_config=dict(
                                      num_inference_steps=cfg.num_inference_steps,
                                      action_chunk_horizon=cfg.n_action_steps))
            self._rpc["vla.subtask"] = self.subtask
            self.subtask(None)

        def subtask(self, spec):
            self.policy.reset()
            self.stages = [] if spec is None else SPEC.validate_python(spec, strict=True)
            self.index = 0
            return len(self.stages)

        def reset(self):
            self.subtask(None)
            return super().reset()

        def configure(self, *args):
            if hasattr(self, "policy"):
                self.subtask(None)
            return super().configure(*args)

        @torch.no_grad()
        def predict(self, obs, options=None):
            state = obs["states"][0]
            while self.index < len(self.stages) and self.stages[self.index].reached(state):
                self.index += 1
                self.policy.reset_stage()
            if self.index == len(self.stages):
                return super().predict(obs, options)
            stage = self.stages[self.index]
            # Let PI05 close the fingers naturally before encouraging a lift.
            if stage.metric == "lift" and abs(state[6]) + abs(state[7]) >= 0.06:
                return super().predict(obs, options)

            copies = {k: np.repeat(obs[k], PARTICLES, axis=0)
                      for k in ("main_images", "wrist_images", "states")}
            copies["task_descriptions"] = list(obs["task_descriptions"]) * PARTICLES
            # At five denoising steps, check ESS at 2 and 4, then select at 5.
            guide = dict(GUIDE, fkd_config=dict(GUIDE["fkd_config"], resample_frequency=2))
            actions = self.policy.select_action(
                self.prepare(copies), generate_new_chunk=True, use_guidance=True,
                keypoints=[stage.target], guidance_fns=[stage.reward], **guide)
            if self.policy._stage_init_reward is None or not torch.isfinite(actions).all():
                raise RuntimeError("Missing VLS gradient or non-finite action")
            print(f"VLS stage {self.index + 1} {stage.metric} scale={self.policy.get_last_scale():.3f}",
                  flush=True)
            return actions[:1].float().cpu().numpy()

    main(SubtaskService)


def local_check(rpc, url, episode, primitives):
    from components.models.openpi.client import Pi05VLAClient
    from robots.libero.env_client import LiberoEnvClient

    suite, task, seed = episode
    env = LiberoEnvClient(rpc, expected_meta=dict(suite=suite, task=task, seed=seed,
                                                   max_episode_steps=run.MAX_STEPS))
    model = Pi05VLAClient(run.make_rpc_client(url), embodiment="libero")
    robot = primitives(env, model, None, lambda: None)
    robot.reset()
    for handler, offset in [(robot.pi0_pick, 0.12), (robot.pi0_doubled, -0.12)]:
        target = robot._last_obs_eef_pos.tolist()
        target[1] += offset
        params = handler.args_schema.model_validate(dict(
            prompt="move the gripper", max_chunks=2,
            reward_spec=[dict(metric="xy", target=target)]), strict=True)
        result = handler(**{k: getattr(params, k) for k in type(params).model_fields})
        print(handler.name, "chunks", result.data["chunks_used"], flush=True)
    print("Ordinary prediction after tools", model.predict(robot._last_obs).shape, flush=True)


def launch():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plain", action="store_true", help="Same planner inputs, steering disabled")
    parser.add_argument("--local-check", action="store_true", help="Exercise both skills without an LLM")
    parser.add_argument("--suite", default=run.SUITE)
    parser.add_argument("--task", type=int, default=run.TASK)
    parser.add_argument("--seed", type=int, default=run.SEED)
    parser.add_argument("--segmentation", choices=("mujoco", "sam3-int8"), default=run.SEGMENTATION)
    args = parser.parse_args()
    episode = (args.suite, args.task, args.seed)
    mode = "plain" if args.plain else "guided"
    output = run.WORK / "runs" / "subtask-vls" / mode / run.RUN_TAG / run.timestamp()
    with run.simulator_service(args.segmentation, episode, output, server="subtask_vls") as (rpc, url):
        (output / "subtask.json").write_text(json.dumps(vars(args), indent=2))
        primitives = primitives_for(rpc, args.plain)
        if args.local_check:
            return local_check(rpc, url, episode, primitives)

        from robots.libero import tools
        from robots.libero.prompts import evaluate
        from rpent.cli.main import main

        # RPent discovers primitives when building the toolkit in this process.
        # Only this dedicated command changes its factory and evaluation prompt.
        tools.LiberoPrimitives = primitives
        evaluate.ACTION += "\n" + INSTRUCTIONS
        os.environ.update(run.planner_env())
        os.chdir(run.WORK)
        sys.argv = [
            "rpent", "--robot", "libero", "--libero-type", "pro",
            "--suite", args.suite, "--task", str(args.task), "--seed", str(args.seed),
            "--env-endpoint", url, "--sam3-endpoint", url, "--am-endpoint", url,
            "--am-backend", "pi05", "--planner", "codex", "--model", run.MODEL,
            "--codex-sandbox", "read-only", "--memory-profile", "hf",
            "--memory-version", "GPT_5.5_xhigh", "--max-episode-steps", str(run.MAX_STEPS),
            "--max-turns", str(run.MAX_TURNS), "--planner-timeout-s", "5000",
            "--output-dir", str(output / "planner"),
        ]
        return main()


if __name__ == "__main__":
    if "--parent-watch" in sys.argv:
        serve()
    else:
        sys.exit(launch())
