"""Loopback RPent environment and VLA service for the project's LeRobot PI05."""
import os
import re
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("LIBERO_CONFIG_PATH", str(ROOT / ".venv/liberopro"))

from liberopro.liberopro.benchmark.libero_suite_task_map import libero_task_map
from liberopro.liberopro.envs import OffScreenRenderEnv
from robosuite.utils import camera_utils
from robosuite.utils.transform_utils import quat2axisangle
from rpent.components.env.action_spec import box_action_spec
from rpent.components.env.facade import BaseEnvFacade
from rpent.utils.rpc.main_thread_serve import MainThreadServeMixin

from rec_vis_steering_frozen_vlas.harness_vla.settings import SETTINGS

CHECKPOINT = "lerobot/pi05_libero_finetuned_v044"


class LiberoService(MainThreadServeMixin, BaseEnvFacade):
    
    policy_options = {}  # extra load_pi05 arguments, set by subclasses
    def __init__(self, suite, task, seed, limit, segmentation):
        self.oracle = None
        if segmentation == "mujoco":
            from rec_vis_steering_frozen_vlas.harness_vla.mujoco_masks import MujocoMasks
            self.oracle = MujocoMasks()
        elif segmentation != "sam3-int8":
            raise ValueError(f"Unknown segmentation backend: {segmentation}")
        self.env = None
        self.limit = limit
        self.configure(suite, task, seed)
        super().__init__()
        self._rpc.update({"env.raw_obs": self.raw_obs, "vla.predict": self.predict,
                          "vla.status": lambda: {"action_chunk": self.policy.config.n_action_steps}})

        self._rpc["env.configure"] = self.configure

    def configure(self, suite, task, seed):
        """Switch tasks on the EGL thread, retaining the loaded networks."""
        from rec_vis_steering_frozen_vlas.evaluate_libero_pro import prepare_tasks

        # Match the RPent branch's base-task order, not alphabetical BDDL order.
        base, variant = suite.rsplit("_", 1)
        if variant not in ("task", "swap") or base not in ("libero_spatial", "libero_goal", "libero_object", "libero_10"):
            raise ValueError("Choose one of RPent's eight LIBERO-Pro task/swap suites")
        if not 0 <= task < 10 or seed < 0:
            raise ValueError("Expected task 0–9 and a nonnegative seed")
        if self.env is None or (suite, task) != (self.meta["suite"], self.meta["task"]):
            name = libero_task_map[base][task]
            path = next(p for p in prepare_tasks([suite])[suite] if p.stem == name)
            self.language = re.search(r"\(:language\s+([^)]+)\)", path.read_text())[1].strip()
            self.states = torch.load(ROOT / ".data/LIBERO-Pro/init_files" / suite / f"{name}.pruned_init",
                                weights_only=False, map_location="cpu")
            if self.env is not None:
                self.env.close()
            self.env = OffScreenRenderEnv(bddl_file_name=str(path), camera_heights=256,
                                          camera_widths=256, camera_depths=True, horizon=self.limit + 60)
        self.initial = self.states[seed % len(self.states)]
        self.meta = dict(suite=suite, task=task, seed=seed, max_episode_steps=self.limit)
        torch.manual_seed(seed)
        if self.oracle is not None:
            self.oracle.frames.clear()
        if hasattr(self, "policy"):
            self.policy.reset()
            self.pre.reset()
            self.post.reset()
        return self.meta

    @torch.inference_mode()
    def segment(self, *args, **kwargs):
        # Both backends implement RPent's existing segmentation RPC.
        return self.segmenter.segment(*args, **kwargs)

    def load_policy(self):
        from lerobot.policies.factory import make_pre_post_processors
        from rec_vis_steering_frozen_vlas.pi05_checkpoint import load_pi05

        if not torch.cuda.is_available():
            raise RuntimeError("Run the RPent harness with CUDA available.")
        self._rpc["sam3.segment"] = self.segment
        self.policy = load_pi05(CHECKPOINT, "cuda", compile_model=False,**self.policy_options, **SETTINGS)
        self.pre, self.post = make_pre_post_processors(
            self.policy.config, CHECKPOINT, preprocessor_overrides={"device_processor": {"device": "cuda"}})

        self.segmenter = self.oracle
        if self.oracle is None:
            from rec_vis_steering_frozen_vlas.harness_vla.sam3_int8 import Int8Sam3
            torch.cuda.empty_cache()
            self.segmenter = Int8Sam3(str(Path(__file__).resolve().parent / ".rpent/sam3.pt"))

    def prepare(self, obs):
        """Convert a Harness observation into a PI05 input."""
        def images(key):
            return torch.as_tensor(np.array(obs[key])).permute(0, 3, 1, 2).float() / 255

        return self.pre({
            "observation.images.image": images("main_images"),
            "observation.images.image2": images("wrist_images"),
            "observation.state": torch.tensor(obs["states"], dtype=torch.float32),
            "task": obs["task_descriptions"],
        })

    @torch.no_grad()
    def predict(self, obs, options=None):
        batch = self.prepare(obs)
        actions = self.policy.predict_action_chunk(batch)[:, :self.policy.config.n_action_steps]
        return self.post(actions).float().cpu().numpy()
    
    def get_env_meta(self):
        return self.meta

    def get_task_language(self):
        return self.language

    def get_action_spec(self):
        low, high = self.env.env.action_spec
        return {"default": box_action_spec(low, high, "OSC pose delta xyz, axis-angle, gripper (-1 open, +1 close)")}

    def raw_obs(self):
        raw = dict(self.raw, task_descriptions=self.language)
        if self.oracle is not None:
            # Sensor frames can come from an earlier physics substep. Render
            # artifact RGB, depth and IDs together, leaving PI05 inputs alone.
            for camera in ("agentview", "robot0_eye_in_hand"):
                rgb, depth = self.render_camera(camera, 256, 256, depth=True)
                raw[camera + "_image"] = rgb
                raw[camera + "_depth"] = depth[..., None]
        return raw

    def observation(self):
        obs = self.raw
        state = np.concatenate([obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"].copy()),
                                obs["robot0_gripper_qpos"]])
        return dict(main_images=obs["agentview_image"][::-1, ::-1].copy(),
                    wrist_images=obs["robot0_eye_in_hand_image"][::-1, ::-1].copy(),
                    states=state.astype(np.float32), task_descriptions=self.language)

    def reset(self):
        self.steps = 0
        self.env.seed(self.meta["seed"])
        self.env.reset()
        self.env.set_init_state(self.initial)
        for _ in range(10):
            self.raw, *_ = self.env.step([0.] * 6 + [-1.])
        return self.observation(), {}

    def step(self, action):
        self.raw, reward, done, info = self.env.step(np.asarray(action))
        self.steps += 1
        return self.observation(), reward, bool(done), self.steps >= self.meta["max_episode_steps"], info

    def chunk_step(self, actions, return_all_frames=False):
        rows = [self.step(action) for action in actions]
        frames, rewards, done, truncated, info = zip(*rows)
        return (list(frames) if return_all_frames else frames[-1],
                np.asarray(rewards), np.asarray(done), np.asarray(truncated), info[-1])

    def render_camera(self, camera_name="agentview", height=1024, width=1024, depth=False):
        result = self.env.sim.render(camera_name=camera_name, height=height, width=width, depth=depth)
        if self.oracle is not None:
            self.oracle.capture(self.env, camera_name, result[0] if depth else result)
        return result

    def get_camera_meta(self, camera_name="agentview", height=256, width=256):
        sim = self.env.sim
        return dict(intrinsic_K=camera_utils.get_camera_intrinsic_matrix(sim, camera_name, height, width).tolist(),
                    extrinsic_cam2world=camera_utils.get_camera_extrinsic_matrix(sim, camera_name).tolist(),
                    depth_near=sim.model.vis.map.znear * sim.model.stat.extent,
                    depth_far=sim.model.vis.map.zfar * sim.model.stat.extent)


def main(service_class=LiberoService):
    suite, task, seed, limit, port, segmentation = sys.argv[1:7]
    torch.manual_seed(int(seed))
    service = service_class(suite, int(task), int(seed), int(limit), segmentation)
    try:
        service.load_policy()
        service.serve(transport="http", host="127.0.0.1", port=int(port), parent_watch=True)
    finally:
        service.env.close()


if __name__ == "__main__":
    main()