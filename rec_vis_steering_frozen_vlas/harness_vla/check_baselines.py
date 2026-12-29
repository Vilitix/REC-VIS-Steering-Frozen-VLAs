"""Check that Harness + VLS (subtask_vls.py) reproduces both of its baselines. No LLM.

1. Guidance off: same actions as plain PI05.
2. Fixed reward: same actions as the original VLS code with the same reward.

Both codes run in the same simulator, with the settings of our PI05 and VLS runs.
Each mode plays the same episodes in its own process and saves every action.
    python check_baselines.py run MODE OUT     (MODE is one of MODES)
    python check_baselines.py compare OUT
    python check_baselines.py same             (both checks, both codes get the same images)
"""
import copy
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
VLS = ROOT / "rec_vis_steering_frozen_vlas/vls"
sys.path.insert(0, str(ROOT))

MODES = ("pi05", "pi05_again", "harness_off", "harness_off_again", "vls", "harness_on")
SETTINGS = dict(replan_steps=10, num_inference_steps=10)
# suite, task, initial state and seed, reward metric
EPISODES = [("libero_object_task", 0, 1, "xyz"), ("libero_object_swap", 1, 1, "xyz"),
            ("libero_goal_swap", 1, 1, "xy")]
MAX_STEPS = 280     # guidance off: full episodes
GUIDED_STEPS = 60   # fixed reward: 6 predictions, about 10 s each on a TITAN X
PARTICLES = 10
# Same meaning as Stage.reward in subtask_vls.py, written the way VLS receives its rewards.
REWARD = """
def stage1_guidance1(keypoints, trajectory_3d):
    end = trajectory_3d[:, -1, :{n}]
    return -torch.norm(end - keypoints[0, :{n}], dim=-1).mean()
"""


def fixed_target(service):
    """First object of the task, 5 cm above its center, read once after the reset."""
    env = service.env.env
    name = env.obj_of_interest[0]
    body = {**env.objects_dict, **env.fixtures_dict}[name].root_body
    position = env.sim.data.body_xpos[env.sim.model.body_name2id(body)]
    return [float(x) for x in position + [0, 0, 0.05]]


def pi05_service():
    """Plain PI05 with the observation code of our baseline, evaluate_libero_pro.py."""
    from rec_vis_steering_frozen_vlas import evaluate_libero_pro as baseline
    from rec_vis_steering_frozen_vlas.harness_vla.rpent_libero import LiberoService
    baseline.torch = torch  # that file imports torch only when run as a script

    class Service(LiberoService):
        def predict(self, obs, options=None):
            with torch.inference_mode():
                batch = self.pre(baseline.observation_batch([self.raw], self.language))
                actions = self.policy.predict_action_chunk(batch)[:, :self.policy.config.n_action_steps]
                return self.post(actions).float().cpu().numpy()
    return Service


def vls_service(): 
    """Original VLS policy, LIBERO adapter, reward loader and config values."""
    from omegaconf import OmegaConf
    from rec_vis_steering_frozen_vlas.harness_vla.rpent_libero import LiberoService
    sys.path.insert(0, str(VLS))
    from core.env_adapters import LiberoAdapter
    from core.pi05_steer import PI05PolicySteer
    from lerobot.processor.pipeline import PolicyProcessorPipeline
    from utils.guidance_utils import load_functions_from_txt
    config = OmegaConf.load(VLS / "configs/config.yaml").main

    class Service(LiberoService):
        policy_options = {"policy_class": PI05PolicySteer}

        def load_policy(self):
            super().load_policy()
            self.connect()

        def connect(self):
            # Keep the adapter's real geometry code, but on this simulator.
            adapter = LiberoAdapter.__new__(LiberoAdapter)
            adapter._get_current_robosuite_env = lambda: self.env.env
            adapter.env_postprocessor = PolicyProcessorPipeline(steps=[])
            cfg = self.policy.config
            self.policy.post_init(adapter=adapter, postprocessor=self.post, sample_batch_size=PARTICLES,
                                  policy_config=dict(num_inference_steps=cfg.num_inference_steps,
                                                     action_chunk_horizon=cfg.n_action_steps))

        def set_reward(self, metric, target):
            self.target = target
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "stage1_guidance.txt"
                path.write_text(REWARD.format(n=2 if metric == "xy" else 3))
                self.functions = load_functions_from_txt(path)
            assert len(self.functions) == 1

        def predict(self, obs, options=None):
            batch = {k: np.repeat(obs[k], PARTICLES, axis=0) for k in ("main_images", "wrist_images", "states")}
            batch["task_descriptions"] = list(obs["task_descriptions"]) * PARTICLES
            actions = self.policy.select_action(
                self.prepare(batch), generate_new_chunk=True, use_guidance=True,
                keypoints=np.array([self.target]), guidance_fns=self.functions,
                guide_scale=config.guide_scale, sigmoid_k=config.sigmoid_k, sigmoid_x0=config.sigmoid_x0,
                start_ratio=config.start_ratio, use_diversity=config.use_diversity,
                diversity_scale=config.diversity_scale, use_fkd=config.use_fkd, fkd_config=dict(config.fkd))
            assert self.policy._stage_init_reward is not None, "VLS guidance was skipped"
            return actions[:1].float().cpu().numpy()
    return Service


def harness_service():
    """Server class of subtask_vls.serve(), without starting the server.

    subtask_vls.py fixes the FKD frequency at 2. We replace it with 5, as in our VLS runs.
    """
    from rec_vis_steering_frozen_vlas.harness_vla import rpent_libero, subtask_vls
    found = []
    rpent_libero.main = found.append
    subtask_vls.serve()

    class Service(found[0]):
        def load_policy(self):
            super().load_policy()
            select = self.policy.select_action
            self.policy.select_action = lambda *args, fkd_config, **kwargs: select(
                *args, fkd_config=dict(fkd_config, resample_frequency=5), **kwargs)

        def set_reward(self, metric, target):
            # A tiny tolerance keeps the same stage active for the whole episode.
            self.subtask([dict(metric=metric, target=target, tolerance=1e-6)])
    return Service


def batched(obs):
    return dict(main_images=obs["main_images"][None], wrist_images=obs["wrist_images"][None],
                states=obs["states"][None], task_descriptions=[obs["task_descriptions"]])


def play(service, mode, suite, task, seed, metric):
    service.configure(suite, task, seed)
    obs, _ = service.reset()
    target = fixed_target(service)
    if mode.startswith("harness_off"):
        # Steer once, then clear: nothing of the previous reward may remain.
        service.set_reward(metric, target)
        service.predict(batched(obs))
        service.subtask(None)
    elif not mode.startswith("pi05"):
        service.set_reward(metric, target)
    torch.manual_seed(seed)

    limit = MAX_STEPS if mode.startswith(("pi05", "harness_off")) else GUIDED_STEPS
    states, chunks, success = [obs["states"]], [], False
    while len(states) <= limit and not success:
        actions = service.predict(batched(obs))[0]
        chunks.append(actions)
        for action in actions:
            obs, _, success, *_ = service.step(action)
            states.append(obs["states"])
            if success:
                break
    if mode == "harness_on":
        assert service.index == 0, "The stage ended early"
    return dict(actions=np.array(chunks), states=np.array(states), success=success, target=np.array(target))


def load(cls, episode):
    from rec_vis_steering_frozen_vlas.harness_vla import rpent_libero
    rpent_libero.SETTINGS = SETTINGS
    service = cls(*episode[:3], MAX_STEPS + 20, "mujoco")
    service.load_policy()
    return service


def run(mode, out):
    make = pi05_service if mode.startswith("pi05") else harness_service if mode.startswith("harness") else vls_service
    service = load(make(), EPISODES[0])
    out.mkdir(parents=True, exist_ok=True)
    for i, episode in enumerate(EPISODES):
        start = time.time()
        result = play(service, mode, *episode)
        np.savez(out / f"{mode}_{i}.npz", **result)
        print(f"{mode} {episode} chunks={len(result['actions'])} success={result['success']} "
              f"{time.time() - start:.0f}s peak={torch.cuda.max_memory_allocated() / 2**30:.1f}GB", flush=True)
    service.env.close()


def same():
    """At each step, give both codes the same images, state and noise.

    One simulator and one copy of the weights. The harness actions are played.
    """
    plain = pi05_service().predict
    original = vls_service()  # before the harness, which replaces VLS's simulator imports
    service = load(harness_service(), EPISODES[0])
    vls = original.__new__(original)
    vls.pre, vls.post, vls.env = service.pre, service.post, service.env
    vls.policy = copy.copy(service.policy)  # same weights, separate VLS state and adapter
    del vls.policy.select_action  # the copy must call VLS, not the harness's modified version
    vls.connect()

    for guided in (False, True):
        for suite, task, seed, metric in EPISODES:
            service.configure(suite, task, seed)
            vls.env = service.env
            vls.policy.reset()
            obs, _ = service.reset()
            target = fixed_target(service)
            service.set_reward(metric, target)
            if guided:
                vls.set_reward(metric, target)
            else:
                # Steer once, then clear: nothing of the previous reward may remain.
                service.predict(batched(obs))
                service.subtask(None)
            identical = predictions = steps = gap = 0
            success = False
            while steps < (GUIDED_STEPS if guided else MAX_STEPS) and not success:
                torch.manual_seed(predictions)
                actions = service.predict(batched(obs))[0]
                torch.manual_seed(predictions)
                reference = (vls.predict(batched(obs)) if guided else plain(service, None))[0]
                identical += np.array_equal(actions, reference)
                gap = max(gap, np.abs(actions - reference).max())
                predictions += 1
                for action in actions:
                    obs, _, success, *_ = service.step(action)
                    steps += 1
                    if success:
                        break
            if guided:
                assert service.index == 0, "The stage ended early"
            print(f"same images, {'fixed reward' if guided else 'guidance off'}, {suite} {task}: "
                  f"identical {identical}/{predictions}, max gap {gap:.2e}, success {success}", flush=True)
    service.env.close()


def compare(out):
    pairs = [("pi05", "pi05_again", "PI05 against itself"),
             ("pi05", "harness_off", "TEST 1, guidance off"),
             ("harness_off", "harness_off_again", "harness against itself"),
             ("vls", "harness_on", "TEST 2, fixed reward")]
    for a, b, label in pairs:
        print(f"\n{label}: {a} vs {b}")
        for i, episode in enumerate(EPISODES):
            files = [out / f"{mode}_{i}.npz" for mode in (a, b)]
            if not all(f.exists() for f in files):
                print("  missing", episode)
                continue
            x, y = map(np.load, files)
            assert np.array_equal(x["target"], y["target"])
            n = min(len(x["actions"]), len(y["actions"]))
            gap = np.abs(x["actions"][:n] - y["actions"][:n]).reshape(n, -1).max(1)
            m = min(len(x["states"]), len(y["states"]))
            path = np.linalg.norm(x["states"][:m, :3] - y["states"][:m, :3], axis=1).max() * 1000
            different = np.flatnonzero(gap > 0)
            print(f"  {episode}: chunks {len(x['actions'])}/{len(y['actions'])} | "
                  f"identical {n - len(different)}/{n} | first difference {different[0] if len(different) else '-'} | "
                  f"first chunk gap {gap[0]:.2e} | max gap {gap.max():.2e} | gripper path gap {path:.3f} mm | "
                  f"success {bool(x['success'])}/{bool(y['success'])}")


if __name__ == "__main__":
    if sys.argv[1] == "run" and sys.argv[2] in MODES:
        run(sys.argv[2], Path(sys.argv[3]))
    elif sys.argv[1] == "compare":
        compare(Path(sys.argv[2]))
    elif sys.argv[1] == "same":
        same()
    else:
        sys.exit(__doc__)
