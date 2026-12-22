"""Evaluate PI05 on selected LIBERO-Pro suites."""

import hashlib
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from time import perf_counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / ".data/LIBERO-Pro"

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("LIBERO_CONFIG_PATH", str(ROOT / ".venv/liberopro"))

from rec_vis_steering_frozen_vlas import libero_worker as worker
from robosuite.utils.transform_utils import quat2axisangle
# Spawned simulator processes do not need the policy or its weights.
if __name__ == "__main__":
    import torch
    from rec_vis_steering_frozen_vlas.evaluation_results import EvaluationResults
    from lerobot.policies.factory import make_pre_post_processors
    from rec_vis_steering_frozen_vlas.pi05_checkpoint import load_pi05
    from rec_vis_steering_frozen_vlas.pi05_settings import RUN_TAG, SETTINGS

MODEL_ID =  "lerobot/pi05_libero_finetuned_v044"
BASE_SUITES = ("spatial", "object", "goal", "long")
PERTURBATIONS = ("task","swap",)  # Choose from "object", "swap", "lan", "task", "env".
EPISODES_PER_TASK = 10
NUM_ENVS = 2
MAX_STEPS = {"spatial": 220, "object": 280, "goal": 300, "long": 520}
SETTLE_STEPS = 10
SEED = 0


def observation_batch(observations, language):
    def camera(key): # get the camera (not directly in the dataset generated in 3d)
        image = torch.from_numpy(np.stack([obs[key][::-1, ::-1] for obs in observations]))
        return image.permute(0, 3, 1, 2).float() / 255

    state = np.stack([np.concatenate([
        obs["robot0_eef_pos"],
        quat2axisangle(obs["robot0_eef_quat"].copy()),
        obs["robot0_gripper_qpos"],
    ]) for obs in observations])
    return {
        "observation.images.image": camera("agentview_image"),
        "observation.images.image2": camera("robot0_eye_in_hand_image"),
        "observation.state": torch.tensor(state, dtype=torch.float32),
        "task": [language] * len(observations),
    }


def prepare_tasks(suites): # do the downloads if not downloaded
    from huggingface_hub import snapshot_download
    from rec_vis_steering_frozen_vlas.libero_environment import prepare_environment

    # The upstream SHA256SUMS covers the extension, not these 16 suites.
    manifest = Path(__file__).with_name("libero_pro.sha256")
    tasks = {suite: [] for suite in suites}
    expected = {}
    for line in manifest.read_text().splitlines():
        digest, name = line.split("  ", 1)
        path = DATA / name
        suite = path.parent.name
        if suite in tasks:
            expected[name] = digest
            if path.suffix == ".bddl":
                tasks[suite].append(path)

    def needs_download(name):
        path = DATA / name
        return not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected[name]

    missing = [name for name in expected if needs_download(name)]
    if missing:
        print(f"Fetching {len(missing)} missing or mismatched LIBERO-Pro files...", flush=True)
        snapshot_download(
            "zhouxueyang/LIBERO-Pro",
            repo_type="dataset",
            revision="c86fc3b8293185a6f373677018ff3e37f8391602",
            local_dir=DATA,
            allow_patterns=missing,
            force_download=True,
        )
        for name in missing:
            if needs_download(name):
                raise RuntimeError(f"LIBERO-Pro checksum failed for {name}")
    for suite in suites:
        if suite.endswith("_env"):
            print(f"Preparing {suite} (living room table)...", flush=True)
            tasks[suite] = prepare_environment(DATA, suite, SEED)
    return tasks


def evaluate_task(task, suite, max_steps, workers, results): # run the eval loop with the parallelisation
    start = perf_counter()
    language = task.read_text().split("(:language", 1)[1].split(")", 1)[0].strip()
    if suite.endswith("_env"):
        states = np.load(task.with_suffix(".npy"))
    else:
        state_file = DATA / "init_files" / task.parent.name / task.with_suffix(".pruned_init").name
        states = torch.load(state_file, map_location="cpu", weights_only=False)
    successes = steps = chunks = 0
    reset_time = prep_time = inference_time = sim_time = camera_time = 0.0 # counters
    for first in range(0, EPISODES_PER_TASK, len(workers)):
        policy.reset()
        preprocess.reset()
        postprocess.reset()
        tick = perf_counter()
        pending = {
            pool: pool.submit(worker.reset, task, states[i], SEED + i, SETTLE_STEPS)
            for i, pool in enumerate(workers[:EPISODES_PER_TASK - first], first)
        }
        # Keep each worker's original index when its partner finishes early.
        indices = {pool: i for i, pool in enumerate(pending, first)}
        episode_steps = dict.fromkeys(pending, 0)
        active = {}
        for pool, future in pending.items():
            active[pool], render = future.result()
            camera_time += render
        reset_time += perf_counter() - tick

        remaining = max_steps
        while active:
            tick = perf_counter()
            with torch.inference_mode():
                batch = preprocess(observation_batch(list(active.values()), language))
                if device == "cuda":
                    torch.cuda.synchronize() # just to get accurate time precision
                prep_time += perf_counter() - tick
                tick = perf_counter()
                raw = policy.predict_action_chunk(batch)
                length = min(remaining, policy.config.n_action_steps, raw.shape[1])
                actions = postprocess(raw[:, :length]).float().cpu().numpy()
            inference_time += perf_counter() - tick
            chunks += 1
            remaining -= length

            tick = perf_counter()
            pending = {
                pool: pool.submit(worker.advance, chunk, remaining == 0)
                for pool, chunk in zip(active, actions, strict=True)
            }
            active = {}
            for pool, future in pending.items():
                obs, count, success, render = future.result()
                episode_steps[pool] += count
                steps += count
                successes += int(success)
                camera_time += render
                if obs is not None:
                    active[pool] = obs
                else:
                    i = indices[pool]
                    sim_time += perf_counter() - tick
                    results.record(suite, task.stem, i, SEED + i, success, episode_steps[pool])
                    tick = perf_counter()
            sim_time += perf_counter() - tick

    elapsed = perf_counter() - start
    timing = (
        f"{elapsed:.1f}s | {steps / elapsed:.1f} steps/s | reset {reset_time:.1f}s "
        f"prep {prep_time:.2f}s PI05 {inference_time:.1f}s/{chunks} batches "
        f"sim {sim_time:.1f}s | cameras {camera_time * 1000:.0f} worker-ms"
    )
    return successes, timing


# A spawn guard prevents child processes from launching another evaluation.
if __name__ == "__main__":
    if NUM_ENVS < 1:
        raise ValueError("NUM_ENVS must be positive.")
    started = perf_counter()
    if not BASE_SUITES or not set(BASE_SUITES) <= MAX_STEPS.keys():
        raise ValueError("Choose BASE_SUITES from spatial, object, goal, long.")
    if not PERTURBATIONS or not set(PERTURBATIONS) <= {"object", "swap", "lan", "task", "env"}:
        raise ValueError("Choose PERTURBATIONS from object, swap, lan, task, env.")
    if not 1 <= EPISODES_PER_TASK <= 50:
        raise ValueError("EPISODES_PER_TASK must be between 1 and 50.")

    suites = {
        f"libero_{'10' if base == 'long' else base}_{perturbation}": MAX_STEPS[base]
        for perturbation in PERTURBATIONS
        for base in BASE_SUITES
    }
    tasks = prepare_tasks(suites)
    torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    results = EvaluationResults(ROOT / ".data/evaluation_results" / RUN_TAG, {
        **SETTINGS,
        "model": MODEL_ID, "device": device, "base_suites": BASE_SUITES,
        "perturbations": PERTURBATIONS, "episodes_per_task": EPISODES_PER_TASK,
        "num_envs": NUM_ENVS, "max_steps": suites, "settle_steps": SETTLE_STEPS, "seed": SEED,
        "tasks": {suite: [task.stem for task in paths] for suite, paths in tasks.items()},
    })
    results.report(f"Saving evaluation results to {results.folder}")
    load_start = perf_counter()
    results.report(f"Loading {MODEL_ID} on {device} | {len(suites)} suites | {EPISODES_PER_TASK} episodes/task")
    policy = load_pi05(MODEL_ID, device)
    preprocess, postprocess = make_pre_post_processors(
        policy.config,
        MODEL_ID,
        preprocessor_overrides={"device_processor": {"device": device}},
    )

    count = min(NUM_ENVS, EPISODES_PER_TASK)
    results.report(f"Model + processors loaded in {perf_counter() - load_start:.1f}s | {count} simulators")
    total_successes = total_episodes = 0
    with ExitStack() as stack:
        # Each pool owns one simulator, keeping its physics state across chunks.
        workers = [
            stack.enter_context(ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn")))
            for _ in range(count)
        ]

        for suite, max_steps in suites.items():
            suite_start = perf_counter()
            results.report(f"\n{suite} | {max_steps} steps maximum")
            successes = 0
            for index, task in enumerate(tasks[suite], start=1):
                score, timing = evaluate_task(task, suite, max_steps, workers, results)
                successes += score
                results.report(f"  {index:2}/{len(tasks[suite])}  {score}/{EPISODES_PER_TASK}  {timing} | {task.stem}")

            episodes = len(tasks[suite]) * EPISODES_PER_TASK
            results.report(f"Suite success: {successes}/{episodes} ({successes / episodes:.1%}) | {perf_counter() - suite_start:.1f}s")
            total_successes += successes
            total_episodes += episodes

        for pool in workers:
            pool.submit(worker.close).result()

    results.report(f"\nSelected suites: {total_successes}/{total_episodes} ({total_successes / total_episodes:.1%}) | {perf_counter() - started:.1f}s total")
