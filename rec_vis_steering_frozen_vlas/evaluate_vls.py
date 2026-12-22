"""Evaluate pi0.5 alone and pi0.5 steered by VLS on LIBERO-PRO suites.

VLS runs in its own environment (vls/.venv, it needs a modified lerobot)
"""

import csv
import os
import re
import subprocess
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from evaluation_results import EvaluationResults  # same outputs as evaluate_libero_pro.py
from pi05_settings import NUM_INFERENCE_STEPS, REPLAN_STEPS, RUN_TAG, SETTINGS

ROOT = Path(__file__).resolve().parents[1]
VLS = ROOT / "rec_vis_steering_frozen_vlas/vls"
RUNS = ROOT / ".data/vls_runs"  # git-ignored
RESULTS = ROOT / ".data/evaluation_results"  # per-episode CSVs, same layout as evaluate_libero_pro.py

# What to run 
TAG = "spatial_swap_1_4_5_stage"  # fixed name: running again resumes (finished runs are skipped)
# Tasks where pi0.5 alone sometimes succeeds, sometimes fails (from the screening):
# 1 = next to the ramekin, 4 = in the top drawer of the wooden cabinet, 5 = on the ramekin.
SUITES = ("libero_spatial_swap",)

TASK_GROUPS = ((1, 4, 5),)  # 3 simulators at a time (GPU memory)
EPISODES_PER_TASK = 50  # same as evaluate_libero_pro.py; the same seeds are used in A and B
MODES = ("B",)  # A: pi0.5 alone, B: pi0.5 with VLS (needs OPENAI_API_KEY)

# Modifications of VLS (Hydra overrides of vls/configs/*.yaml)

# Applied in mode B only. Change or add any key of the VLS config here.
STEERING = {
    "main.sample_batch_size": 4,  # particles per action chunk
    "main.guide_scale": 80.0,  # guidance strength
    # The stage recognizer calls Gemini, which is not set up: with false only the stage-1 reward is used.
    "main.use_vlm_stage_recognition": "true",
}
# The LLM that writes the reward code (any OpenAI-compatible endpoint). Mode B only.
VLM = {
    "perception.vlm_agent.base_url": "https://opencode.ai/inference/go/openai/v1",
    "perception.vlm_agent.model": "deepseek-v4.1-flash",
    # Reasoning models spend tokens thinking before they answer.
    "perception.vlm_agent.max_completion_tokens": 8000,
    # Stage recognition goes through the same endpoint and model (Gemini's free tier allows ~20 requests/day).
    "perception.gemini.provider": "openai",
    "perception.gemini.base_url": "https://opencode.ai/inference/go/openai/v1",
    "perception.gemini.model": "deepseek-v4.1-flash",
    "perception.gemini.max_completion_tokens": 8000,
}
# ------------------------------------------------------------------------------------------------------


def hydra_args(suite, tasks, mode, run_dir):
    args = [
        "backend=libero",
        f"backend.libero.suite_name={suite}",
        f"backend.libero.task_ids_filter=[{','.join(map(str, tasks))}]",
        f"main.episode_num={len(tasks) * EPISODES_PER_TASK}",
        f"hydra.run.dir={run_dir}",
        # Same PI05 settings as evaluate_libero_pro.py and the harness (pi05_settings.py).
        f"policy.pi05.num_inference_steps={NUM_INFERENCE_STEPS}",
        f"policy.pi05.action_chunk_horizon={REPLAN_STEPS}",
    ]
    if mode == "A":
        args.append("main.use_guidance=false")
    else:
        args.append("main.use_guidance=true")
        args += [f"{key}={value}" for key, value in {**STEERING, **VLM}.items()]
    return args


def run_one(suite, tasks, mode, out):
    run_dir = out / suite / mode / f"tasks_{'-'.join(map(str, tasks))}"
    if (run_dir / "results.txt").exists():
        print(f"skip (done): {suite} mode {mode} tasks {tasks}", flush=True)
        return
    run_dir.parent.mkdir(parents=True, exist_ok=True)
    env = {
        **os.environ,
        "MUJOCO_GL": "egl",
        "LIBERO_CONFIG_PATH": str(VLS / ".libero_config"),  # keeps VLS's LIBERO apart from ~/.libero
        # VLS builds its OpenAI client at start-up even without guidance, so mode A needs a placeholder.
        "OPENAI_API_KEY": os.environ.get("OPENAI_API_KEY", "sk-unused-in-mode-a"),
    }
    command = [str(VLS / ".venv/bin/python"), "main.py", *hydra_args(suite, tasks, mode, run_dir)]
    log = run_dir.with_name(run_dir.name + ".log")
    print(f"=== {datetime.now():%H:%M:%S} {suite} | mode {mode} | tasks {list(tasks)} | "
          f"{len(tasks) * EPISODES_PER_TASK} episodes", flush=True)
    with log.open("w") as handle:
        code = subprocess.run(command, cwd=VLS, env=env, stdout=handle, stderr=subprocess.STDOUT).returncode
    found = re.findall(r"Success count:\s*(\d+)\s*/\s*(\d+)", (run_dir / "results.txt").read_text()) \
        if (run_dir / "results.txt").exists() else []
    print(f"    {found[-1][0]}/{found[-1][1]} successes" if found else f"    FAILED (exit {code}), see {log}", flush=True)
    if found:
        record_episodes(suite, tasks, mode, log)


def record_episodes(suite, tasks, mode, log, results_root=RESULTS):
    """Write per-episode results (episodes.csv, tasks.csv, suites.csv) from the VLS log of one run.

    Episode e (1-based) of the run is task tasks[(e-1) // EPISODES_PER_TASK], initial state and seed (e-1) % EPISODES_PER_TASK.
    VLS counts a crashed episode as a failure without saying so in results.txt: crashes are reported here.
    """
    text = log.read_text(errors="replace")
    finished = {int(e): (ok == "True", int(n)) for e, ok, n in
                re.findall(r"Episode (\d+) finished, success: (True|False), steps: (\d+)", text)}
    crashed = {int(e) for e in re.findall(r"Episode (\d+) (?:execution|preparation) failed", text)}
    names = [f"task_{task}" for task in tasks]
    results = EvaluationResults(results_root / f"{RUN_TAG}_vls-{mode}", {
        **SETTINGS, "model": "lerobot/pi05_libero_finetuned_v044", "mode": mode,
        "episodes_per_task": EPISODES_PER_TASK, "tasks": {suite: names},
        "steering": STEERING if mode == "B" else None, "seed": 0, "log": str(log),
    })
    for episode in range(1, len(tasks) * EPISODES_PER_TASK + 1):
        index = episode - 1
        success, steps = finished.get(episode, (False, 0))
        results.record(suite, names[index // EPISODES_PER_TASK], index % EPISODES_PER_TASK,
                       index % EPISODES_PER_TASK, success, steps)
    if crashed:
        results.report(f"WARNING: {len(crashed)} episode(s) crashed, counted as failures: {sorted(crashed)}")
    results.report(f"Saved per-episode results to {results.folder}")


def summarize(out):
    totals, detail = defaultdict(lambda: [0, 0]), []
    for results in sorted(out.glob("*/*/tasks_*/results.txt")):
        suite, mode, tasks = results.parts[-4], results.parts[-3], results.parts[-2].removeprefix("tasks_")
        found = re.findall(r"Success count:\s*(\d+)\s*/\s*(\d+)", results.read_text())
        if not found:
            continue
        successes, episodes = map(int, found[-1])  # VLS appends to results.txt: keep the last entry
        for key in ((suite, mode), ("all", mode)):
            totals[key][0] += successes
            totals[key][1] += episodes
        detail.append((suite, mode, tasks, successes, episodes))

    def cell(suite, mode):
        successes, episodes = totals.get((suite, mode), (0, 0))
        return f"{successes}/{episodes} ({100 * successes / episodes:.1f}%)" if episodes else "-"

    suites = sorted({suite for suite, _ in totals if suite != "all"}) + ["all"]
    table = ["| Suite | pi0.5 alone (A) | pi0.5 + VLS (B) |", "|---|---|---|"]
    table += [f"| {suite} | {cell(suite, 'A')} | {cell(suite, 'B')} |" for suite in suites]
    (out / "summary.md").write_text("\n".join(table) + "\n")
    with (out / "summary.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["suite", "mode", "tasks", "successes", "episodes"])
        writer.writerows(detail)
    print("\n" + "\n".join(table) + f"\n\nWritten: {out / 'summary.md'} and summary.csv")


if __name__ == "__main__":
    if not (VLS / ".venv/bin/python").exists():
        sys.exit("VLS environment missing: run rec_vis_steering_frozen_vlas/vls/setup_vls.sh first.")
    if "B" in MODES and not os.environ.get("OPENAI_API_KEY"):
        sys.exit("Mode B needs OPENAI_API_KEY in the environment (export it in your shell).")
    out = RUNS / TAG
    out.mkdir(parents=True, exist_ok=True)
    print(f"Evaluation '{TAG}' -> {out}", flush=True)
    for suite in SUITES:
        for tasks in TASK_GROUPS:
            for mode in MODES:
                run_one(suite, tasks, mode, out)
    summarize(out)
