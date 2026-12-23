"""Run one LIBERO-Pro episode or a resumable batch with RPent, Codex and the local PI05 policy."""
import argparse
import json
import subprocess
import sys
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from rpent.utils.daemon import ProcessDaemon, pick_free_port
from rpent.utils.rpc import make_rpc_client, wait_for_ready

from rec_vis_steering_frozen_vlas.harness_vla.rpent_go import MODEL, ROOT, WORK, planner_env
from rec_vis_steering_frozen_vlas.harness_vla.results import read_result, save_scores
from rec_vis_steering_frozen_vlas.harness_vla.settings import RUN_TAG, SETTINGS

# Batch settings. Use a new name for an independent repetition.
BATCH_NAME = "libero-pro"
BASE_SUITES = ("spatial", "object", "goal", "10")
PERTURBATIONS = ("task", "swap")
TASKS = (0, 1)
EPISODES_PER_TASK = 50
BATCH_SEGMENTATION = "mujoco"

# Single episode settings.
SUITE = "libero_object_swap"
TASK = 2
SEED = 0
SEGMENTATION = "sam3-int8"  # or "mujoco" for privileged instance masks


# Shared harness limits.
MAX_STEPS = 10000
MAX_TURNS = 100


@contextmanager
def simulator_service(segmentation, episode, output, server="rpent_libero"):
    suite, task, seed = episode
    sam = WORK / "sam3.pt"
    if segmentation == "sam3-int8" and (not sam.is_file() or not (WORK / "sam3-python/sam3").is_dir()):
        raise SystemExit("Run bash rec_vis_steering_frozen_vlas/harness_vla/install_rpent.sh first.")

    output.mkdir(parents=True)
    (output / "config.json").write_text(json.dumps({
        **SETTINGS, "suite": suite, "task": task, "seed": seed, "segmentation": segmentation,
    }, indent=2) + "\n")
    port = pick_free_port()
    url = f"http://127.0.0.1:{port}"
    service = ProcessDaemon(
        "PI05 + LIBERO-Pro",
        [sys.executable, "-m", f"rec_vis_steering_frozen_vlas.harness_vla.{server}",
        suite, str(task), str(seed), str(MAX_STEPS), str(port), segmentation, "--parent-watch"],
        env_overrides={"PYTHONPATH": str(WORK / "sam3-python")} if segmentation == "sam3-int8" else {},
        cwd=str(ROOT), log_path=str(output / "libero.log"), prepend_rlinf=False,
    )
    print(f"Starting PI05 + LIBERO-Pro ({segmentation}). Logs in {output}", flush=True)
    service.start()
    try:
        rpc = make_rpc_client(url)
        wait_for_ready(rpc, timeout_s=450, daemon=service)
        yield rpc, url
    finally:
        service.stop()


def plan(url, episode, output, smoke=False):
    suite, task, seed = episode
    env = planner_env()
    args = [
        str(Path(sys.executable).with_name("rpent")), "--robot", "libero", "--libero-type", "pro",
        "--suite", suite, "--task", str(task), "--seed", str(seed),
        "--env-endpoint", url, "--sam3-endpoint", url, "--am-endpoint", url, "--am-backend", "pi05",
        "--planner", "codex", "--model", MODEL, "--codex-sandbox", "read-only",
        "--memory-profile", "hf", "--memory-version", "GPT_5.5_xhigh",
        "--max-episode-steps", str(MAX_STEPS), "--max-turns", str(1 if smoke else MAX_TURNS),
        "--planner-timeout-s", str(90 if smoke else 5000), "--output-dir", str(output / "planner"),
    ]
    return subprocess.call(args, cwd=WORK, env=env)


def run(segmentation, smoke=False, local_check=False):
    episode = (SUITE, TASK, SEED)
    output = WORK / "runs" / segmentation / RUN_TAG / timestamp()
    with simulator_service(segmentation, episode, output) as (rpc, url):
        if smoke or local_check:
            from components.models.sam3.client import Sam3Client
            from components.models.openpi.client import Pi05VLAClient
            from robots.libero.env_client import LiberoEnvClient

            simulator = LiberoEnvClient(rpc, expected_meta=dict(
                suite=SUITE, task=TASK, seed=SEED, max_episode_steps=MAX_STEPS))
            obs, _ = simulator.reset()
            model = Pi05VLAClient(make_rpc_client(url), embodiment="libero")
            actions = model.predict(obs)
            image = simulator.render_camera("agentview")[::-1].copy()
            simulator.chunk_step(actions)
            mask = Sam3Client(make_rpc_client(url), timeout_s=240).segment(
                image, text_prompt="basket")
            print(f"{segmentation} responded (basket found: {mask.found}).", flush=True)
            print(f"Executed a PI05 chunk {actions.shape} in simulation.", flush=True)
            if local_check:
                return 0
        return plan(url, episode, output, smoke)


def timestamp():
    return datetime.now().strftime("%Y%m%d-%H%M%S-%f")


def schedule():
    if (not set(BASE_SUITES) <= {"spatial", "object", "goal", "10"}
            or not set(PERTURBATIONS) <= {"task", "swap"}
            or not set(TASKS) <= set(range(10)) or not 1 <= EPISODES_PER_TASK <= 50):
        raise ValueError("Check batch suites, perturbations, task IDs and episode count")
    episodes = [(f"libero_{base}_{variant}", task, seed)
                for base in BASE_SUITES for variant in PERTURBATIONS
                for task in TASKS for seed in range(EPISODES_PER_TASK)]
    if not episodes or len(set(episodes)) != len(episodes):
        raise ValueError("Batch must be nonempty and contain unique episodes")
    return episodes


def batch(segmentation, dry_run=False):
    episodes = schedule()
    folder = WORK / "batches" / BATCH_NAME / segmentation / RUN_TAG
    settings = dict(**SETTINGS, model=MODEL, steps=MAX_STEPS, turns=MAX_TURNS, segmentation=segmentation,
                    suites=list(BASE_SUITES), variants=list(PERTURBATIONS), tasks=list(TASKS),
                    episodes_per_task=EPISODES_PER_TASK)
    config = folder / "config.json"
    if config.exists() and json.loads(config.read_text()) != settings:
        raise SystemExit("Batch settings changed. Choose a new BATCH_NAME to keep results separate.")
    completed = {}
    pending = []
    for episode in episodes:
        suite, task, seed = episode
        root = folder / suite / f"task-{task}" / f"seed-{seed:02}"
        for path in sorted(root.glob("*/planner/result.json"), reverse=True):
            row = read_result(path, episode)
            if row:
                completed[episode] = row
                break
        else:
            pending.append((episode, root))
    total = len(episodes)
    print(f"{segmentation} | {total} episodes | {len(completed)} complete | {len(pending)} pending")
    print(f"Results: {folder}", flush=True)
    if dry_run:
        for suite in dict.fromkeys(e[0] for e in episodes):
            print(f"{suite}: tasks {TASKS}, seeds 0–{EPISODES_PER_TASK - 1}")
        return 0

    folder.mkdir(parents=True, exist_ok=True)
    if not config.exists():
        config.write_text(json.dumps(settings, indent=2))
    summary = save_scores(folder, completed)
    if pending:
        session = timestamp()
        with simulator_service(segmentation, pending[0][0], folder / "services" / session) as (rpc, url):
            for episode, root in pending:
                suite, task, seed = episode
                print(f"[{len(completed)+1}/{total}] {suite} task {task} seed {seed}", flush=True)
                rpc.call("env.configure", args=episode, timeout_s=450)
                output = root / session
                output.mkdir(parents=True)
                code = plan(url, episode, output)
                result = read_result(output / "planner/result.json", episode)
                if result is None:
                    raise SystemExit(f"No valid result in {output} (exit {code}). Check logs and rerun to resume.")
                completed[episode] = result
                summary = save_scores(folder, completed)
                wins = sum(row["success"] for row in completed.values())
                print(f"Success {result['success']} | overall {wins}/{len(completed)}", flush=True)
                if code:
                    raise SystemExit(f"Planner exited {code}. Valid result saved. Check {output} and resume.")
    for row in summary:
        print(f"{row['name']}: {row['successes']}/{row['episodes']} ({row['success_rate']:.1%})")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--segmentation", choices=("mujoco", "sam3-int8"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--batch", action="store_true", help="Run or resume the configured batch")
    mode.add_argument("--dry-run", action="store_true", help="Preview the batch without launching services")
    mode.add_argument("--smoke", action="store_true", help="Local checks plus a bounded Codex turn")
    mode.add_argument("--local-check", action="store_true", help="Exercise PI05 and masks without Codex")
    args = parser.parse_args()
    if args.batch or args.dry_run:
        raise SystemExit(batch(args.segmentation or BATCH_SEGMENTATION, args.dry_run))
    raise SystemExit(run(args.segmentation or SEGMENTATION, args.smoke, args.local_check))
