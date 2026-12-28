"""Resumable RPent + subtask VLS on Vertex DeepSeek V4.1 Flash. See vertex100.sh."""
import argparse
import fcntl
import json
import math
import os
import secrets
import signal
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from http.server import ThreadingHTTPServer
from pathlib import Path

from rec_vis_steering_frozen_vlas.harness_vla import run_rpent as run
from rec_vis_steering_frozen_vlas.harness_vla import subtask_vls, vertex_pilot as vertex
from rec_vis_steering_frozen_vlas.harness_vla.results import write_csv

MODEL = "deepseek-ai/deepseek-v4.1-flash-maas"
MEMORY_VERSION = "GPT_5.5_xhigh"
MEMORY_REPO = "RLinf/RPent-memory@da70381c8b105a191d353acf9f5fcb095f89b5c8"
REASONING_EFFORT = "xhigh"
MODULE = "rec_vis_steering_frozen_vlas.harness_vla.vertex100"
SEGMENTATION = "sam3-int8"
# 25 episodes per suite. Match seeds across perturbations, avoid exploration seed 0.
PLAN = [(f"libero_{category}_{variant}", task, seed)
        for task in range(10)
        for i, category in enumerate(("object", "goal"))
        for variant in ("task", "swap")
        for seed in range(1, 3 + int(task % 2 == i))]
MAX_ATTEMPTS = 3


def episode_name(episode):
    return "_".join(map(str, episode))


def atomic_json(path, data):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as stream:
        json.dump(data, stream, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)


def manifest(root, plain):
    path = root / "config.json"
    settings = dict(version=1, model=MODEL, plain=plain, segmentation=SEGMENTATION,
                    turns=run.MAX_TURNS, steps=run.MAX_STEPS, memory=MEMORY_VERSION,
                    memory_repo=MEMORY_REPO, reasoning_effort=REASONING_EFFORT,
                    episodes=list(map(list, PLAN)), **run.SETTINGS)
    if path.exists():
        if json.loads(path.read_text()) != settings:
            raise SystemExit(f"Settings mismatch in {path}. Refusing to combine runs.")
    elif (root / "attempts").exists():
        raise SystemExit(f"Missing {path}. Check the existing attempts before resuming.")
    else:
        atomic_json(path, settings)


def usage(attempt):
    path = attempt / "usage.jsonl"
    totals = dict(calls=0, input=0, cached=0, output=0, provider_s=0., usd=0.)
    if path.exists():
        for line in path.read_bytes().splitlines():
            try:
                entry = json.loads(line)
            except (UnicodeDecodeError, json.JSONDecodeError):
                # Power loss can truncate the last record. Keep earlier billed calls.
                print(f"Incomplete usage record in {path}. Cost may be understated.")
                continue
            u = entry["usage"]
            totals["calls"] += 1
            totals["input"] += u["prompt_tokens"]
            totals["cached"] += (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
            totals["output"] += u["completion_tokens"]
            totals["provider_s"] += entry["seconds"]
            totals["usd"] += vertex.usd(u, MODEL)
    totals["usd"] = round(totals["usd"], 9)
    totals["provider_s"] = round(totals["provider_s"], 2)
    return totals


def scan(root, save=False):
    """RPent writes result.json atomically. CSV files can always be rebuilt."""
    completed, costs = {}, []
    for episode in PLAN:
        name = episode_name(episode)
        for attempt in sorted((root / "attempts" / name).glob("*")):
            path = attempt / "planner/result.json"
            try:
                row = run.read_result(path, episode)
            except (json.JSONDecodeError, KeyError, TypeError, UnicodeDecodeError):
                row = None
            if row:
                completed.setdefault(episode, row)
            costs.append(dict(episode=name, attempt=attempt.name, valid=bool(row), **usage(attempt)))
    if save:
        run.save_scores(root, completed)
        if costs:
            write_csv(root / "cost.csv", list(costs[0]), costs)
    spent = sum(row["usd"] for row in costs)
    wins = sum(r["success"] for r in completed.values())
    print(f"{len(completed)}/{len(PLAN)} complete | {wins} successes | "
          f"{len(costs)} attempts | estimated Vertex spend ${spent:.4f}", flush=True)
    return completed, spent


def planner(url, output, suite, task, seed, mode):
    """One fresh RPent/Codex process. Vertex credentials stay in the supervisor."""
    from robots.libero import tools
    from robots.libero.prompts import evaluate
    from rpent.cli.main import main

    tools.LiberoPrimitives = subtask_vls.primitives_for(run.make_rpc_client(url), mode == "plain")
    evaluate.ACTION += "\n" + subtask_vls.INSTRUCTIONS
    os.chdir(run.WORK)
    sys.argv = [
        "rpent", "--robot", "libero", "--libero-type", "pro",
        "--suite", suite, "--task", task, "--seed", seed,
        "--env-endpoint", url, "--sam3-endpoint", url, "--am-endpoint", url,
        "--am-backend", "pi05", "--planner", "codex", "--model", run.MODEL,
        "--reasoning-effort", REASONING_EFFORT,
        "--codex-sandbox", "read-only", "--memory-profile", "hf",
        "--memory-version", MEMORY_VERSION, "--memory-repo", MEMORY_REPO,
        "--max-episode-steps", str(run.MAX_STEPS),
        "--max-turns", str(run.MAX_TURNS), "--planner-timeout-s", "5000",
        "--output-dir", output,
    ]
    return main()


class Handler(vertex.Handler):
    def log_message(self, *args):
        pass

    def send_error(self, code, message=None, explain=None):
        print(f"Vertex adapter HTTP {code}", flush=True)
        if code in (400, 401, 402, 403, 404):
            self.server.failure = code
        return super().send_error(code, message, explain)


@contextmanager
def bridge(attempt, token, spent, cap):
    # A late response after interruption must never be charged to another attempt.
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        server.daemon_threads = False
        server.key = secrets.token_urlsafe(32)
        server.model = MODEL
        server.reasoning_effort = REASONING_EFFORT
        server.offline = server.require_tools = False
        server.lock = threading.Lock()
        server.token = token
        server.folder = attempt
        server.spent, server.stop_at = spent, cap
        server.failure = None
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield server
        finally:
            server.shutdown()
            thread.join()


def execute(root, attempt, url, episode, plain, token, spent, cap):
    home = attempt / "codex"
    home.mkdir(parents=True)
    (home / "config.toml").write_text(
        '[shell_environment_policy]\nexclude = ["*KEY*", "*TOKEN*", "*SECRET*"]\n')
    cmd = [sys.executable, "-u", "-m", MODULE, "_planner", url, str(attempt / "planner"),
           *map(str, episode), "plain" if plain else "guided"]
    with bridge(attempt, token, spent, cap) as server, (attempt / "planner.log").open("w") as log:
        env = dict(os.environ, CODEX_API_KEY=server.key, CODEX_HOME=str(home),
                   CODEX_BASE_URL=f"http://127.0.0.1:{server.server_port}/v1", CODEX_MODEL=run.MODEL)
        with subprocess.Popen(cmd, cwd=run.ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                              start_new_session=True, stdin=subprocess.DEVNULL) as proc:
            try:
                deadline = time.monotonic() + 5400
                while proc.poll() is None:
                    if (root / "STOP").exists() or server.failure or time.monotonic() >= deadline:
                        break
                    time.sleep(1)
            finally:
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGTERM)
                    try:
                        proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid, signal.SIGKILL)
        print(f"Planner exit {proc.returncode}. Log {attempt / 'planner.log'}")
    return server.failure


def paused(root):
    return (root / "PAUSE").exists() or (root / "STOP").exists()


def batch(root, plain, cap):
    manifest(root, plain)
    completed, spent = scan(root, save=True)
    failures = 0
    while len(completed) < len(PLAN) and not paused(root):
        try:
            if spent >= cap:
                raise SystemExit("Vertex spending threshold reached.")
            token = vertex.credentials()
            pending = [ep for ep in PLAN if ep not in completed]
            service = root / "services" / run.timestamp()
            with run.simulator_service(SEGMENTATION, pending[0], service, server="subtask_vls") as (rpc, url):
                for episode in pending:
                    if paused(root):
                        return
                    if spent >= cap:
                        raise SystemExit("Vertex spending threshold reached.")
                    rpc.call("env.configure", args=episode, timeout_s=450)
                    if paused(root):
                        return
                    attempt = root / "attempts" / episode_name(episode) / run.timestamp()
                    attempt.mkdir(parents=True)
                    print(f"[{len(completed)+1}/{len(PLAN)}] {episode} | {attempt}", flush=True)
                    error = execute(root, attempt, url, episode, plain, token, spent, cap)
                    completed, spent = scan(root, save=True)
                    if paused(root):
                        return
                    if error == 401:
                        raise RuntimeError("Vertex authorization expired. Refreshing credentials.")
                    if error:
                        raise SystemExit(f"Paused after HTTP {error}. Check Vertex access or spending threshold.")
                    if episode not in completed:
                        raise RuntimeError(f"No valid outcome for {episode}. See {attempt / 'planner.log'}")
                    failures = 0
        except Exception as exc:
            # Retry a lost connection or failed GPU service with new ADC and simulator.
            completed, spent = scan(root, save=True)
            failures += 1
            print(f"{type(exc).__name__}: {exc}", flush=True)
            if paused(root):
                return
            if failures >= MAX_ATTEMPTS:
                raise SystemExit("Three consecutive errors. Check the logs and rerun to resume.") from exc
            print("Restarting services after backoff...", flush=True)
            for _ in range(30 * failures):
                if paused(root):
                    return
                time.sleep(1)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Run again to resume. Pause finishes this episode. Stop interrupts it. "
               "Status reads local checkpoints without contacting Vertex.")
    parser.add_argument("action", choices=("run", "status", "pause", "stop"), default="run", nargs="?")
    parser.add_argument("--plain", action="store_true")
    parser.add_argument("--max-usd", type=float, default=math.inf, help="Stop at estimated cumulative USD")
    args = parser.parse_args()
    if not args.max_usd > 0:
        parser.error("--max-usd must be positive")
    mode = "plain" if args.plain else "guided"
    root = run.WORK / "batches" / "vertex100" / mode / run.RUN_TAG
    print(f"{MODEL} | {mode} | reasoning={REASONING_EFFORT} | memory={MEMORY_VERSION} | {root}", flush=True)
    if args.action == "status":
        scan(root)
        if paused(root):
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
        for flag in ("PAUSE", "STOP"):
            (root / flag).unlink(missing_ok=True)
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, lambda *_: (root / "STOP").touch())
        batch(root, args.plain, args.max_usd)
        if paused(root):
            print("Paused. Repeat the launch command to resume.")


if __name__ == "__main__":
    if sys.argv[1:2] == ["_planner"]:
        sys.exit(planner(*sys.argv[2:]))
    sys.exit(main())
