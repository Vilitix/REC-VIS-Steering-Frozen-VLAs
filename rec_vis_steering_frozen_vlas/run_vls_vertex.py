"""Resumable VLS mode B experiment. Start via bash run_vls_vertex.sh."""
import csv
import fcntl
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from evaluate_vls import RUNS, VLS

VARIANT = []
if __name__ == "__main__" and sys.argv[1:2] in (["--dinov3"], ["--fkd"], ["--best10"]):
    VARIANT = [sys.argv.pop(1)]
DINO3 = bool(VARIANT)
CORRECTED = VARIANT == ["--fkd"]
BEST10 = VARIANT == ["--best10"]
OUT = RUNS / {
    "": "vertex400", "--dinov3": "vertex400-dinov3",
    "--fkd": "vertex400-dinov3-fkd", "--best10": "vertex400-dinov3-best10",
}[VARIANT[0] if VARIANT else ""]
SUITES = [f"libero_{category}_{variation}" for variation in ("task", "swap")
          for category in ("object", "goal")]
PLAN = [(s, t, i) for s in SUITES for t in range(10) for i in range(10)]
# Set VERTEX_PROJECT to bill another Google Cloud project.
PROJECT = os.environ.get("VERTEX_PROJECT", "zinc-conduit-463111-v3")
URL = f"https://aiplatform.googleapis.com/v1/projects/{PROJECT}/locations/global/endpoints/openapi"
MODEL = "deepseek-ai/deepseek-v4.1-flash-maas"
SETTINGS = {
    "main.use_guidance": True, "main.use_vlm_stage_recognition": True,
    "main.sample_batch_size": 10 if DINO3 else 4, "main.guide_scale": 80.0,
    "policy.type": "pi05", "policy.pi05.pretrained_path": "lerobot/pi05_libero_finetuned_v044",
    "policy.pi05.action_chunk_horizon": 10, "policy.pi05.num_inference_steps": 10,
    "backend.libero.auto_apply_perturbations": False,
    "perception.keypoint_detector.feature_extractor": "dinov3_vitb16" if DINO3 else "dinov2_vits14",
    "perception.gemini.provider": "openai",
}
if BEST10:
    SETTINGS.update({"main.use_fkd": False, "main.best_of_n": True,
                     "main.use_diversity": True, "main.start_ratio": 0.8})
if CORRECTED:
    SETTINGS.update({
        "main.use_fkd": True, "main.start_ratio": 0.8,
        "main.fkd.resample_frequency": 5, "main.fkd.adaptive_resampling": True,
        "main.fkd.potential_type": "max", "main.fkd.lmbda": 10.0,
    })
for component in ("vlm_agent", "gemini"):
    SETTINGS.update({f"perception.{component}.{key}": val for key, val in
                     dict(base_url=URL, model=MODEL, max_completion_tokens=8000).items()})


def credentials():
    import google.auth
    from google.auth.transport.requests import Request
    creds, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
    request = Request()
    creds.refresh(request)

    def token():
        creds.before_request(request, "POST", URL, {})
        return creds.token

    return token


def config(suite, first, folder):
    import hydra
    from omegaconf import OmegaConf
    with hydra.initialize_config_dir(config_dir=str(VLS / "configs"), version_base=None):
        cfg = hydra.compose(config_name="config", overrides=["backend=libero"])
    for key, value in SETTINGS.items():
        OmegaConf.update(cfg, key, value)
    # Historical runs never reached FKD scoring. Preserve their behavior on resume.
    cfg.main.use_fkd = CORRECTED
    if DINO3:
        OmegaConf.update(cfg, "perception.keypoint_detector.export_path",
                         str(RUNS / "dinov3-vitb16.pt"), force_add=True)
    cfg.backend.libero.suite_name = suite
    cfg.backend.libero.task_ids_filter = [first, first + 1]
    cfg.main.episode_num = 20
    cfg.main.output_dir = str(folder)
    OmegaConf.resolve(cfg)
    return cfg


def checkpoint(key):
    suite, task, seed = key
    return OUT / suite / f"task-{task}-seed-{seed}.json"


def write(path, data):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as f:
        if isinstance(data, list):
            writer = csv.DictWriter(f, fieldnames=data[0].keys())
            writer.writeheader()
            writer.writerows(data)
        else:
            json.dump(data, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def report():
    rows = [json.loads(checkpoint(k).read_text()) for k in PLAN if checkpoint(k).exists()]
    if rows:
        write(OUT / "episodes.csv", rows)
    stats = {}
    for suite in ["overall", *SUITES]:
        group = [r for r in rows if suite == "overall" or r["suite"] == suite]
        hits = sum(r["success"] for r in group)
        stats[suite] = dict(successes=hits, completed=len(group),
                            percent=round(100 * hits / len(group), 2) if group else None)
    write(OUT / "summary.json", stats)
    print(f"{len(rows)}/400 completed | {stats['overall']['successes']} successes", flush=True)


def instruction(suite, name):
    # Pre-generated task variants can retain the original filename.
    path = VLS / "third_party/libero_pro/libero/libero/bddl_files" / suite / (name + ".bddl")
    return re.search(r"\(:language\s+([^)]*)\)", path.read_text())[1].strip()


def setup():
    os.chdir(VLS)
    sys.path.insert(0, str(VLS))
    os.environ.update(MUJOCO_GL="egl", LIBERO_CONFIG_PATH=str(VLS / ".libero_config"),
                      OPENAI_API_KEY="unused", OMP_NUM_THREADS="4", HF_HUB_OFFLINE="1")


def check():
    setup()
    from main import Main
    from core.env_adapters.libero_adapter import _get_suite, get_task_init_states
    for suite in SUITES:
        bench = _get_suite(suite)
        assert len(bench.tasks) == 10
        for i, task in enumerate(bench.tasks):
            assert instruction(suite, task.name) and len(get_task_init_states(bench, i)) >= 10
            if i % 2 == 0:
                cfg = config(suite, i, OUT)
        print(suite, "10 tasks x 10 initial states")
    if BEST10:
        assert cfg.main.best_of_n and not cfg.main.use_fkd and cfg.main.use_diversity
        print(f"Best-of-10 final reward selection. Output directory {OUT}")
    if CORRECTED:
        assert cfg.main.use_fkd and cfg.main.fkd.resample_frequency == 5
        assert cfg.policy.pi05.num_inference_steps == 10 and cfg.main.start_ratio == 0.8
        print(f"FKD checks at updates 5 and 10. Output directory {OUT}")
    print("400 episodes verified. No cloud requests.")
    if DINO3:
        import numpy as np
        import torch
        from omegaconf import OmegaConf
        from core.keypoint_detector import KeypointDetector
        assert cfg.main.sample_batch_size == 10
        params = OmegaConf.to_container(cfg.perception.keypoint_detector, resolve=True)
        detector = KeypointDetector(dict(params, device="cpu"))
        with torch.inference_mode():
            features = detector._get_features_dinov3(np.zeros((224, 224, 3)), 32, 32)
        assert features.shape == (1024, 768) and torch.isfinite(features).all()
        print("DINOv3 ViT-B/16 CPU feature extraction passed.")


def prepare_guidance(runner, folder, key):
    from utils.guidance_utils import GuidanceError

    original = runner.vlm_agent.prompt_template
    try:
        for attempt in range(3):
            # Keep files from a rejected generation out of the next one.
            trial = Path(folder) / f"guidance-{attempt}"
            trial.mkdir()
            try:
                runner.perform_task_for_episode(str(trial))
                if not runner.guidance_fns.get(1):
                    raise GuidanceError("Missing stage 1 guidance")
                return True
            except GuidanceError as exc:
                reason = str(exc.__cause__ or exc).splitlines()[0][:300]
                print(f"{key} guidance attempt {attempt + 1} failed: {reason}", flush=True)
                runner.vlm_agent.prompt_template = (
                    original + "\nPrevious guidance failed validation: " + reason +
                    "\nRegenerate all stages. Stage 1 needs trajectory guidance. "
                    "Return differentiable torch tensors, never .item() or Python floats. "
                    "For a neutral stage return trajectory_3d.sum() * 0.0."
                )
        print(f"Deferring {key} after three invalid generations.", flush=True)
        return False
    finally:
        runner.vlm_agent.prompt_template = original


def worker(suite, first):
    setup()
    from main import Main
    from openai import OpenAI
    client = OpenAI(api_key=credentials(), base_url=URL, timeout=150, max_retries=2)
    with tempfile.TemporaryDirectory(dir=OUT) as work:
        runner = Main(config(suite, first, work))
        runner.vlm_agent.client = runner.gemini_stage_recognizer.client = client
        assert runner.policy._action_chunk_horizon == runner.policy._inference_steps == 10
        adapter = runner.adapter
        for idx, env in enumerate(adapter._env):
            env.task_description = instruction(suite, env.task)
            task = first + idx
            for seed in range(10):
                dest = checkpoint((suite, task, seed))
                if dest.exists():
                    continue
                start = time.monotonic()
                print(f"{suite} task {task} seed {seed}", flush=True)
                runner.success_count = 0
                runner.policy.reset()
                runner.video_recorder.clear()
                # reset increments this index and chooses the matching initial state.
                adapter.current_task_idx = idx
                adapter.current_episode_idx = seed - 1
                adapter.reset(seed=seed)
                assert adapter.current_task_idx == idx and env._init_state_id == seed
                assert env.task_id == task and env._init_states is not None
                scale = adapter.get_task_info().get("recommended_guide_scale")
                runner.current_guide_scale = 80.0 if scale is None else scale
                with tempfile.TemporaryDirectory(dir=work) as folder:
                    if not prepare_guidance(runner, folder, (suite, task, seed)):
                        continue
                    runner._run_episode(seed, folder)
                    row = dict(suite=suite, task=task, seed=seed, name=env.task,
                               instruction=env.task_description, success=bool(runner.success_count),
                               steps=adapter.episode_step, seconds=round(time.monotonic()-start, 2))
                    write(dest, row)
                    print(row, flush=True)
                    report()


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = OUT / "settings.json"
        if manifest.exists() and json.loads(manifest.read_text()) != SETTINGS:
            raise SystemExit("Settings differ from existing run. Choose another output directory.")
        write(manifest, SETTINGS)
        report()
        # Retry unscored slots after all other tasks have run.
        for sweep in range(2):
            if sweep:
                print("Retrying deferred episodes.", flush=True)
            for suite in SUITES:
                (OUT / suite).mkdir(exist_ok=True)
                for first in range(0, 10, 2):
                    keys = [k for k in PLAN if k[0] == suite and k[1] in (first, first+1)]
                    failures = 0
                    while pending := [k for k in keys if not checkpoint(k).exists()]:
                        result = subprocess.run([sys.executable, "-u", __file__, *VARIANT, "--worker", suite, str(first)],
                                                pass_fds=(lock.fileno(),))
                        if result.returncode == 0 or all(checkpoint(k).exists() for k in pending):
                            break
                        failures = 1 if any(checkpoint(k).exists() for k in pending) else failures + 1
                        if failures >= 3:
                            raise SystemExit(f"Stopped after three attempts at {pending[0]}. Relaunch to resume.")
                        print(f"Worker exited {result.returncode}. Retrying in 30s.")
                        time.sleep(30)
            remaining = [k for k in PLAN if not checkpoint(k).exists()]
            if not remaining:
                break
        report()
        if remaining:
            raise SystemExit(f"Incomplete run. Relaunch to retry {len(remaining)} episodes: {remaining}")


if __name__ == "__main__":
    if sys.argv[1:] == ["--auth"]:
        try:
            credentials()
        except Exception as exc:
            sys.exit(f"Google credentials unavailable ({type(exc).__name__})")
    elif sys.argv[1:] == ["--check"]:
        check()
    elif sys.argv[1:2] == ["--worker"]:
        worker(sys.argv[2], int(sys.argv[3]))
    elif len(sys.argv) == 1:
        run()
    else:
        sys.exit("Unexpected VLS arguments")
