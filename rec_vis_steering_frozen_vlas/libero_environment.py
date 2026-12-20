"""Generate and cache LIBERO-Pro's environment-only perturbation."""

import hashlib
import io
import random
import runpy
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from liberopro.liberopro.envs.env_wrapper import ControlEnv

REPO = Path(__file__).resolve().parents[1] / "third_party/LIBERO-PRO"


def generate_states(task, seed):
    # Only physics is needed to sample placements. Skip image rendering.
    python_rng, numpy_rng = random.getstate(), np.random.get_state()
    try:
        random.seed(seed)
        np.random.seed(seed)
        env = ControlEnv(
            bddl_file_name=str(task), has_offscreen_renderer=False,
            use_camera_obs=False, hard_reset=False,
        )
        try:
            states = [env.get_sim_state()]
            for _ in range(49):
                env.env.reset()
                states.append(env.get_sim_state())
            return np.stack(states)
        finally:
            env.close()
    finally:
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)


def prepare_environment(data, suite, seed):
    base = suite.removesuffix("_env")
    sources = sorted((REPO / "liberopro/liberopro/bddl_files" / base).glob("*.bddl"))
    if len(sources) != 10:
        raise RuntimeError(f"Expected 10 original tasks in {base}, found {len(sources)}")
    # The checkout's top-level perturbation.py isn't installed by its Python package.
    tools = runpy.run_path(str(REPO / "perturbation.py"))
    config = REPO / "libero_ood/ood_environment.yaml"
    tasks = []
    for source in sources:
        parser = tools["BDDLParser"](source.read_text())
        generator = tools["EnvironmentReplacePerturbator"](parser, str(config))
        with redirect_stdout(io.StringIO()):
            content = generator.perturb(base, source.stem)
        if "LIBERO_Living_Room_Tabletop_Manipulation" not in content:
            raise ValueError(f"Environment replacement failed for {source.name}")
        key = hashlib.sha256(f"{seed}:{content}".encode()).hexdigest()[:16]
        folder = data / "generated" / suite / key
        folder.mkdir(parents=True, exist_ok=True)
        task = folder / source.name
        if not task.exists() or task.read_text() != content:
            task.write_text(content)
        state_file = task.with_suffix(".npy")
        if not state_file.exists():
            states = generate_states(task, seed)
            if not np.isfinite(states).all():
                raise ValueError(f"Invalid simulator state for {source.name}")
            with NamedTemporaryFile(dir=folder, delete=False) as tmp:
                np.save(tmp, states)
            Path(tmp.name).replace(state_file)
        tasks.append(task)
    return tasks
