"""One persistent LIBERO-Pro simulator per spawned worker process."""

from functools import wraps
from time import perf_counter

import numpy as np

from liberopro.liberopro.envs import OffScreenRenderEnv


_env = None
_task = None


def close():
    global _env, _task
    if _env is not None:
        _env.close()
        _env = _task = None


def gated_camera(sensor):
    # Keep robosuite's sensor clock running. Disabling the observable resets
    # its sampling phase and changes which physics substep the camera sees.
    blank = np.zeros((256, 256, 3), dtype=np.uint8)

    @wraps(sensor)
    def read(cache):
        global _render_time
        if not _render:
            return blank
        start = perf_counter()
        image = sensor(cache)
        _render_time += perf_counter() - start
        return image

    return read


def observe(obs):
    keys = ("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos",
            "agentview_image", "robot0_eye_in_hand_image")
    return {key: obs[key] for key in keys}


def reset(task, initial, seed, settle_steps):
    global _env, _task, _render, _render_time
    if task != _task:
        close()
        _env = OffScreenRenderEnv(bddl_file_name=str(task), camera_heights=256, camera_widths=256)
        _task = task
    _render, _render_time = False, 0.0
    _env.seed(seed)
    _env.reset()
    for name in ("agentview_image", "robot0_eye_in_hand_image"):
        sensor = _env.env._observables[name]._sensor
        _env.env.modify_observable(name, "sensor", gated_camera(sensor))
    _render = settle_steps == 0
    obs = _env.set_init_state(initial)
    for i in range(settle_steps):
        if i == settle_steps - 1:
            _render = True
        obs, *_ = _env.step([0.0] * 6 + [-1.0])
    return observe(obs), _render_time


def advance(actions, last_chunk):
    global _render, _render_time
    _render, _render_time = False, 0.0
    for steps, action in enumerate(actions, 1):
        if steps == len(actions) and not last_chunk:
            _render = True
        obs, _, done, _ = _env.step(action)
        if done:
            return None, steps, bool(_env.check_success()), _render_time
    if last_chunk:
        return None, steps, bool(_env.check_success()), _render_time
    return observe(obs), steps, False, _render_time
