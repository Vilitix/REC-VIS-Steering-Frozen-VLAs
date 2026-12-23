"""Check that a reward really steers PI05. Needs a GPU, but no agent and no API key."""
import numpy as np

from components.models.openpi.client import Pi05VLAClient
from robots.libero.env_client import LiberoEnvClient
from rpent.utils.rpc import RpcError, make_rpc_client

from rec_vis_steering_frozen_vlas.harness_vla.run_rpent import (
    MAX_STEPS, SEED, SUITE, TASK, WORK, simulator_service, timestamp)

CHUNKS = 10  # number of predictions per trial
REWARD = """
def go_to_target(keypoints, trajectory_3d):
    target = torch.tensor({target})
    return -torch.norm(trajectory_3d[:, -1] - target, dim=-1).mean()
"""


def gripper(obs):
    return np.asarray(obs["states"])[:3]  # x, y, z in meters


def trial(rpc, simulator, model, code):
    """Run one trial and return the first and last gripper positions."""
    rpc.call("env.configure", (SUITE, TASK, SEED))  # same start and same noise each time
    obs, _ = simulator.reset()
    rpc.call("vla.set_steering", (code,))
    start = gripper(obs)
    for _ in range(CHUNKS):
        actions = model.predict(obs)
        obs, *_ = simulator.chunk_step(actions)
        if simulator.terminated:
            break
    return start, gripper(obs)


if __name__ == "__main__":
    output = WORK / "runs" / "check_steering" / timestamp()
    with simulator_service("mujoco", (SUITE, TASK, SEED), output, server="rpent_libero_vls") as (rpc, url):
        simulator = LiberoEnvClient(rpc, expected_meta=dict(
            suite=SUITE, task=TASK, seed=SEED, max_episode_steps=MAX_STEPS))
        model = Pi05VLAClient(make_rpc_client(url), embodiment="libero")

        start, plain = trial(rpc, simulator, model, "")
        ends = {}
        for name, shift in (("+y", 0.20), ("-y", -0.20)):
            target = (start + [0, shift, 0]).tolist()
            _, ends[name] = trial(rpc, simulator, model, REWARD.format(target=target))

        try:
            rpc.call("vla.set_steering", ("def bad(k, t):\n    return (t[:, -1] - k[25]).sum()\n",))
            refused = False
        except RpcError:
            refused = True

    print("start    ", start.round(3))
    print("no reward", plain.round(3))
    for name, end in ends.items():
        print(f"reward {name}", end.round(3))
    print("steering works:", ends["+y"][1] > plain[1] > ends["-y"][1])
    print("bad reward refused:", refused)