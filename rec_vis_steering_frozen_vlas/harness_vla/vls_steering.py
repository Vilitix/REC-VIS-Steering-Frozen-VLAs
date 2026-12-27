"""Connect VLS steering to the Harness server."""

import sys
import types

from pathlib import Path

import torch


# Add the vls/ folder to the places where Python looks for imports.
VLS = Path(__file__).resolve().parents[1] / "vls"
sys.path.insert(0, str(VLS))



# We don't want CALVIN or the LIBERO of VLS: we use the simulator of the Harness server.

# Fake "core": skips core/__init__.py, which would load both simulators.
core = types.ModuleType("core")
#core.pi05_steer needs to be found 
core.__path__ = [str(VLS / "core")]
# Fake "core.env_adapters": replaces the CALVIN and LIBERO adapters. pi05_steer imports them we need to blck this 
adapters = types.ModuleType("core.env_adapters")

adapters.BaseEnvAdapter = object
# Register both
sys.modules.update({"core": core, "core.env_adapters": adapters})



from core.pi05_steer import PI05PolicySteer # PI05 plus guidance

from utils.guidance_utils import load_functions_from_txt


class MiniAdapter:
    """The only two adapter methods that PI05PolicySteer calls 
    """

    def __init__(self, service):
        # Harness server. We keep a link to it, so we always read the current robot state.
        self.service = service

    def env_postprocessor(self, transition):
        # VLS calls this on the actions, but LIBERO needs no change
        return transition

    def delta_actions_to_ee_trajectory(self, actions):
        """Convert (T, 7) actions into (T+1, 3) gripper positions, in meters."""
        # Current gripper position [x, y, z], on the same device and dtype as the actions.
        start = torch.tensor(self.service.env.env.robots[0].controller.ee_pos, device=actions.device, dtype=actions.dtype)
        deltas = actions[:, :3] * 0.01
        positions = start + torch.cumsum(deltas, dim=0)
        trajectory = torch.cat([start.unsqueeze(0), positions], dim=0)
        return trajectory
    

def object_positions(env):
    """Return {object name: [x, y, z]} for the current simulator state."""
    objects = {**env.env.objects_dict, **env.env.fixtures_dict}
    positions = {}
    for name, obj in objects.items():
        body_id = env.sim.model.body_name2id(obj.root_body)
        
        positions[name] = env.sim.data.body_xpos[body_id].tolist() # .tolist() gives plain numbers, which can be sent to the agent
    return positions