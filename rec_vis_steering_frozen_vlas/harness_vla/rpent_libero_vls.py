"""Harness server whose PI05 can be steered by a VLS reward."""

import tempfile
from pathlib import Path

import torch
import numpy as np

from rec_vis_steering_frozen_vlas.harness_vla.rpent_libero import LiberoService, main
from rec_vis_steering_frozen_vlas.harness_vla.vls_steering import (
    MiniAdapter, PI05PolicySteer, load_functions_from_txt, object_positions)

PARTICLES=10
GUIDE = dict(guide_scale=80.0, start_ratio=0.8, diversity_scale=20.0,
             sigmoid_k=25.0, sigmoid_x0=0.75, use_fkd=True,
             fkd_config=dict(potential_type="max", lmbda=10.0,
                             adaptive_resampling=True, resample_frequency=5))

class SteeredLiberoService(LiberoService):
    policy_options = {"policy_class": PI05PolicySteer}
    def __init__(self, *args):
        super().__init__(*args)
        self._rpc["vla.set_steering"] = self.set_steering
        self._rpc["vla.object_positions"] = lambda: object_positions(self.env)

    def configure(self, suite, task, seed):
        self.guidance = []  # new episode: no reward, plain PI05
        return super().configure(suite, task, seed)

    def load_policy(self):
        super().load_policy()
        # Give VLS the robot adapter, the action postprocessor and the sampling settings.
        self.policy.post_init(
            adapter=MiniAdapter(self),
            postprocessor=self.post,
            sample_batch_size=PARTICLES,
            policy_config=dict(num_inference_steps=self.policy.config.num_inference_steps,
                               action_chunk_horizon=self.policy.config.n_action_steps),
        )
        
        
    def set_steering(self, code):
        """Replace the reward. Empty code turns steering off."""
        self.guidance = []       # forget the previous reward
        self.policy.reset()       # VLS normalizes rewards from a new starting value
        if not code:
            return {"functions": 0}

        # The VLS loader reads a file, so write the code to a temporary one.
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "reward.txt"
            path.write_text(code)
            functions = load_functions_from_txt(path)
        if not functions:
            raise ValueError("No reward function found")

        # Test on the real objects: a bad index must fail here, not silently later.
        points = torch.tensor(list(object_positions(self.env).values()), dtype=torch.float32)
        for function in functions:
            function(points, torch.zeros(1, 10, 3))

        self.guidance = functions
        return {"functions": len(functions)}


    @torch.no_grad()
    def predict(self, obs, options=None):
        if not self.guidance:
            return super().predict(obs, options)  # no reward: plain PI05

        # Give PI05 the same observation PARTICLES times.
        copies = {key: np.repeat(np.asarray(obs[key]), PARTICLES, axis=0)
                  for key in ("main_images", "wrist_images", "states")}
        copies["task_descriptions"] = list(obs["task_descriptions"]) * PARTICLES

        actions = self.policy.select_action(
            self.prepare(copies), generate_new_chunk=True, use_guidance=True,
            keypoints=np.array(list(object_positions(self.env).values())),
            guidance_fns=self.guidance, **GUIDE)
        # Keep the first movement. VLS has already applied the postprocessor.
        return actions[:1].float().cpu().numpy()
    
if __name__ == "__main__":
    main(SteeredLiberoService)
    