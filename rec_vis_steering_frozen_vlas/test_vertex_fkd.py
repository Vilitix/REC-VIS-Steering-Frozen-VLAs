"""Offline PI05 sampling tests. Run with vls/.venv/bin/python test_vertex_fkd.py."""
import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
import run_vls_vertex as run

sys.path.insert(0, str(run.VLS))
os.environ.setdefault("LIBERO_CONFIG_PATH", str(run.VLS / ".libero_config"))
os.environ.setdefault("MUJOCO_GL", "egl")
from core.pi05_steer import PI05PolicySteer, OBS_LANGUAGE_TOKENS, OBS_LANGUAGE_ATTENTION_MASK


class SamplingTests(unittest.TestCase):
    def sample(self, *, steps=10, active=True, ratio=None, gap=0.0, particles=10, best=False):
        # Distinguishable latents and zero velocities isolate the sampler from model weights.
        model = MagicMock()
        model.config.chunk_size = 50
        model.config.max_action_dim = 32
        model.sample_noise.side_effect = lambda shape, device: torch.arange(
            particles, dtype=torch.float32).reshape(-1, 1, 1).expand(shape).clone()
        mask = torch.ones(particles, 1, dtype=torch.bool)
        model.embed_prefix.return_value = (None, mask, mask)
        model.paligemma_with_expert.forward.return_value = (None, None)
        model.denoise_step.side_effect = lambda **kw: torch.zeros_like(kw["x_t"])
        batch = {OBS_LANGUAGE_TOKENS: mask, OBS_LANGUAGE_ATTENTION_MASK: mask}
        scores, events = [], []

        def trajectory(actions):
            self.assertEqual(actions.shape[-1], 7)
            return actions[:, :11, :3]

        def reward(keypoints, path):
            self.assertEqual(tuple(path.shape), (1, 10, 3))
            scores.append(model.denoise_step.call_count)
            return (path[:, -1, 0] - (particles - 1)) * gap

        def init(*args):
            fkd = PI05PolicySteer._init_fkd(policy, *args)
            if fkd is None:
                return None
            resample = fkd.resample

            def record(**kwargs):
                result = resample(**kwargs)
                step = kwargs["sampling_idx"]
                if step in fkd.resampling_interval:
                    events.append((step, fkd.last_resampled, fkd.reached_terminal))
                return result
            fkd.resample = record
            return fkd

        policy = SimpleNamespace(
            model=model, _inference_steps=steps, _original_action_dim=7, _action_chunk_horizon=10,
            _preprocess_images=lambda batch: (None, None), _sample_to_trajectory_3d=trajectory,
            _score_particles=lambda *args: PI05PolicySteer._score_particles(policy, *args),
            _init_fkd=init, _compute_diversity_gradient=lambda *a, **k: None,
            _compute_keypoint_gradient=lambda *a, **k: (None, 0))
        with torch.random.fork_rng(devices=[]), patch.object(torch, "multinomial", wraps=torch.multinomial) as draws:
            torch.manual_seed(42)
            result = PI05PolicySteer._sample_actions_guided(
                policy, batch, keypoints=[[0., 0., 0.]], guidance_fn=[reward],
                use_fkd=active, best_of_n=best, start_ratio=ratio, verbose=True,
                fkd_config=dict(resample_frequency=5, adaptive_resampling=True))
            self.assertEqual(draws.call_count, sum(event[1] for event in events))
        self.assertEqual(model.denoise_step.call_count, steps)
        self.assertEqual(scores, [steps] * particles if best else [step for step, _, _ in events for _ in range(particles)])
        return events, result[:, 0, 0]

    def test_best_of_ten(self):
        for gap, expected in [(1., 9), (-1., 0), (0., 0)]:
            events, values = self.sample(active=False, best=True, gap=gap)
            self.assertFalse(events)
            self.assertEqual(values[0].item(), expected)
        with self.assertRaises(ValueError):
            self.sample(active=True, best=True)

    def test_uniform_weights(self):
        self.assertEqual(self.sample()[0], [(5, False, False), (10, True, True)])

    def test_concentrated_weights(self):
        events, values = self.sample(gap=2.)
        self.assertEqual(events, [(5, True, False), (10, True, True)])
        self.assertEqual(values[0].item(), 9.)

    def test_final_ranking_without_intermediate_draw(self):
        events, values = self.sample(gap=.01)
        self.assertFalse(events[0][1])
        self.assertTrue(torch.all(values[:-1] >= values[1:]))

    def test_terminal_and_start_ratio(self):
        for steps in (3, 5, 7, 10):
            self.assertEqual(self.sample(steps=steps, ratio=.2)[0], [(steps, True, True)])
        self.assertEqual(self.sample(steps=7)[0], [(5, False, False), (7, True, True)])

    def test_disabled_and_single_particle(self):
        self.assertFalse(self.sample(active=False)[0])
        self.assertFalse(self.sample(particles=1)[0])


if __name__ == "__main__":
    unittest.main()
