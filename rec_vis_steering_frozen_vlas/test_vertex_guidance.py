"""Offline regression tests. Run with vls/.venv/bin/python test_vertex_guidance.py."""
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import run_vls_vertex as run

sys.path.insert(0, str(run.VLS))
from utils.guidance_utils import GuidanceError, load_functions_from_txt


class GuidanceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def load(self, expression):
        path = self.root / "stage2_guidance.txt"
        path.write_text(f"def reward(k, t):\n    return {expression}\n")
        return load_functions_from_txt(path)[0]

    def test_constant_and_gradient(self):
        t = torch.ones(4, 10, 3, dtype=torch.float64, requires_grad=True)
        k = torch.zeros(3, 3)
        for expression in ("0.0", "-2", "1.25"):
            reward = self.load(expression)(k, t)
            self.assertEqual(reward.dtype, t.dtype)
            self.assertEqual(reward.item(), float(expression))
            self.assertEqual(torch.autograd.grad(reward, t)[0].abs().sum(), 0)
        self.assertTrue(torch.equal(torch.autograd.grad(self.load("t.sum()")(k, t), t)[0],
                                    torch.ones_like(t)))

    def test_repair(self):
        prompts = []
        agent = SimpleNamespace(prompt_template="base")
        def generate(folder):
            prompts.append(agent.prompt_template)
            self.load("t.sum().item()" if len(prompts) == 1 else "t.sum()")
        runner = SimpleNamespace(vlm_agent=agent, perform_task_for_episode=generate,
                                 guidance_fns={1: [True]})
        self.assertTrue(run.prepare_guidance(runner, self.root, "test"))
        self.assertIn("expected torch.Tensor", prompts[1])
        self.assertEqual(agent.prompt_template, "base")

    def test_defer(self):
        agent = SimpleNamespace(prompt_template="base")
        with patch.object(run, "OUT", self.root):
            runner = SimpleNamespace(vlm_agent=agent, guidance_fns={},
                                     perform_task_for_episode=lambda folder: None)
            self.assertFalse(run.prepare_guidance(runner, self.root, "test"))
            self.assertEqual(len(list(self.root.glob("guidance-*"))), 3)
            with self.assertRaises(GuidanceError):
                self.load("None")

    def test_resume_and_final_pass(self):
        keys = [("suite", i, 0) for i in (0, 2, 4)]
        (self.root / "suite").mkdir()
        calls = []
        with patch.multiple(run, OUT=self.root, SUITES=["suite"], PLAN=keys):
            def save(key):
                run.write(run.checkpoint(key), dict(suite="suite", task=key[1], success=False))
            save(keys[0])
            def worker(args, **kwargs):
                task = int(args[-1])
                calls.append(task)
                if task == 4 or calls.count(task) == 2:
                    save(("suite", task, 0))
                return SimpleNamespace(returncode=0)
            with patch.object(run.subprocess, "run", worker):
                run.run()
                run.run()
            self.assertEqual(calls, [2, 4, 2])


if __name__ == "__main__":
    unittest.main()
