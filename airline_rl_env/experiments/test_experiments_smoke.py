"""Smoke tests for the cross-algorithm policy-loading/evaluation layer.

Uses a randomly-initialized (not actually trained) PPO checkpoint to
exercise the "kind": "ppo" loading path -- fast, and sufficient to check
the plumbing without depending on a real training run.

Run with: python test_experiments_smoke.py (or `python -m unittest` from this dir)
"""
import os
import shutil
import sys
import tempfile
import unittest

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "ppo"))
from common import ActorCritic  # noqa: E402  (ppo/common.py)

from aggregate import aggregate, discover_fixed_seeds, discover_selfplay_seeds  # noqa: E402
from policy import load_policy  # noqa: E402
from opponent_env import FrozenOpponentEnv  # noqa: E402
from evaluate import run_match, run_matrix  # noqa: E402


def _make_ppo_checkpoint():
    agent = ActorCritic()
    fd, path = tempfile.mkstemp(suffix=".pt")
    os.close(fd)
    torch.save({"kind": "ppo", "state_dict": agent.state_dict(), "args": {}}, path)
    return path


class LoadPolicyTests(unittest.TestCase):
    def test_fixed(self):
        policy, name = load_policy("fixed:250")
        self.assertEqual(name, "fixed $250")
        self.assertEqual(policy([0, 1, 1, 0, 0]), 6)  # AirlineEnv.fares.index(250)

    def test_random(self):
        policy, name = load_policy("random")
        self.assertEqual(name, "random")
        draws = {policy([0, 1, 1, 0, 0]) for _ in range(30)}
        self.assertTrue(all(0 <= d <= 14 for d in draws))
        self.assertGreater(len(draws), 1, "30 draws over 15 actions should not all match")

    def test_ppo_checkpoint(self):
        path = _make_ppo_checkpoint()
        try:
            policy, name = load_policy(path)
            self.assertEqual(name, os.path.basename(path))
            obs = [0.5, 0.5, 0.5, 0.2, 0.2]
            self.assertEqual(policy(obs), policy(obs), "greedy policy must be deterministic")
            self.assertTrue(0 <= policy(obs) <= 14)
        finally:
            os.remove(path)

    def test_unknown_kind_raises(self):
        fd, path = tempfile.mkstemp(suffix=".pt")
        os.close(fd)
        try:
            torch.save({"kind": "dqn"}, path)
            with self.assertRaises(NotImplementedError):
                load_policy(path)
        finally:
            os.remove(path)


class FrozenOpponentEnvTests(unittest.TestCase):
    def test_runs_episode_with_each_opponent_kind(self):
        checkpoint_path = _make_ppo_checkpoint()
        try:
            for spec in ("fixed:250", "random", checkpoint_path):
                env = FrozenOpponentEnv(spec, experiment="E1")
                obs, info = env.reset(seed=0)
                done, steps = False, 0
                while not done:
                    action = env.action_space.sample()
                    obs, reward, terminated, truncated, info = env.step(action)
                    done = terminated or truncated
                    steps += 1
                self.assertGreater(steps, 0)
                self.assertLessEqual(steps, 30)
                env.close()
        finally:
            os.remove(checkpoint_path)


class RunMatchAndMatrixTests(unittest.TestCase):
    def test_run_match(self):
        runs = run_match("E1", "fixed:250", "fixed:250", range(5))
        self.assertEqual(len(runs), 5)
        for run in runs:
            self.assertIn("revenue", run)
            self.assertAlmostEqual(run["revenue"][0], run["revenue"][1], places=3)

    def test_run_matrix(self):
        rows = run_matrix("E1", ["fixed:200", "fixed:300"], ["fixed:250"], range(3))
        self.assertEqual(len(rows), 2)
        for row in rows:
            self.assertIn("revenue_a", row)
            self.assertIn("revenue_b", row)


class AggregateSeedsTests(unittest.TestCase):
    """Covers the "across training seeds, not just eval seeds" aggregation
    layer (aggregate.py + run_seeds.py's naming convention)."""

    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp_dir)

    def _save(self, name):
        path = os.path.join(self.tmp_dir, name)
        torch.save({"kind": "ppo", "state_dict": ActorCritic().state_dict(), "args": {}}, path)
        return path

    def test_discover_fixed_seeds(self):
        for seed in (1, 2, 3):
            self._save(f"mytag_seed{seed}.pt")
        self._save("othertag_seed1.pt")  # must not be picked up
        paths = discover_fixed_seeds(self.tmp_dir, "mytag")
        self.assertEqual(len(paths), 3)

    def test_discover_fixed_seeds_missing_raises(self):
        with self.assertRaises(FileNotFoundError):
            discover_fixed_seeds(self.tmp_dir, "nope")

    def test_discover_selfplay_seeds(self):
        for seed in (1, 2):
            self._save(f"mytag_seed{seed}_A.pt")
            self._save(f"mytag_seed{seed}_B.pt")
        pairs = discover_selfplay_seeds(self.tmp_dir, "mytag")
        self.assertEqual(len(pairs), 2)
        for a_path, b_path in pairs:
            self.assertTrue(a_path.endswith("_A.pt"))
            self.assertTrue(b_path.endswith("_B.pt"))

    def test_discover_selfplay_seeds_missing_partner_raises(self):
        self._save("mytag_seed1_A.pt")  # no matching _B.pt
        with self.assertRaises(FileNotFoundError):
            discover_selfplay_seeds(self.tmp_dir, "mytag")

    def test_aggregate_across_seeds(self):
        # Three "seeds" that are really just fixed fares -- deterministic and
        # fast, but enough to exercise the aggregation math end to end.
        pairs = [("fixed:200", "fixed:250"), ("fixed:225", "fixed:250"), ("fixed:250", "fixed:250")]
        per_seed = aggregate("E1", pairs, range(5), label="test")
        self.assertEqual(len(per_seed), 3)
        revenues = sorted(s["revenue_a"] for s in per_seed)
        for actual, expected in zip(revenues, [20000.0, 22500.0, 25000.0]):
            self.assertAlmostEqual(actual, expected, places=3)


if __name__ == "__main__":
    unittest.main()
