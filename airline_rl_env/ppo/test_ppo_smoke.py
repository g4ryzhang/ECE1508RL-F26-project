"""Smoke tests for the PPO implementation, plus a targeted check of the
per-agent sellout masking used by ppo_selfplay.py -- the part of the design
most likely to have a subtle bug (see ppo_selfplay.py's module docstring and
RolloutBuffer).

Run with: python test_ppo_smoke.py  (or `python -m unittest` from this dir)
"""
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from airline_env import Market  # noqa: E402
from logger.experiment_logger import records  # noqa: E402

from common import ActorCritic, compute_gae  # noqa: E402
from ppo_selfplay import RolloutBuffer, VectorAirlineEnv  # noqa: E402

PPO_DIR = os.path.dirname(os.path.abspath(__file__))


class ActorCriticTests(unittest.TestCase):
    def test_shapes(self):
        agent = ActorCritic()
        obs = torch.zeros(7, 5)
        action, logprob, entropy, value = agent.get_action_and_value(obs)
        self.assertEqual(action.shape, (7,))
        self.assertEqual(logprob.shape, (7,))
        self.assertEqual(entropy.shape, (7,))
        self.assertEqual(value.shape, (7,))
        self.assertTrue(torch.isfinite(logprob).all())


class GaeTests(unittest.TestCase):
    def test_matches_hand_computation(self):
        # Single env, 3 steps, gamma=1, lambda=0.5, terminal on the last step.
        rewards = np.array([[1.0], [2.0], [3.0]])
        values = np.array([[0.5], [0.5], [0.5]])
        dones = np.array([[0.0], [0.0], [1.0]])
        next_value = np.array([10.0])  # irrelevant: masked out by the terminal step
        advantages, returns = compute_gae(rewards, values, dones, next_value,
                                           gamma=1.0, gae_lambda=0.5)
        delta2 = 3.0 - 0.5  # terminal step: no bootstrap
        delta1 = 2.0 + 0.5 - 0.5  # bootstraps from values[2]
        delta0 = 1.0 + 0.5 - 0.5  # bootstraps from values[1]
        adv2 = delta2
        adv1 = delta1 + 0.5 * adv2
        adv0 = delta0 + 0.5 * adv1
        np.testing.assert_allclose(advantages[:, 0], [adv0, adv1, adv2])
        np.testing.assert_allclose(returns[:, 0], advantages[:, 0] + values[:, 0])


class VectorAirlineEnvTests(unittest.TestCase):
    def test_reset_and_step_shapes(self):
        env = VectorAirlineEnv(3, experiment="E2", seed=0)
        (obs_a, obs_b), infos = env.reset(seed=0)
        self.assertEqual(obs_a.shape, (3, 5))
        self.assertEqual(obs_b.shape, (3, 5))
        actions = np.zeros(3, dtype=int)
        (obs_a, obs_b), rewards, active, dones, infos = env.step(actions, actions)
        self.assertEqual(rewards.shape, (3, 2))
        self.assertEqual(active.shape, (3, 2))
        self.assertEqual(dones.shape, (3,))
        self.assertEqual(len(infos), 3)

    def test_same_step_autoreset(self):
        """Episode boundaries must not produce a dummy filler transition."""
        env = VectorAirlineEnv(1, experiment="E1", market=Market(arrivals=0), seed=0)
        env.reset(seed=0)
        for day in range(1, 30):
            _, rewards, _active, dones, _infos = env.step([0], [0])
            self.assertFalse(dones[0], f"day {day} should not be terminal yet")
        (obs_a, _obs_b), rewards, _active, dones, _infos = env.step([0], [0])
        self.assertTrue(dones[0])  # day 30: real terminal reward/flag
        np.testing.assert_allclose(rewards[0], [0.0, 0.0])
        # The very next call must already see a freshly reset episode (day 0), not a filler step.
        np.testing.assert_allclose(obs_a[0], [0, 1, 1, 0, 0])


class SelfplaySelloutMaskingTests(unittest.TestCase):
    def test_sellout_then_skip_until_episode_reset(self):
        """A posting $100 against B's constant $450 sells out its 100 seats on
        day 11 under E1's deterministic fluid demand (verified by direct
        simulation: active flips to (False, True) exactly on day 11, and B
        never sells out, so the joint episode runs the full 30 days). This
        checks the validity mask ppo_selfplay.py's RolloutBuffer derives from
        that: the sellout day itself is kept (and marked terminal for A),
        every subsequent day A stays inactive is skipped, and the mask
        reopens once the joint episode resets."""
        num_steps = 31  # > horizon, so the next episode's first day is also observed
        env = VectorAirlineEnv(1, experiment="E1", market=Market(), seed=0)
        buf_a = RolloutBuffer(num_steps, 1)
        env.reset(seed=0)

        for step in range(num_steps):
            buf_a.valid[step] = ~buf_a.prev_inactive
            _, _rewards, active, dones, _infos = env.step([0], [14])  # A posts $100, B posts $450
            buf_a.dones[step] = (~active[:, 0]) | dones
            buf_a.prev_inactive = np.where(dones, False, ~active[:, 0])

        for step in range(10):  # days 1-10: A still active, ordinary transitions
            self.assertTrue(buf_a.valid[step, 0], f"day {step + 1} should be a normal, kept transition")
            self.assertFalse(buf_a.dones[step, 0])
        self.assertTrue(buf_a.valid[10, 0], "day 11 (the sellout day itself) must be kept")
        self.assertTrue(buf_a.dones[10, 0], "day 11 must be terminal for A")
        for step in range(11, 29):  # days 12-29: skip, A already inactive
            self.assertFalse(buf_a.valid[step, 0], f"day {step + 1} must be skipped for A (still inactive)")
        # Day 30 (step index 29) ends the joint episode -> reset -> A active again on the new episode's day 1.
        self.assertTrue(buf_a.valid[30, 0], "the first day of the new episode must be valid again")
        self.assertFalse(buf_a.dones[30, 0], "a fresh episode's first day is not terminal")


def _run_script(name, extra_args):
    result = subprocess.run(
        [sys.executable, os.path.join(PPO_DIR, name)] + extra_args,
        cwd=PPO_DIR, capture_output=True, text=True, timeout=180)
    return result


class ScriptSmokeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)

    def check_logs(self, filenames):
        log_dir, = (self.folder / "logs").iterdir()
        episodes = list(records(log_dir))
        self.assertTrue(episodes)
        for row in episodes:
            actions = row["details"]["action_stats"]
            for role in ("A", "B"):
                self.assertTrue(1 <= actions[role]["count"] <= row["length"])
                self.assertTrue(0 <= actions[role]["mean"] <= 14)
                self.assertEqual(actions[role]["sd"] is None, actions[role]["count"] == 1)
            if len(filenames) == 1:  # Fixed B always posts the $250 fare, index 6.
                self.assertEqual(actions["B"]["mean"], 6)
                if actions["B"]["count"] > 1:
                    self.assertEqual(actions["B"]["sd"], 0)
        validation = list(records(log_dir, "evaluation"))
        self.assertEqual([row["eval_seed"] for row in validation], [10_000, 10_001])
        checkpoint = log_dir / "checkpoints" / f"ep_{len(episodes):06d}"
        for filename in filenames:
            self.assertEqual((checkpoint / filename).read_bytes(), (self.folder / filename).read_bytes())

    def test_ppo_fixed_runs_end_to_end(self):
        result = _run_script("ppo_fixed.py", [
            "--experiment", "E1", "--total-timesteps", "480", "--num-envs", "4",
            "--num-steps", "30", "--num-minibatches", "2", "--update-epochs", "1",
            "--eval-seeds", "2", "--log-dir", str(self.folder / "logs"),
            "--checkpoint", str(self.folder / "agent_a.pt"),
        ])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Saved checkpoint", result.stdout)
        self.assertNotIn("nan", result.stdout.lower())
        self.check_logs(["agent_a.pt"])

    def test_ppo_selfplay_runs_end_to_end(self):
        result = _run_script("ppo_selfplay.py", [
            "--experiment", "E1", "--total-timesteps", "480", "--num-envs", "4",
            "--num-steps", "30", "--num-minibatches", "2", "--update-epochs", "1",
            "--eval-seeds", "2", "--log-dir", str(self.folder / "logs"),
            "--checkpoint-a", str(self.folder / "agent_a.pt"),
            "--checkpoint-b", str(self.folder / "agent_b.pt"),
        ])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Saved checkpoints", result.stdout)
        self.assertNotIn("nan", result.stdout.lower())
        self.check_logs(["agent_a.pt", "agent_b.pt"])


if __name__ == "__main__":
    unittest.main()
