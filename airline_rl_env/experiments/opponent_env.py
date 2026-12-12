"""Train airline A against ANY frozen policy for airline B.

Generalizes airline_env.FixedOpponentEnv (which only supports a constant
fare) to accept a fixed fare, a random policy, or a trained checkpoint of
any algorithm (PPO today, DQN once it exists) via policy.load_policy. Built
entirely on AirlineEnv's public joint API, the same way FixedOpponentEnv
itself is -- airline_env.py stays untouched.

B's policy is resolved once, at construction, and never updated: this is
for training/evaluating A against a frozen opponent, not for joint/live
training of two learners (see ppo/ppo_selfplay.py for that case, and the
"mixed self-play" note in this folder's README for the cross-algorithm
version of it, deferred until DQN exists).
"""
import os
import sys

import gymnasium as gym

_EXPERIMENTS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_EXPERIMENTS_DIR))

from airline_env import AirlineEnv, Market  # noqa: E402

from policy import load_policy  # noqa: E402


class FrozenOpponentEnv(gym.Env):
    """Standard single-agent gymnasium.Env: airline A learns, B is frozen."""

    metadata = {"render_modes": []}

    def __init__(self, opponent_spec, experiment="E3", market=Market(), device="cpu"):
        self.game = AirlineEnv(experiment, market)
        self.opponent_policy, self.opponent_name = load_policy(opponent_spec, device)
        self.action_space = self.game.action_space[0]
        self.observation_space = self.game.observation_space[0]
        self._obs_b = None
        self._info = None

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        obs, info = self.game.reset(seed=seed, options=options)
        self._obs_b, self._info = obs[1], info
        return obs[0], info

    def step(self, action):
        # Matches example.py's play(): skip calling the opponent policy once it's
        # sold out -- correctness doesn't require this (AirlineEnv accepts any
        # valid index from an inactive agent and ignores it), but it avoids a
        # wasted forward pass through a possibly-expensive trained network.
        action_b = self.opponent_policy(self._obs_b) if self._info["active"][1] else 0
        obs, rewards, terminated, truncated, info = self.game.step(action, action_b)
        self._obs_b, self._info = obs[1], info
        return obs[0], rewards[0], terminated, truncated, info

    def close(self):
        self.game.close()
