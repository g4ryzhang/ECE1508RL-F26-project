"""Load any trained policy -- fixed fare, random, or any algorithm's trained
checkpoint -- behind one interface: a plain callable `obs -> action index in
[0, 14]`. This is what lets opponent_env.py and evaluate.py treat PPO, DQN
(once it exists), fixed fares, and random policies completely
interchangeably, on either side of a match.

Checkpoint contract for anyone adding a new algorithm (e.g. DQN):
    Save your trained model as a dict with a "kind" field:
        torch.save({"kind": "dqn", "state_dict": ..., <anything else you need>}, path)
    Then add one branch to load_policy() below:
        elif kind == "dqn":
            policy = your_module.load_dqn_checkpoint(checkpoint, device)
    `load_dqn_checkpoint` (or whatever you call it) just needs to return a
    callable: given a length-5 observation, return an int fare index 0-14.
    See ppo/common.py's `load_ppo_checkpoint` for a worked example of
    exactly this shape.

Deliberately a plain if/elif dispatch rather than a plugin registry -- with
only two or three algorithms, explicit beats clever.
"""
import os
import sys

import numpy as np
import torch

_EXPERIMENTS_DIR = os.path.dirname(os.path.abspath(__file__))
_AIRLINE_RL_ENV_DIR = os.path.dirname(_EXPERIMENTS_DIR)
sys.path.insert(0, _AIRLINE_RL_ENV_DIR)
sys.path.insert(0, os.path.join(_AIRLINE_RL_ENV_DIR, "ppo"))

from airline_env import AirlineEnv  # noqa: E402
from common import load_ppo_checkpoint  # noqa: E402


def load_policy(spec, device="cpu"):
    """Resolve a policy spec to (callable, display_name).

    spec is one of:
      - "fixed:<fare>", e.g. "fixed:250" -- always posts that constant fare.
      - "random" -- uniform over the 15 fare indices, resampled every call.
      - a path to a checkpoint saved with a "kind" field (see module docstring).
    """
    if spec.startswith("fixed:"):
        fare = int(spec.split(":", 1)[1])
        action = AirlineEnv.fares.index(fare)
        return (lambda obs: action), f"fixed ${fare}"

    if spec == "random":
        rng = np.random.default_rng()
        n_actions = len(AirlineEnv.fares)
        return (lambda obs: int(rng.integers(n_actions))), "random"

    checkpoint = torch.load(spec, map_location=device)
    kind = checkpoint.get("kind")
    if kind == "ppo":
        policy = load_ppo_checkpoint(checkpoint, device)
    # elif kind == "dqn":
    #     policy = dqn.common.load_dqn_checkpoint(checkpoint, device)  # add once dqn/ exists
    else:
        raise NotImplementedError(
            f"No loader for checkpoint kind {kind!r} (from {spec}). Known kinds: 'ppo'. "
            "Add an `elif kind == \"...\":` branch here -- see this module's docstring."
        )
    return policy, os.path.basename(spec)
