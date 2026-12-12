"""Matched-seed evaluation for ANY combination of policies -- fixed fare,
random, or a trained checkpoint from any algorithm (PPO today, DQN once it
exists) -- on either side. Reuses airline_rl_env's own example.py helpers
(`play`, `summarize`) so the reported metrics match exactly what the
top-level README describes: revenue, revenue advantage, load factor, mean
posted fares, and mean absolute fare gap, all averaged with equal weight
per episode.

A policy argument is a comma-separated list of specs (see policy.py):
`fixed:<fare>`, `random`, or a checkpoint path. A single spec on each side
runs one detailed head-to-head match; more than one on either side runs
every combination as a summary table (an "experiment matrix", e.g. the
project's E4: PPO vs DQN vs fixed vs random, all pairs, one command).

Examples:
    # One detailed match: a PPO checkpoint (trained vs $250) against a fresh $300
    python evaluate.py checkpoints/ppo_fixed_E3_250.pt fixed:300 --experiment E3

    # Does it beat acting randomly?
    python evaluate.py checkpoints/ppo_fixed_E3_250.pt random --experiment E3

    # Full fixed-fare sweep for airline A (shorthand for every fixed fare)
    python evaluate.py checkpoints/ppo_fixed_E3_250.pt sweep --experiment E3

    # A full experiment matrix: two PPO checkpoints and a DQN checkpoint on
    # each side, vs a fixed fare and random, 4 x 4 = 16 matchups in one run
    python evaluate.py ppo_a.pt,ppo_b.pt,dqn_a.pt dqn_b.pt,fixed:250,random --experiment E3
"""
import argparse
import os
import sys

import numpy as np

_EXPERIMENTS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_EXPERIMENTS_DIR))

from airline_env import AirlineEnv, Market  # noqa: E402
from example import play, summarize  # noqa: E402

from policy import load_policy  # noqa: E402
from common import EVAL_SEED_OFFSET  # noqa: E402  (ppo/common.py; policy.py put ppo/ on sys.path above)


def run_match(experiment, spec_a, spec_b, seeds, verbose=True, capacity=100):
    """One detailed head-to-head match. `verbose=False` suppresses the
    metric-by-metric printout -- used by aggregate.py, which calls this once
    per training seed and only wants the final cross-seed summary printed.
    `capacity` must match whatever Market.capacity the checkpoints were
    trained with -- the policy's observation is normalized by capacity, so
    evaluating at a different one changes what the policy actually sees.
    """
    policy_a, name_a = load_policy(spec_a)
    policy_b, name_b = load_policy(spec_b)
    env = AirlineEnv(experiment, Market(capacity=capacity))
    runs = [summarize(play(env, policy_a, policy_b, seed)) for seed in seeds]
    if verbose:
        print(f"{experiment} | A={name_a} vs B={name_b} | {len(runs)} matched seeds "
              "(each episode equally weighted)")
        for key in runs[0]:
            values = [run[key] for run in runs]
            print(' ', key, np.round(np.mean(values, axis=0), 3))
            if key == 'revenue':
                print('  revenue SD', np.round(np.std(values, axis=0, ddof=1), 2))
    return runs


def run_matrix(experiment, specs_a, specs_b, seeds, capacity=100):
    """Every A-spec x B-spec combination, summarized as a revenue table."""
    seeds = list(seeds)
    cache = {}

    def get(spec):
        if spec not in cache:
            cache[spec] = load_policy(spec)
        return cache[spec]

    print(f"{experiment} | {len(specs_a)} x {len(specs_b)} matchups | "
          f"{len(seeds)} matched seeds each\n")
    rows = []
    for spec_a in specs_a:
        policy_a, name_a = get(spec_a)
        for spec_b in specs_b:
            policy_b, name_b = get(spec_b)
            env = AirlineEnv(experiment, Market(capacity=capacity))
            runs = [summarize(play(env, policy_a, policy_b, seed)) for seed in seeds]
            rev_a = float(np.mean([r['revenue'][0] for r in runs]))
            rev_b = float(np.mean([r['revenue'][1] for r in runs]))
            rows.append({"a": name_a, "b": name_b, "revenue_a": rev_a, "revenue_b": rev_b})
            print(f"  A={name_a:<28} vs B={name_b:<28} | revenue A={rev_a:8.1f} B={rev_b:8.1f} "
                  f"| advantage A-B={rev_a - rev_b:8.1f}")
    return rows


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("policy_a", help="comma-separated specs for airline A: 'fixed:<fare>', "
                                     "'random', or a checkpoint path")
    p.add_argument("policy_b", help="same for airline B, or 'sweep' for every fixed fare")
    p.add_argument("--experiment", choices=["E1", "E2", "E3", "E4"], default="E3")
    p.add_argument("--seeds", type=int, default=100)
    p.add_argument("--seed-offset", type=int, default=EVAL_SEED_OFFSET,
                    help="start of the held-out seed range, disjoint from training seeds")
    p.add_argument("--capacity", type=int, default=100,
                    help="must match the Market.capacity the checkpoints were trained with")
    return p.parse_args()


def main():
    args = parse_args()
    seeds = range(args.seed_offset, args.seed_offset + args.seeds)

    specs_a = args.policy_a.split(",")
    specs_b = ([f"fixed:{fare}" for fare in AirlineEnv.fares] if args.policy_b == "sweep"
               else args.policy_b.split(","))

    if len(specs_a) == 1 and len(specs_b) == 1:
        return run_match(args.experiment, specs_a[0], specs_b[0], seeds, capacity=args.capacity)
    return run_matrix(args.experiment, specs_a, specs_b, seeds, capacity=args.capacity)


if __name__ == "__main__":
    main()
