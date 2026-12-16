"""Pair agents that did not train together, to check how much of self-play
performance is a generalizable strategy vs. co-adaptation to one specific
opponent. Within-algorithm: seed i's A vs seed j's B (i != j). Cross-algorithm: PPO seed i's
A vs DQN seed j's B (one ordering; noted in run_log.md -- the reverse ordering
was not also run, to keep this P1 item cheap).

    python -m airline_rl_env.collusion_analysis.cross_play --experiment E1 --seeds 0 1 2 3 4
"""
import argparse
import json
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "airline_rl_env"))
RESULTS = ROOT / "output" / "collusion_analysis" / "results_cap200"

from airline_env import AirlineEnv, Market  # noqa: E402
from collusion_analysis.evaluate import load_greedy_policy  # noqa: E402

FARES = list(AirlineEnv.fares)


def play(checkpoint_a, checkpoint_b, experiment, capacity, episodes, seed_start=50_000):
    policy_a, _ = load_greedy_policy(checkpoint_a)
    policy_b, _ = load_greedy_policy(checkpoint_b)
    env = AirlineEnv(experiment, Market(capacity=capacity))
    rev_a, rev_b = [], []
    for e in range(episodes):
        obs, info = env.reset(seed=seed_start + e)
        while True:
            a = policy_a(obs[0]) if info["active"][0] else 0
            b = policy_b(obs[1]) if info["active"][1] else 0
            obs, rewards, terminated, truncated, info = env.step(a, b)
            if terminated or truncated:
                break
        rev_a.append(info["revenue"][0])
        rev_b.append(info["revenue"][1])
    env.close()
    return float(np.mean(rev_a)), float(np.mean(rev_b))


def checkpoint_paths(root, experiment, algorithm, seed, capacity=200):
    ckpt_dir = "fare_wars" if capacity == 200 else f"fare_wars_cap{capacity}"
    if algorithm == "ppo":
        return (root / "ppo/checkpoints" / ckpt_dir / f"{experiment}_seed{seed}_A.pt",
                root / "ppo/checkpoints" / ckpt_dir / f"{experiment}_seed{seed}_B.pt")
    return (root / "DQN/checkpoints" / ckpt_dir / f"{experiment}_seed{seed}" / "agent_a_final.pt",
            root / "DQN/checkpoints" / ckpt_dir / f"{experiment}_seed{seed}" / "agent_b_final.pt")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--experiment", required=True, choices=["E1", "E2", "E3"])
    p.add_argument("--seeds", type=int, nargs="+", required=True)
    p.add_argument("--capacity", type=int, default=200)
    p.add_argument("--episodes", type=int, default=None, help="default: 1 for E1, 50 otherwise")
    args = p.parse_args()
    episodes = args.episodes or (1 if args.experiment == "E1" else 50)
    root = ROOT / "airline_rl_env"

    global RESULTS
    RESULTS = ROOT / "output" / "collusion_analysis" / f"results_cap{args.capacity}"

    rows = []
    for algo in ("ppo", "dqn"):
        for i, j in product(args.seeds, repeat=2):
            if i == j:
                continue
            ckpt_a, _ = checkpoint_paths(root, args.experiment, algo, i, args.capacity)
            _, ckpt_b = checkpoint_paths(root, args.experiment, algo, j, args.capacity)
            if not (ckpt_a.exists() and ckpt_b.exists()):
                continue
            ra, rb = play(ckpt_a, ckpt_b, args.experiment, args.capacity, episodes)
            rows.append(dict(experiment=args.experiment, matchup=f"{algo}_cross_seed", algorithm_a=algo,
                             algorithm_b=algo, seed_a=i, seed_b=j, revenue_a=ra, revenue_b=rb))

    for i, j in product(args.seeds, repeat=2):
        ckpt_a, _ = checkpoint_paths(root, args.experiment, "ppo", i, args.capacity)
        _, ckpt_b = checkpoint_paths(root, args.experiment, "dqn", j, args.capacity)
        if not (ckpt_a.exists() and ckpt_b.exists()):
            continue
        ra, rb = play(ckpt_a, ckpt_b, args.experiment, args.capacity, episodes)
        rows.append(dict(experiment=args.experiment, matchup="ppo_vs_dqn", algorithm_a="ppo",
                         algorithm_b="dqn", seed_a=i, seed_b=j, revenue_a=ra, revenue_b=rb))

    # Reverse ordering: DQN as airline A, PPO as airline B.
    for i, j in product(args.seeds, repeat=2):
        ckpt_a, _ = checkpoint_paths(root, args.experiment, "dqn", i, args.capacity)
        _, ckpt_b = checkpoint_paths(root, args.experiment, "ppo", j, args.capacity)
        if not (ckpt_a.exists() and ckpt_b.exists()):
            continue
        ra, rb = play(ckpt_a, ckpt_b, args.experiment, args.capacity, episodes)
        rows.append(dict(experiment=args.experiment, matchup="dqn_vs_ppo", algorithm_a="dqn",
                         algorithm_b="ppo", seed_a=i, seed_b=j, revenue_a=ra, revenue_b=rb))

    df_new = pd.DataFrame(rows)
    out_path = RESULTS / "cross_play.csv"
    if out_path.exists():
        prev = pd.read_csv(out_path)
        prev = prev[prev.experiment != args.experiment]
        df_new = pd.concat([prev, df_new], ignore_index=True)
    df_new.to_csv(out_path, index=False)
    print(df_new[df_new.experiment == args.experiment].to_string(index=False))


if __name__ == "__main__":
    main()
