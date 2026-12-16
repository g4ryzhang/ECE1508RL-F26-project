"""Diagnostic: day-by-day fare when EVERY PPO
checkpoint (5 seeds x {A, B} = 10 trained networks) is paired against EVERY
DQN checkpoint (5 seeds x {A, B} = 10 trained networks) -- 100 PPO-vs-DQN
matchups, PPO always in role A and DQN always in role B (consistent with
cross_play.py's existing "ppo_vs_dqn" ordering). Extends that module's
aggregate-revenue cross-play finding (DQN beats PPO decisively) to show WHERE
in the 30-day episode the gap actually opens up.

Mean/SD across the 100 matchups mixes three sources of variation (which PPO
seed/role, which DQN seed/role, residual eval noise) into one band -- a
descriptive summary, not a clean statistical error bar like the self-play
day-path figures' seed-only SD.

    python -m airline_rl_env.collusion_analysis.cross_play_fare_by_day --experiment E1 --capacity 200
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "airline_rl_env"))
RESULTS = ROOT / "output" / "collusion_analysis" / "results_cap200"

from collusion_analysis.evaluate import evaluate_pair, load_greedy_policy  # noqa: E402

SEEDS = [0, 1, 2, 3, 4]


def ppo_checkpoints(root, experiment, capacity):
    base = root / "ppo/checkpoints" / ("fare_wars" if capacity == 200 else f"fare_wars_cap{capacity}")
    out = []
    for s in SEEDS:
        for role in ("A", "B"):
            out.append((f"ppo_seed{s}_{role}", base / f"{experiment}_seed{s}_{role}.pt"))
    return out


def dqn_checkpoints(root, experiment, capacity):
    base = root / "DQN/checkpoints" / ("fare_wars" if capacity == 200 else f"fare_wars_cap{capacity}")
    out = []
    for s in SEEDS:
        for role, fname in (("A", "agent_a_final.pt"), ("B", "agent_b_final.pt")):
            out.append((f"dqn_seed{s}_{role}", base / f"{experiment}_seed{s}" / fname))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--experiment", required=True, choices=["E1", "E2", "E3"])
    p.add_argument("--capacity", type=int, default=200)
    p.add_argument("--episodes", type=int, default=None, help="default: 1 for E1, 200 otherwise")
    p.add_argument("--results-dir", default=None,
                    help="default: output/collusion_analysis/results_cap<capacity>")
    args = p.parse_args()
    episodes = args.episodes or (1 if args.experiment == "E1" else 200)
    root = ROOT / "airline_rl_env"
    results_dir = Path(args.results_dir) if args.results_dir else (
        ROOT / "output" / "collusion_analysis" / f"results_cap{args.capacity}")

    ppo_cks = ppo_checkpoints(root, args.experiment, args.capacity)
    dqn_cks = dqn_checkpoints(root, args.experiment, args.capacity)
    missing = [p for _, p in ppo_cks + dqn_cks if not p.exists()]
    if missing:
        raise SystemExit(f"missing checkpoints: {missing[:5]}{'...' if len(missing) > 5 else ''}")

    ppo_curves, dqn_curves, pair_labels = [], [], []
    ppo_remaining, dqn_remaining = [], []
    for ppo_name, ppo_path in ppo_cks:
        policy_ppo, _ = load_greedy_policy(ppo_path)
        for dqn_name, dqn_path in dqn_cks:
            policy_dqn, _ = load_greedy_policy(dqn_path)
            out = evaluate_pair(policy_ppo, policy_dqn, args.experiment, args.capacity, episodes)
            ppo_curves.append(np.nanmean(out["fare_a"], axis=0).tolist())
            dqn_curves.append(np.nanmean(out["fare_b"], axis=0).tolist())
            ppo_remaining.append(np.nanmean(out["remaining_a"], axis=0).tolist())
            dqn_remaining.append(np.nanmean(out["remaining_b"], axis=0).tolist())
            pair_labels.append(f"{ppo_name}_vs_{dqn_name}")
        print(f"  done: {ppo_name} vs all 10 DQN checkpoints", flush=True)

    out_path = results_dir / "day_paths" / f"{args.experiment}_cross_ppo_vs_dqn.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(dict(
        experiment=args.experiment, capacity=args.capacity, episodes=episodes,
        pair_labels=pair_labels, ppo_curves=ppo_curves, dqn_curves=dqn_curves,
        ppo_remaining=ppo_remaining, dqn_remaining=dqn_remaining,
    )))
    print(f"wrote {out_path} ({len(pair_labels)} pairings)")


if __name__ == "__main__":
    main()
