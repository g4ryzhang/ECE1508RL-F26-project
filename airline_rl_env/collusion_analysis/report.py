"""Aggregates payoff.py/baselines.py/evaluate.py's output into
slide_values.json, config_used.json, summary_by_setting.csv.

    python -m airline_rl_env.collusion_analysis.report --experiments E1 E2 E3
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "airline_rl_env"))
RESULTS = ROOT / "output" / "collusion_analysis" / "results_cap200"

DQN_HPARAMS = dict(learning_rate=1e-3, buffer_size=200_000, batch_size=64,
                    epsilon_start=1.0, epsilon_end=0.015, target_update=200)


def _agent_block(sub, experiment, algo):
    """sub: rows of summary.csv for this (experiment, algorithm), greedy rows only."""
    greedy = sub[sub.sampled_actions == False]  # noqa: E712
    if greedy.empty:
        return {}
    block = dict(
        final_fare_mean=float(greedy[["mean_fare_a", "mean_fare_b"]].values.mean()),
        final_fare_std=float(greedy[["mean_fare_a", "mean_fare_b"]].values.std()),
        lowest_fare_in_training=None,  # needs the full per-episode series; see run_log.md
        training_fraction_at_lowest=None,
        eval_revenue_mean=float(greedy[["revenue_a_mean", "revenue_b_mean"]].values.mean()),
        eval_revenue_std=float(greedy[["revenue_a_mean", "revenue_b_mean"]].values.std()),
        revenue_gap=float(greedy["revenue_gap_mean"].mean()),
        collusion_index_mean=float(greedy["collusion_index_mean"].mean()),
        collusion_index_std=float(greedy["collusion_index_mean"].std()) if len(greedy) > 1 else 0.0,
        convergence_metric_mean=float(greedy["convergence_metric"].mean())
            if "convergence_metric" in greedy and greedy["convergence_metric"].notna().any() else None,
    )
    if experiment == "E3":
        block["fare_days_1_10"] = float(greedy[["fare_days_1_10_a", "fare_days_1_10_b"]].values.mean())
        block["fare_days_21_30"] = float(greedy[["fare_days_21_30_a", "fare_days_21_30_b"]].values.mean())
        if "business_seat_share_a" in greedy and greedy["business_seat_share_a"].notna().any():
            block["business_seat_share"] = float(
                greedy[["business_seat_share_a", "business_seat_share_b"]].values.mean())
        else:
            block["business_seat_share"] = None
    return block


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--experiments", nargs="+", default=["E1", "E2", "E3"])
    p.add_argument("--capacity", type=int, default=200)
    p.add_argument("--n-seeds", type=int, default=3)
    args = p.parse_args()

    global RESULTS
    RESULTS = ROOT / "output" / "collusion_analysis" / f"results_cap{args.capacity}"

    bench = json.loads((RESULTS / "benchmarks.json").read_text())
    summary = pd.read_csv(RESULTS / "summary.csv") if (RESULTS / "summary.csv").exists() else pd.DataFrame()

    slide_values = {
        "capacity": args.capacity, "n_seeds": args.n_seeds,
        "episodes": {"ppo": 1000, "dqn": 50_000},
        "dqn": DQN_HPARAMS,
    }
    by_setting_rows = []
    for exp in args.experiments:
        b = bench.get(exp, {})
        exp_block = {
            "nash_fare": b.get("nash_main", {}).get("fare_a") if b.get("nash_main") else None,
            "monopoly_fare": b.get("monopoly_symmetric", {}).get("fare_a"),
            "nash_revenue": b.get("R_N"), "monopoly_revenue": b.get("R_M"),
            "random_revenue": None,
            "fare_steps_between_nash_and_monopoly": b.get("grid_steps_nash_to_monopoly"),
            "capacity_regime": b.get("capacity_regime"),
        }
        baselines_path = RESULTS / "baselines.csv"
        if baselines_path.exists():
            bl = pd.read_csv(baselines_path)
            row = bl[(bl.experiment == exp) & (bl.pairing == "random_vs_random")]
            if not row.empty:
                exp_block["random_revenue"] = float(row[["revenue_a_mean", "revenue_b_mean"]].values.mean())
        for algo in ("ppo", "dqn"):
            sub = summary[(summary.experiment == exp) & (summary.algorithm == algo)] if not summary.empty else pd.DataFrame()
            exp_block[algo] = _agent_block(sub, exp, algo)
            if not sub.empty:
                g = sub[sub.sampled_actions == False]  # noqa: E712
                for _, r in g.iterrows():
                    by_setting_rows.append(dict(experiment=exp, algorithm=algo, seed=r.seed,
                                                 revenue_a=r.revenue_a_mean, revenue_b=r.revenue_b_mean,
                                                 collusion_index=r.collusion_index_mean,
                                                 convergence_metric=r.get("convergence_metric")))
        slide_values[exp] = exp_block

    (RESULTS / "slide_values.json").write_text(json.dumps(slide_values, indent=2, default=float))

    if by_setting_rows:
        df = pd.DataFrame(by_setting_rows)
        agg = df.groupby(["experiment", "algorithm"]).agg(["mean", "std"])
        agg.to_csv(RESULTS / "summary_by_setting.csv")

    config = {
        "capacity": args.capacity, "n_seeds_used": args.n_seeds, "seeds": list(range(args.n_seeds)),
        "ppo": {"episodes": 1000, "learning_rate": 2.5e-4, "clip_coef": 0.2, "gae_lambda": 0.95,
                "vf_coef": 0.5, "max_grad_norm": 0.5, "update_epochs": 20, "num_minibatches": 10,
                "ent_coef_start": 0.03, "ent_coef_floor": 1e-4, "ent_coef_floor_frac": 0.75, "gamma": 1.0},
        "dqn": dict(DQN_HPARAMS, episodes=50_000, gamma=1.0),
    }
    (RESULTS / "config_used.json").write_text(json.dumps(config, indent=2))
    print(json.dumps(slide_values, indent=2, default=float))


if __name__ == "__main__":
    main()
