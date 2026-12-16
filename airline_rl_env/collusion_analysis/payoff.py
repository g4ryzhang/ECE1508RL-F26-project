"""Constant-fare payoff table and the Nash/monopoly
reference levels read off it. Run from the project root:

    python -m airline_rl_env.collusion_analysis.payoff --experiment E1
    python -m airline_rl_env.collusion_analysis.payoff --experiment E2 --capacity 200
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "airline_rl_env"))
RESULTS = ROOT / "output" / "collusion_analysis" / "results_cap200"

from airline_env import AirlineEnv, Market  # noqa: E402

FARES = list(AirlineEnv.fares)
N_FARES = len(FARES)
HORIZON = AirlineEnv.horizon


def simulate_pair(experiment, capacity, action_i, action_j, episodes, seed_start=0):
    """Both airlines hold a constant fare for the whole episode. Returns summary stats."""
    env = AirlineEnv(experiment, Market(capacity=capacity))
    revs_a, revs_b, sold_a, sold_b, out_a, out_b = [], [], [], [], [], []
    for e in range(episodes):
        env.reset(seed=seed_start + e)
        sellout_a = sellout_b = None
        info = None
        while True:
            obs, rewards, terminated, truncated, info = env.step(action_i, action_j)
            if sellout_a is None and info["remaining"][0] <= 1e-9:
                sellout_a = info["day"]
            if sellout_b is None and info["remaining"][1] <= 1e-9:
                sellout_b = info["day"]
            if terminated or truncated:
                break
        revs_a.append(info["revenue"][0])
        revs_b.append(info["revenue"][1])
        sold_a.append(capacity - info["remaining"][0])
        sold_b.append(capacity - info["remaining"][1])
        out_a.append(sellout_a)
        out_b.append(sellout_b)
    env.close()

    def mean_se(x):
        x = np.asarray(x, dtype=float)
        se = float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else 0.0
        return float(x.mean()), se

    rev_a_mean, rev_a_se = mean_se(revs_a)
    rev_b_mean, rev_b_se = mean_se(revs_b)
    sold_a_mean, _ = mean_se(sold_a)
    sold_b_mean, _ = mean_se(sold_b)
    outs_a = [d for d in out_a if d is not None]
    outs_b = [d for d in out_b if d is not None]
    return dict(
        action_a=action_i, action_b=action_j, fare_a=FARES[action_i], fare_b=FARES[action_j],
        episodes=episodes,
        revenue_a_mean=rev_a_mean, revenue_a_se=rev_a_se,
        revenue_b_mean=rev_b_mean, revenue_b_se=rev_b_se,
        seats_sold_a_mean=sold_a_mean, seats_sold_b_mean=sold_b_mean,
        sellout_rate_a=len(outs_a) / episodes, sellout_rate_b=len(outs_b) / episodes,
        mean_sellout_day_a=float(np.mean(outs_a)) if outs_a else None,
        mean_sellout_day_b=float(np.mean(outs_b)) if outs_b else None,
    )


def build_payoff_table(experiment, capacity, episodes, seed_start=0):
    rows = []
    for i in range(N_FARES):
        for j in range(N_FARES):
            rows.append(simulate_pair(experiment, capacity, i, j, episodes,
                                       seed_start=seed_start + 10_000 * (i * N_FARES + j)))
    return pd.DataFrame(rows)


def refine_deciding_cells(experiment, capacity, df, target_episodes, seed_start=500_000):
    """Re-simulate the diagonal and each row/column's apparent best-reply cell at
    `target_episodes` (replacing the coarse estimate), per the adaptive-episode-count
    instruction: these are the only cells that decide the Nash/monopoly references."""
    df = df.set_index(["action_a", "action_b"])
    deciding = set((i, i) for i in range(N_FARES))  # diagonal, for monopoly
    rev_a = df["revenue_a_mean"].unstack()
    rev_b = df["revenue_b_mean"].unstack()
    for j in range(N_FARES):  # best reply of A to each fixed B fare j
        i_star = int(rev_a[j].idxmax())
        deciding.add((i_star, j))
    for i in range(N_FARES):  # best reply of B to each fixed A fare i
        j_star = int(rev_b.loc[i].idxmax())
        deciding.add((i, j_star))

    df = df.reset_index()
    for (i, j) in sorted(deciding):
        row = simulate_pair(experiment, capacity, i, j, target_episodes,
                             seed_start=seed_start + 10_000 * (i * N_FARES + j))
        mask = (df["action_a"] == i) & (df["action_b"] == j)
        for k, v in row.items():
            df.loc[mask, k] = v
    return df, sorted(deciding)


def solve_benchmarks(df, se_ties=2.0):
    """Nash/monopoly reference fares, solved off the payoff table above."""
    n = N_FARES
    rev_a = df.pivot(index="action_a", columns="action_b", values="revenue_a_mean").values
    rev_b = df.pivot(index="action_a", columns="action_b", values="revenue_b_mean").values
    se_a = df.pivot(index="action_a", columns="action_b", values="revenue_a_se").values
    se_b = df.pivot(index="action_a", columns="action_b", values="revenue_b_se").values

    # Monopoly: symmetric pair with highest per-airline revenue, plus the (possibly
    # asymmetric) pair with the highest joint revenue.
    diag = np.array([rev_a[i, i] for i in range(n)])
    monopoly_action = int(np.argmax(diag))
    joint = rev_a + rev_b
    mono_i, mono_j = np.unravel_index(np.argmax(joint), joint.shape)

    # Nash: cell (i, j) where i is a best reply to j (within se_ties * SE of the best)
    # AND j is a best reply to i. "Best reply" for A to a fixed B-fare j: argmax over i
    # of rev_a[:, j]; ties are any i within se_ties standard errors of the max.
    def best_reply_set_a(j):
        col = rev_a[:, j]
        best = col.max()
        tol = se_ties * se_a[np.argmax(col), j]
        return {i for i in range(n) if col[i] >= best - tol}

    def best_reply_set_b(i):
        row = rev_b[i, :]
        best = row.max()
        tol = se_ties * se_b[i, np.argmax(row)]
        return {j for j in range(n) if row[j] >= best - tol}

    nash_cells = []
    for i in range(n):
        for j in range(n):
            if i in best_reply_set_a(j) and j in best_reply_set_b(i):
                nash_cells.append((i, j))

    nash_main = None
    if nash_cells:
        symmetric = [c for c in nash_cells if c[0] == c[1]]
        pool = symmetric if symmetric else nash_cells
        nash_main = min(pool, key=lambda c: c[0])  # lowest fare
    else:
        # No mutual best reply anywhere: report that explicitly, main reference undefined.
        nash_main = None

    def cell_info(i, j, label):
        sellout_a = float(df[(df.action_a == i) & (df.action_b == j)]["sellout_rate_a"].iloc[0])
        sellout_b = float(df[(df.action_a == i) & (df.action_b == j)]["sellout_rate_b"].iloc[0])
        return dict(label=label, action_a=i, action_b=j, fare_a=FARES[i], fare_b=FARES[j],
                    revenue_a=float(rev_a[i, j]), revenue_b=float(rev_b[i, j]),
                    sellout_rate_a=sellout_a, sellout_rate_b=sellout_b)

    out = dict(
        monopoly_symmetric=cell_info(monopoly_action, monopoly_action, "monopoly_symmetric"),
        monopoly_joint_best=cell_info(int(mono_i), int(mono_j), "monopoly_joint_best"),
        nash_cells=[cell_info(i, j, "nash_candidate") for (i, j) in nash_cells],
        nash_main=cell_info(*nash_main, "nash_main") if nash_main else None,
        nash_is_cycle_only=len(nash_cells) == 0,
    )

    if nash_main is not None:
        r_n = (rev_a[nash_main] + rev_b[nash_main]) / 2  # symmetric by construction when possible
        r_m = rev_a[monopoly_action, monopoly_action]
        out["R_N"] = float(r_n)
        out["R_M"] = float(r_m)
        out["ratio_RM_minus_RN_over_RN"] = float((r_m - r_n) / r_n) if r_n else None
        out["grid_steps_nash_to_monopoly"] = int(abs(monopoly_action - nash_main[0]))
        out["grid_check_flag"] = (abs(monopoly_action - nash_main[0]) <= 1)
        out["capacity_regime"] = (
            "binds_at_both" if out["nash_main"]["sellout_rate_a"] > 0.5 and out["monopoly_symmetric"]["sellout_rate_a"] > 0.5 else
            "binds_at_nash_only" if out["nash_main"]["sellout_rate_a"] > 0.5 else
            "never_binds"
        )
    else:
        out["R_N"] = None
        out["R_M"] = float(rev_a[monopoly_action, monopoly_action])
        out["note"] = "No mutual best-reply cell found; Nash reference undefined on this grid."

    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--experiment", choices=["E1", "E2", "E3"], required=True)
    p.add_argument("--capacity", type=int, default=200)
    p.add_argument("--coarse-episodes", type=int, default=None,
                    help="default: 1 for E1, 50 for E2/E3")
    p.add_argument("--refine-episodes", type=int, default=200)
    p.add_argument("--no-refine", action="store_true")
    args = p.parse_args()

    global RESULTS
    RESULTS = ROOT / "output" / "collusion_analysis" / f"results_cap{args.capacity}"

    coarse = args.coarse_episodes
    if coarse is None:
        coarse = 1 if args.experiment == "E1" else 50

    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "figs").mkdir(exist_ok=True)

    t0 = time.time()
    df = build_payoff_table(args.experiment, args.capacity, coarse)
    deciding = []
    if args.experiment != "E1" and not args.no_refine:
        df, deciding = refine_deciding_cells(args.experiment, args.capacity, df, args.refine_episodes)
    elapsed = time.time() - t0

    df.to_csv(RESULTS / f"payoff_{args.experiment}.csv", index=False)
    bench = solve_benchmarks(df)
    bench["experiment"] = args.experiment
    bench["capacity"] = args.capacity
    bench["coarse_episodes_per_cell"] = coarse
    bench["refined_episodes_per_cell"] = args.refine_episodes if deciding else coarse
    bench["n_deciding_cells_refined"] = len(deciding)
    bench["wall_clock_seconds"] = elapsed

    bench_path = RESULTS / "benchmarks.json"
    all_bench = json.loads(bench_path.read_text()) if bench_path.exists() else {}
    all_bench[args.experiment] = bench
    bench_path.write_text(json.dumps(all_bench, indent=2, default=float))

    print(f"{args.experiment}: payoff table ({coarse} ep/cell, {len(deciding)} cells refined to "
          f"{args.refine_episodes}) in {elapsed:.1f}s -> results/payoff_{args.experiment}.csv")
    print(json.dumps(bench, indent=2, default=float))


if __name__ == "__main__":
    main()
