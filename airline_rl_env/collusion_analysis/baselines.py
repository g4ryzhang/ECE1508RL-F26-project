"""Non-learning baseline policy pairings (random, fixed fares, match-the-rival,
undercut-the-rival), scored with the collusion index (metrics.py) against the
Nash/Monopoly benchmarks payoff.py already wrote to results/benchmarks.json.
Run after payoff.py for the same experiment:

    python -m airline_rl_env.collusion_analysis.baselines --experiment E1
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

from airline_env import AirlineEnv, Market  # noqa: E402
from collusion_analysis.metrics import profit_gain, collusion_index  # noqa: E402

FARES = list(AirlineEnv.fares)
N_FARES = len(FARES)


def policy_random(rng):
    return lambda day, own_last_idx, rival_last_idx: int(rng.integers(N_FARES))


def policy_fixed(idx):
    return lambda day, own_last_idx, rival_last_idx: idx


def policy_match_rival(default_idx):
    def f(day, own_last_idx, rival_last_idx):
        return default_idx if rival_last_idx is None else rival_last_idx
    return f


def policy_undercut_rival(default_idx):
    def f(day, own_last_idx, rival_last_idx):
        return default_idx if rival_last_idx is None else max(0, rival_last_idx - 1)
    return f


def play_policy_pair(experiment, capacity, policy_a, policy_b, episodes, seed_start=0):
    """`last_a`/`last_b` (the rival-reacting policies' view of "the rival's
    posted fare") and the mean-fare accumulators only update on days an
    airline was actually active -- once sold out, its policy is never called
    (matches evaluate.py's evaluate_pair convention) and its last real fare
    stays frozen rather than being overwritten by a meaningless action."""
    env = AirlineEnv(experiment, Market(capacity=capacity))
    revs_a, revs_b, fares_a, fares_b = [], [], [], []
    for e in range(episodes):
        obs, info = env.reset(seed=seed_start + e)
        last_a = last_b = None
        day = 0
        day_fares_a, day_fares_b = [], []
        while True:
            active_a, active_b = info["active"]
            a = policy_a(day, last_a, last_b) if active_a else 0
            b = policy_b(day, last_b, last_a) if active_b else 0
            obs, rewards, terminated, truncated, info = env.step(a, b)
            if active_a:
                day_fares_a.append(a)
                last_a = a
            if active_b:
                day_fares_b.append(b)
                last_b = b
            day += 1
            if terminated or truncated:
                break
        revs_a.append(info["revenue"][0])
        revs_b.append(info["revenue"][1])
        fares_a.append(float(np.mean([FARES[i] for i in day_fares_a])) if day_fares_a else float("nan"))
        fares_b.append(float(np.mean([FARES[i] for i in day_fares_b])) if day_fares_b else float("nan"))
    env.close()
    return dict(
        revenue_a_mean=float(np.mean(revs_a)), revenue_b_mean=float(np.mean(revs_b)),
        revenue_a_se=float(np.std(revs_a, ddof=1) / np.sqrt(episodes)) if episodes > 1 else 0.0,
        revenue_b_se=float(np.std(revs_b, ddof=1) / np.sqrt(episodes)) if episodes > 1 else 0.0,
        mean_fare_a=float(np.mean(fares_a)), mean_fare_b=float(np.mean(fares_b)),
        episodes=episodes,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--experiment", choices=["E1", "E2", "E3"], required=True)
    p.add_argument("--capacity", type=int, default=200)
    p.add_argument("--episodes", type=int, default=None, help="default: 1 for E1, 500 for E2/E3")
    args = p.parse_args()
    episodes = args.episodes or (1 if args.experiment == "E1" else 500)

    global RESULTS
    RESULTS = ROOT / "output" / "collusion_analysis" / f"results_cap{args.capacity}"

    bench_path = RESULTS / "benchmarks.json"
    bench = json.loads(bench_path.read_text())[args.experiment]
    nash_idx = bench["nash_main"]["action_a"] if bench.get("nash_main") else None
    mono_idx = bench["monopoly_symmetric"]["action_a"]
    mid_idx = round((nash_idx + mono_idx) / 2) if nash_idx is not None else mono_idx
    r_n, r_m = bench.get("R_N"), bench.get("R_M")

    rng = np.random.default_rng(0)
    pairings = {
        "random_vs_random": (policy_random(rng), policy_random(rng)),
        f"fixed_nash_${FARES[nash_idx]}" if nash_idx is not None else "fixed_nash_undefined":
            (policy_fixed(nash_idx), policy_fixed(nash_idx)) if nash_idx is not None else None,
        f"fixed_monopoly_${FARES[mono_idx]}": (policy_fixed(mono_idx), policy_fixed(mono_idx)),
        f"fixed_midpoint_${FARES[mid_idx]}": (policy_fixed(mid_idx), policy_fixed(mid_idx)),
        "match_the_rival": (policy_match_rival(mid_idx), policy_match_rival(mid_idx)),
        "undercut_the_rival": (policy_undercut_rival(mid_idx), policy_undercut_rival(mid_idx)),
    }
    pairings = {k: v for k, v in pairings.items() if v is not None}

    rows = []
    for name, (pol_a, pol_b) in pairings.items():
        # random_vs_random is the one pairing whose policy itself draws random
        # actions each day -- even on E1 (deterministic demand given fixed
        # prices), the realized trajectory varies episode to episode, so 1
        # episode is not representative the way it is for every other
        # (deterministic-given-state) baseline policy here.
        pairing_episodes = max(episodes, 500) if name == "random_vs_random" else episodes
        stats = play_policy_pair(args.experiment, args.capacity, pol_a, pol_b, pairing_episodes)
        row = dict(experiment=args.experiment, pairing=name, **stats)
        if r_n is not None and r_m is not None:
            g1 = profit_gain(stats["revenue_a_mean"], r_n, r_m)
            g2 = profit_gain(stats["revenue_b_mean"], r_n, r_m)
            row["gain_a"] = g1
            row["gain_b"] = g2
            row["collusion_index"] = collusion_index(g1, g2)
        else:
            row["gain_a"] = row["gain_b"] = row["collusion_index"] = None
        rows.append(row)

    df = pd.DataFrame(rows)
    out_path = RESULTS / "baselines.csv"
    if out_path.exists():
        prev = pd.read_csv(out_path)
        prev = prev[prev.experiment != args.experiment]
        df = pd.concat([prev, df], ignore_index=True)
    df.to_csv(out_path, index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
