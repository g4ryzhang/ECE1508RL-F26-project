"""E3-only: business-seat-share per airline.

airline_env.py's own `_sample_sales` returns only the market-wide leisure-arrival
*count* for the day, not which airline each leisure/business customer bought
from -- so the split isn't recoverable from the frozen environment's return
values. This module does NOT edit airline_env.py; it's a standalone, exact
line-for-line replica of `_sample_sales`'s formula (same Poisson arrival draw,
same per-customer leisure/business type draw, same Gumbel-shock MNL choice),
with one addition: it also records each sale's customer type. Given the same
seed and the same two policies, it reproduces bit-identical sales/revenue to
the real environment -- this is an exact re-derivation of a quantity the real
sim computes internally and discards, not an estimate.

    python -m airline_rl_env.collusion_analysis.shadow_e3 --checkpoint-a ... --checkpoint-b ...
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "airline_rl_env"))
RESULTS = ROOT / "output" / "collusion_analysis" / "results_cap200"

from airline_env import AirlineEnv, Market  # noqa: E402
from collusion_analysis.evaluate import load_greedy_policy  # noqa: E402

FARES = list(AirlineEnv.fares)
HORIZON = AirlineEnv.horizon


def _shadow_sample_sales(rng, market, day, remaining, prices):
    """Exact copy of AirlineEnv._sample_sales for experiment E3, plus per-airline
    business/leisure sale counts as a second return value."""
    n = int(rng.poisson(market.arrivals))
    leisure = rng.random(n) < market.leisure_shares[day // 10]
    v, scale = np.where(leisure[:, None], market.leisure, market.business).T
    v, scale = v[:, None], scale[:, None]
    scores = rng.gumbel(size=(n, 3))
    scores[:, :2] += (v - prices) / scale
    left = remaining.copy()
    business_sales = np.zeros(2)
    leisure_sales = np.zeros(2)
    for i, row in enumerate(scores):
        if left[0] == 0:
            row[0] = -np.inf
        if left[1] == 0:
            row[1] = -np.inf
        choice = row.argmax()
        if choice < 2:
            left[choice] -= 1
            if leisure[i]:
                leisure_sales[choice] += 1
            else:
                business_sales[choice] += 1
    return remaining - left, business_sales, leisure_sales


def shadow_episode(policy_a, policy_b, market, seed):
    """Reproduces one E3 episode (bit-identical to AirlineEnv given the same seed
    and policies), tracking each airline's business vs. leisure seat counts."""
    rng = np.random.default_rng(seed)
    remaining = np.full(2, market.capacity, dtype=float)
    last = np.zeros(2)
    business_sold = np.zeros(2)
    leisure_sold = np.zeros(2)
    day_fare_idx = [None, None]
    day = 0
    while True:
        obs_a = np.array([day / HORIZON, remaining[0] / market.capacity, remaining[1] / market.capacity,
                          last[0] / FARES[-1], last[1] / FARES[-1]], dtype=np.float32)
        obs_b = np.array([day / HORIZON, remaining[1] / market.capacity, remaining[0] / market.capacity,
                          last[1] / FARES[-1], last[0] / FARES[-1]], dtype=np.float32)
        active = remaining > 0
        a = policy_a(obs_a) if active[0] else 0
        b = policy_b(obs_b) if active[1] else 0
        prices = np.array([FARES[a], FARES[b]], dtype=float)
        sales, biz, lei = _shadow_sample_sales(rng, market, day, remaining, prices)
        business_sold += biz
        leisure_sold += lei
        remaining = remaining - sales
        last = np.where(active, prices, 0.0)
        day += 1
        if day == HORIZON or not remaining.any():
            break
    return business_sold, leisure_sold


def business_seat_share(checkpoint_a, checkpoint_b, capacity, episodes=200, seed_start=20_000):
    policy_a, _ = load_greedy_policy(checkpoint_a)
    policy_b, _ = load_greedy_policy(checkpoint_b)
    market = Market(capacity=capacity)
    biz_a, biz_b, total_a, total_b = 0.0, 0.0, 0.0, 0.0
    for e in range(episodes):
        biz, lei = shadow_episode(policy_a, policy_b, market, seed_start + e)
        biz_a += biz[0]; biz_b += biz[1]
        total_a += biz[0] + lei[0]; total_b += biz[1] + lei[1]
    return dict(
        business_seat_share_a=float(biz_a / total_a) if total_a else None,
        business_seat_share_b=float(biz_b / total_b) if total_b else None,
        episodes=episodes,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint-a", required=True)
    p.add_argument("--checkpoint-b", required=True)
    p.add_argument("--capacity", type=int, default=200)
    p.add_argument("--algorithm", required=True)
    p.add_argument("--seed", type=int, required=True)
    args = p.parse_args()

    global RESULTS
    RESULTS = ROOT / "output" / "collusion_analysis" / f"results_cap{args.capacity}"

    out = business_seat_share(args.checkpoint_a, args.checkpoint_b, args.capacity)
    print(json.dumps(out, indent=2))

    # Merge into summary.csv's matching (greedy) row if present.
    import pandas as pd
    summary_path = RESULTS / "summary.csv"
    if summary_path.exists():
        df = pd.read_csv(summary_path)
        mask = (df.experiment == "E3") & (df.algorithm == args.algorithm) & \
               (df.seed == args.seed) & (df.sampled_actions == False)  # noqa: E712
        if mask.any():
            df.loc[mask, "business_seat_share_a"] = out["business_seat_share_a"]
            df.loc[mask, "business_seat_share_b"] = out["business_seat_share_b"]
            df.to_csv(summary_path, index=False)
            print("merged into results/summary.csv")


if __name__ == "__main__":
    main()
