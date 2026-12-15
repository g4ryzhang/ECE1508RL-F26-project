"""Force airline A to the Nash fare for one day (day 1
or day 15), then let both policies continue, to check whether any punishment
follows a one-off price cut. E1, PPO and DQN only.

    python -m airline_rl_env.collusion_analysis.forced_deviation --algorithm ppo --seed 0
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "airline_rl_env"))
RESULTS = ROOT / "output" / "collusion_analysis" / "results_cap200"

from airline_env import AirlineEnv, Market  # noqa: E402
from collusion_analysis.evaluate import load_greedy_policy, EVAL_SEED_OFFSET  # noqa: E402

FARES = list(AirlineEnv.fares)
HORIZON = AirlineEnv.horizon


def run_episode(policy_a, policy_b, capacity, seed, deviation_day_idx=None, forced_action=None):
    env = AirlineEnv("E1", Market(capacity=capacity))
    obs, info = env.reset(seed=seed)
    day = 0
    fare_a, fare_b = [], []
    while True:
        active_a, active_b = info["active"]
        a = policy_a(obs[0]) if active_a else 0
        b = policy_b(obs[1]) if active_b else 0
        if deviation_day_idx is not None and day == deviation_day_idx and active_a:
            a = forced_action
        obs, rewards, terminated, truncated, info = env.step(a, b)
        fare_a.append(FARES[a] if active_a else None)
        fare_b.append(FARES[b] if active_b else None)
        day += 1
        if terminated or truncated:
            break
    env.close()
    return fare_a, fare_b, info["revenue"]


def forced_deviation_study(checkpoint_a, checkpoint_b, capacity, nash_action, episodes=200,
                           seed_start=EVAL_SEED_OFFSET):
    policy_a, _ = load_greedy_policy(checkpoint_a)
    policy_b, _ = load_greedy_policy(checkpoint_b)
    out = {}
    for day_label, day_idx in (("day1", 0), ("day15", 14)):
        rev_a_dev, rev_b_dev, rev_a_base, rev_b_base = [], [], [], []
        fare_b_near_dev, fare_b_near_base = [], []  # B's fare path for 3 days after the deviation
        for e in range(episodes):
            seed = seed_start + e
            fa_d, fb_d, rev_d = run_episode(policy_a, policy_b, capacity, seed,
                                            deviation_day_idx=day_idx, forced_action=nash_action)
            fa_b, fb_b, rev_b_ = run_episode(policy_a, policy_b, capacity, seed)
            rev_a_dev.append(rev_d[0]); rev_b_dev.append(rev_d[1])
            rev_a_base.append(rev_b_[0]); rev_b_base.append(rev_b_[1])
            window = slice(day_idx, min(day_idx + 3, HORIZON))
            fare_b_near_dev.append([f for f in fb_d[window] if f is not None])
            fare_b_near_base.append([f for f in fb_b[window] if f is not None])
        out[day_label] = dict(
            revenue_a_deviated=float(np.mean(rev_a_dev)), revenue_a_baseline=float(np.mean(rev_a_base)),
            revenue_b_deviated=float(np.mean(rev_b_dev)), revenue_b_baseline=float(np.mean(rev_b_base)),
            revenue_a_pct_change=float((np.mean(rev_a_dev) - np.mean(rev_a_base)) / np.mean(rev_a_base) * 100),
            revenue_b_pct_change=float((np.mean(rev_b_dev) - np.mean(rev_b_base)) / np.mean(rev_b_base) * 100),
            mean_fare_b_near_deviation=float(np.mean([np.mean(x) for x in fare_b_near_dev if x])),
            mean_fare_b_near_baseline=float(np.mean([np.mean(x) for x in fare_b_near_base if x])),
            episodes=episodes,
        )
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--algorithm", required=True, choices=["ppo", "dqn"])
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--capacity", type=int, default=200)
    args = p.parse_args()

    global RESULTS
    RESULTS = ROOT / "output" / "collusion_analysis" / f"results_cap{args.capacity}"

    bench = json.loads((RESULTS / "benchmarks.json").read_text())["E1"]
    nash_action = bench["nash_main"]["action_a"]

    root = ROOT / "airline_rl_env"
    ckpt_dir = "fare_wars" if args.capacity == 200 else f"fare_wars_cap{args.capacity}"
    if args.algorithm == "ppo":
        ckpt_a = root / "ppo/checkpoints" / ckpt_dir / f"E1_seed{args.seed}_A.pt"
        ckpt_b = root / "ppo/checkpoints" / ckpt_dir / f"E1_seed{args.seed}_B.pt"
    else:
        ckpt_a = root / "DQN/checkpoints" / ckpt_dir / f"E1_seed{args.seed}" / "agent_a_final.pt"
        ckpt_b = root / "DQN/checkpoints" / ckpt_dir / f"E1_seed{args.seed}" / "agent_b_final.pt"

    result = forced_deviation_study(ckpt_a, ckpt_b, args.capacity, nash_action)
    result["algorithm"] = args.algorithm
    result["seed"] = args.seed
    result["nash_action"] = nash_action
    result["nash_fare"] = FARES[nash_action]

    out_path = RESULTS / "forced_deviation.json"
    all_results = json.loads(out_path.read_text()) if out_path.exists() else []
    all_results = [r for r in all_results if not (r["algorithm"] == args.algorithm and r["seed"] == args.seed)]
    all_results.append(result)
    out_path.write_text(json.dumps(all_results, indent=2, default=float))
    print(json.dumps(result, indent=2, default=float))


if __name__ == "__main__":
    main()
