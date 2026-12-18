"""Evaluate every trained pair (200 eval episodes, no
learning). Computes per-pair summary stats plus day-by-day fare/inventory
paths, and reads the last-10%-of-training numbers from the training run's own
logged episodes. Run from the project root, after payoff.py has written
results/benchmarks.json for this experiment:

    python -m airline_rl_env.collusion_analysis.evaluate --experiment E1 --algorithm ppo \
        --checkpoint-a .../E1_seed0_A.pt --checkpoint-b .../E1_seed0_B.pt --seed 0
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "airline_rl_env"))
RESULTS = ROOT / "output" / "collusion_analysis" / "results_cap200"

from airline_env import AirlineEnv, Market  # noqa: E402
from ppo.common import ActorCritic, load_ppo_checkpoint  # noqa: E402
from DQN.dqn_agent import QNetwork  # noqa: E402
from logger.experiment_logger import records  # noqa: E402
from collusion_analysis.metrics import profit_gain, collusion_index, convergence_metric  # noqa: E402

FARES = list(AirlineEnv.fares)
N_FARES = len(FARES)
HORIZON = AirlineEnv.horizon
EVAL_SEED_OFFSET = 10_000  # disjoint from any training seed used (0-9)


def load_greedy_policy(checkpoint_path):
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if ckpt.get("kind") == "ppo":
        return load_ppo_checkpoint(ckpt), "ppo"
    if "q" in ckpt:
        # hidden_sizes pinned to (64, 64): every DQN checkpoint this pipeline evaluates was
        # trained under that uniform width. Checkpoints don't record their own architecture,
        # so QNetwork's *current* default would otherwise be used instead -- which has since
        # diverged per-experiment (see DQN/train_dqn.py's EXPERIMENT_DQN_DEFAULTS, added after
        # these checkpoints were trained) and no longer matches what's actually saved here.
        net = QNetwork(ckpt["state_dim"], len(ckpt["prices"]), hidden_sizes=(64, 64))
        net.load_state_dict(ckpt["q"])
        net.eval()
        return (lambda obs: int(net(torch.as_tensor(obs, dtype=torch.float32)).argmax().item())), "dqn"
    raise ValueError(f"Unrecognized checkpoint at {checkpoint_path}")


def load_sampled_ppo_policy(checkpoint_path):
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    assert ckpt.get("kind") == "ppo", "sampled-action evaluation is PPO-only"
    agent = ActorCritic()
    agent.load_state_dict(ckpt["state_dict"])
    agent.eval()

    def policy(obs):
        with torch.no_grad():
            t_obs = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
            action, _, _, _ = agent.get_action_and_value(t_obs)
            return int(action.item())
    return policy


def evaluate_pair(policy_a, policy_b, experiment, capacity, episodes, seed_start=EVAL_SEED_OFFSET):
    """Returns day-by-day arrays (episodes x horizon, NaN where an agent is
    inactive that day) and per-episode summaries."""
    env = AirlineEnv(experiment, Market(capacity=capacity))
    fare_a = np.full((episodes, HORIZON), np.nan)
    fare_b = np.full((episodes, HORIZON), np.nan)
    remaining_a = np.full((episodes, HORIZON), np.nan)
    remaining_b = np.full((episodes, HORIZON), np.nan)
    rev_ep_a, rev_ep_b = [], []
    sellout_a, sellout_b = [], []
    for e in range(episodes):
        obs, info = env.reset(seed=seed_start + e)
        day = 0
        so_a = so_b = None
        while True:
            active_a, active_b = info["active"]
            a = policy_a(obs[0]) if active_a else 0
            b = policy_b(obs[1]) if active_b else 0
            obs, rewards, terminated, truncated, info = env.step(a, b)
            if active_a:
                fare_a[e, day] = FARES[a]
            if active_b:
                fare_b[e, day] = FARES[b]
            remaining_a[e, day] = info["remaining"][0]
            remaining_b[e, day] = info["remaining"][1]
            if so_a is None and info["remaining"][0] <= 1e-9:
                so_a = info["day"]
            if so_b is None and info["remaining"][1] <= 1e-9:
                so_b = info["day"]
            day += 1
            if terminated or truncated:
                break
        rev_ep_a.append(info["revenue"][0])
        rev_ep_b.append(info["revenue"][1])
        sellout_a.append(so_a)
        sellout_b.append(so_b)
    env.close()
    return dict(fare_a=fare_a, fare_b=fare_b, remaining_a=remaining_a, remaining_b=remaining_b,
                revenue_a=np.array(rev_ep_a), revenue_b=np.array(rev_ep_b),
                sellout_a=sellout_a, sellout_b=sellout_b)


def training_tail_stats(run_folder, tail_frac=0.1):
    """Mean fare and mean revenue per agent over the last tail_frac of training episodes,
    read straight from the run's own logged episodes.jsonl (action_stats already recorded
    by the training script on every episode)."""
    rows = list(records(run_folder, "episodes"))
    if not rows:
        return None
    n = len(rows)
    tail = rows[int(n * (1 - tail_frac)):]
    out = {}
    for agent in ("A", "B"):
        revs = [r["returns"][agent] for r in tail]
        means = [r["details"]["action_stats"][agent]["mean"] for r in tail
                 if r["details"]["action_stats"][agent]["mean"] is not None]
        out[f"revenue_{agent}"] = float(np.mean(revs))
        out[f"fare_action_mean_{agent}"] = float(np.mean(means)) if means else None
        out[f"fare_{agent}"] = float(np.mean([FARES[round(m)] for m in means])) if means else None
    # Price gap for the convergence metric: |fare_A - fare_B| per episode, action-index units
    # converted to dollars, over the tail window.
    gaps = []
    for r in tail:
        ma = r["details"]["action_stats"]["A"]["mean"]
        mb = r["details"]["action_stats"]["B"]["mean"]
        if ma is not None and mb is not None:
            gaps.append(abs(FARES[round(ma)] - FARES[round(mb)]))
    out["price_gaps_tail"] = gaps
    out["n_training_episodes"] = n
    out["tail_n"] = len(tail)
    return out


def summarize(experiment, algorithm, seed, eval_out, bench, train_tail=None, sampled=False):
    rev_a, rev_b = eval_out["revenue_a"], eval_out["revenue_b"]
    r_n, r_m = bench.get("R_N"), bench.get("R_M")
    gain_a = [profit_gain(r, r_n, r_m) for r in rev_a] if r_n is not None else [float("nan")] * len(rev_a)
    gain_b = [profit_gain(r, r_n, r_m) for r in rev_b] if r_n is not None else [float("nan")] * len(rev_b)
    idx = [collusion_index(ga, gb) for ga, gb in zip(gain_a, gain_b)]

    fare_day_mean_a = np.nanmean(eval_out["fare_a"], axis=0)
    fare_day_sd_a = np.nanstd(eval_out["fare_a"], axis=0)
    fare_day_mean_b = np.nanmean(eval_out["fare_b"], axis=0)
    fare_day_sd_b = np.nanstd(eval_out["fare_b"], axis=0)
    inv_day_mean_a = np.nanmean(eval_out["remaining_a"], axis=0)
    inv_day_mean_b = np.nanmean(eval_out["remaining_b"], axis=0)

    out = dict(
        experiment=experiment, algorithm=algorithm, seed=seed, sampled_actions=sampled,
        n_episodes=len(rev_a),
        revenue_a_mean=float(np.mean(rev_a)), revenue_a_sd=float(np.std(rev_a, ddof=1)) if len(rev_a) > 1 else 0.0,
        revenue_b_mean=float(np.mean(rev_b)), revenue_b_sd=float(np.std(rev_b, ddof=1)) if len(rev_b) > 1 else 0.0,
        revenue_gap_mean=float(np.mean(np.array(rev_a) - np.array(rev_b))),
        mean_fare_a=float(np.nanmean(eval_out["fare_a"])), mean_fare_b=float(np.nanmean(eval_out["fare_b"])),
        gain_a_mean=float(np.nanmean(gain_a)), gain_b_mean=float(np.nanmean(gain_b)),
        collusion_index_mean=float(np.nanmean(idx)), collusion_index_sd=float(np.nanstd(idx)),
        mean_sellout_day_a=float(np.mean([d for d in eval_out["sellout_a"] if d is not None]))
            if any(d is not None for d in eval_out["sellout_a"]) else None,
        mean_sellout_day_b=float(np.mean([d for d in eval_out["sellout_b"] if d is not None]))
            if any(d is not None for d in eval_out["sellout_b"]) else None,
        sellout_rate_a=float(np.mean([d is not None for d in eval_out["sellout_a"]])),
        sellout_rate_b=float(np.mean([d is not None for d in eval_out["sellout_b"]])),
        fare_path_day_mean_a=fare_day_mean_a.tolist(), fare_path_day_sd_a=fare_day_sd_a.tolist(),
        fare_path_day_mean_b=fare_day_mean_b.tolist(), fare_path_day_sd_b=fare_day_sd_b.tolist(),
        inventory_path_day_mean_a=inv_day_mean_a.tolist(), inventory_path_day_mean_b=inv_day_mean_b.tolist(),
    )
    if train_tail is not None:
        out["train_tail_revenue_a"] = train_tail["revenue_A"]
        out["train_tail_revenue_b"] = train_tail["revenue_B"]
        out["train_tail_fare_a"] = train_tail["fare_A"]
        out["train_tail_fare_b"] = train_tail["fare_B"]
        out["n_training_episodes"] = train_tail["n_training_episodes"]
        nash_fare = bench["nash_main"]["fare_a"] if bench.get("nash_main") else None
        mono_fare = bench["monopoly_symmetric"]["fare_a"]
        out["convergence_metric"] = (
            convergence_metric(train_tail["price_gaps_tail"], mono_fare, nash_fare)
            if nash_fare is not None else None)
        out["converged_below_0_2"] = (out["convergence_metric"] is not None
                                       and out["convergence_metric"] < 0.2)
    if experiment == "E3":
        day_idx = np.arange(HORIZON)
        early = day_idx < 10
        late = day_idx >= 20
        out["fare_days_1_10_a"] = float(np.nanmean(fare_day_mean_a[early]))
        out["fare_days_1_10_b"] = float(np.nanmean(fare_day_mean_b[early]))
        out["fare_days_21_30_a"] = float(np.nanmean(fare_day_mean_a[late]))
        out["fare_days_21_30_b"] = float(np.nanmean(fare_day_mean_b[late]))
        out["business_seat_share_a"] = None  # see run_log.md: not observable without
        out["business_seat_share_b"] = None  # instrumenting the frozen airline_env.py
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--experiment", required=True, choices=["E1", "E2", "E3"])
    p.add_argument("--algorithm", required=True, choices=["ppo", "dqn"])
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--checkpoint-a", required=True)
    p.add_argument("--checkpoint-b", required=True)
    p.add_argument("--capacity", type=int, default=200)
    p.add_argument("--episodes", type=int, default=None, help="default: 1 for E1 greedy, 200 otherwise")
    p.add_argument("--training-run-folder", default=None)
    args = p.parse_args()

    global RESULTS
    RESULTS = ROOT / "output" / "collusion_analysis" / f"results_cap{args.capacity}"

    bench = json.loads((RESULTS / "benchmarks.json").read_text())[args.experiment]
    episodes = args.episodes or (1 if args.experiment == "E1" else 200)

    results_rows = []
    pol_a, kind_a = load_greedy_policy(args.checkpoint_a)
    pol_b, kind_b = load_greedy_policy(args.checkpoint_b)
    train_tail = training_tail_stats(args.training_run_folder) if args.training_run_folder else None
    greedy_out = evaluate_pair(pol_a, pol_b, args.experiment, args.capacity, episodes)
    results_rows.append(summarize(args.experiment, args.algorithm, args.seed, greedy_out, bench,
                                   train_tail=train_tail, sampled=False))

    if args.algorithm == "ppo":
        sampled_episodes = 200
        pol_a_s = load_sampled_ppo_policy(args.checkpoint_a)
        pol_b_s = load_sampled_ppo_policy(args.checkpoint_b)
        sampled_out = evaluate_pair(pol_a_s, pol_b_s, args.experiment, args.capacity, sampled_episodes)
        results_rows.append(summarize(args.experiment, args.algorithm, args.seed, sampled_out, bench,
                                       train_tail=train_tail, sampled=True))

    out_path = RESULTS / "summary.csv"
    df_new = pd.DataFrame(results_rows)
    # Day-level path arrays don't belong in a flat CSV row-per-run; keep them in a
    # companion per-run JSON and drop them from the CSV to keep it tabular.
    path_cols = [c for c in df_new.columns if c.startswith(("fare_path_", "inventory_path_"))]
    paths_dir = RESULTS / "day_paths"
    paths_dir.mkdir(exist_ok=True)
    for _, row in df_new.iterrows():
        tag = f"{row.experiment}_{row.algorithm}_seed{row.seed}{'_sampled' if row.sampled_actions else ''}"
        (paths_dir / f"{tag}.json").write_text(json.dumps({c: row[c] for c in path_cols}))
    df_new = df_new.drop(columns=path_cols)

    if out_path.exists():
        prev = pd.read_csv(out_path)
        key = (df_new[["experiment", "algorithm", "seed", "sampled_actions"]]
               .apply(tuple, axis=1))
        prev_key = (prev[["experiment", "algorithm", "seed", "sampled_actions"]]
                    .apply(tuple, axis=1))
        prev = prev[~prev_key.isin(set(key))]
        df_new = pd.concat([prev, df_new], ignore_index=True)
    df_new.to_csv(out_path, index=False)
    print(df_new.to_string(index=False))


if __name__ == "__main__":
    main()
