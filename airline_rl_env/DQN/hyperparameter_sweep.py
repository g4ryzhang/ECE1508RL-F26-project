"""Sweep DQN hidden-layer or learning-rate settings on matched evaluations."""
import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

from airline_rl_env.airline_env import AirlineEnv, Market
from airline_rl_env.DQN.dqn_agent import DQNAgent
from airline_rl_env.DQN.train_dqn import (
    run_greedy_episode,
    train,
)
from airline_rl_env.logger.airline_logging import add_logging_args


HYPERPARAMETER_CONFIGURATIONS = {
    "32x32": (32, 32),
    "64x64": (64, 64),
    "128x128": (128, 128),
    "32x32x32": (32, 32, 32),
    "64x64x64": (64, 64, 64),
}


def learning_rate_sweep_candidates(hidden_sizes):
    """Return the three learning-rate configurations used by the sweep."""
    learning_rates = (1e-2, 1e-3, 1e-4)
    return [
        (f"lr_{rate:.0e}", hidden_sizes, rate)
        for rate in learning_rates
    ]


def evaluate_pair(agents, experiment, market, seeds, logger=None):
    revenues = []
    for seed in seeds:
        trajectory = run_greedy_episode(agents, experiment, seed, market=market)
        revenue = trajectory[-1]["cumulative_revenue"]
        revenues.append(revenue)
        if logger is not None:
            logger.evaluation(
                "self_play_greedy", seed, revenue, split="validation",
                length=len(trajectory),
            )
    return np.asarray(revenues, dtype=np.float64)


def run_one(config):
    torch.set_num_threads(1)
    label = config["label"]
    hidden_sizes = tuple(config["hidden_sizes"])
    seed = config["seed"]
    run_dir = Path(config["output_dir"]) / label / f"seed_{seed}"
    agents, _, logger = train(
        experiment=config["experiment"], episodes=config["episodes"], seed=seed,
        report_every=config["report_every"], save_every=0,
        checkpoint_dir=run_dir, evaluate=False,
        capacity=config["capacity"], hidden_sizes=hidden_sizes,
        learning_rate=config["learning_rate"], batch_size=config["batch_size"],
        gradient_clip=config["gradient_clip"], log_dir=config["log_dir"],
        config_name=config["logger_config_name"], return_logger=True)
    market = Market(capacity=config["capacity"])
    evaluation_seeds = range(
        config["eval_seed_offset"],
        config["eval_seed_offset"] + config["eval_episodes"],
    )
    evaluation_revenue = evaluate_pair(
        agents, config["experiment"], market, evaluation_seeds, logger=logger)
    mean_revenue = evaluation_revenue.mean(axis=0)
    row = {
        "hyperparameter_configuration": label,
        "hidden_sizes": list(hidden_sizes),
        "learning_rate": config["learning_rate"],
        "seed": seed,
        "parameters_per_agent": sum(p.numel() for p in agents[0].q.parameters()),
        "log_path": str(logger.path),
        "evaluation_revenue_a": float(mean_revenue[0]),
        "evaluation_revenue_b": float(mean_revenue[1]),
        "joint_revenue": float(mean_revenue.sum()),
    }
    (run_dir / "sweep_result.json").write_text(
        json.dumps(row, indent=2), encoding="utf-8")
    return row


def evaluate_saved_run(config):
    """Evaluate a completed training run, primarily for interrupted sweep recovery."""
    label = config["label"]
    hidden_sizes = tuple(config["hidden_sizes"])
    seed = config["seed"]
    run_dir = Path(config["output_dir"]) / label / f"seed_{seed}"
    market = Market(capacity=config["capacity"])
    env = AirlineEnv(config["experiment"], market)
    agents = [
        DQNAgent(
            env, config["episodes"], lr=config["learning_rate"], seed=seed + i + 1,
            hidden_sizes=hidden_sizes, batch_size=config["batch_size"],
            gradient_clip=config["gradient_clip"],
        )
        for i in range(2)
    ]
    for agent, name in zip(agents, ("agent_a_final.pt", "agent_b_final.pt")):
        agent.load(run_dir / name)
    env.close()
    evaluation_seeds = range(
        config["eval_seed_offset"],
        config["eval_seed_offset"] + config["eval_episodes"],
    )
    evaluation_revenue = evaluate_pair(
        agents, config["experiment"], market, evaluation_seeds)
    mean_revenue = evaluation_revenue.mean(axis=0)
    row = {
        "hyperparameter_configuration": label,
        "hidden_sizes": list(hidden_sizes),
        "learning_rate": config["learning_rate"],
        "seed": seed,
        "parameters_per_agent": sum(p.numel() for p in agents[0].q.parameters()),
        "log_path": "",
        "evaluation_revenue_a": float(mean_revenue[0]),
        "evaluation_revenue_b": float(mean_revenue[1]),
        "joint_revenue": float(mean_revenue.sum()),
    }
    (run_dir / "sweep_result.json").write_text(
        json.dumps(row, indent=2), encoding="utf-8")
    return row


def aggregate(rows):
    summaries = []
    labels = dict.fromkeys(row["hyperparameter_configuration"] for row in rows)
    for label in labels:
        group = [row for row in rows if row["hyperparameter_configuration"] == label]
        joint_revenues = np.array([row["joint_revenue"] for row in group])
        summaries.append({
            "hyperparameter_configuration": label,
            "hidden_sizes": group[0]["hidden_sizes"],
            "learning_rate": group[0]["learning_rate"],
            "parameters_per_agent": group[0]["parameters_per_agent"],
            "training_runs": len(group),
            "evaluation_revenue_a_mean": float(np.mean(
                [row["evaluation_revenue_a"] for row in group])),
            "evaluation_revenue_b_mean": float(np.mean(
                [row["evaluation_revenue_b"] for row in group])),
            "joint_revenue_mean": float(joint_revenues.mean()),
            "joint_revenue_sd_across_training_runs": float(
                joint_revenues.std(ddof=1 if len(group) > 1 else 0)),
        })
    best = max(summaries, key=lambda summary: summary["joint_revenue_mean"])
    for summary in summaries:
        summary["selected"] = summary is best
    return summaries, best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=("E1", "E2", "E3", "E4"), default="E1")
    parser.add_argument("--capacity", type=int, default=300)
    parser.add_argument("--episodes", type=int, default=50_000)
    parser.add_argument("--num-seeds", type=int, default=5)
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--eval-seed-offset", type=int, default=3_000_000)
    parser.add_argument("--report-every", type=int, default=500,
                        help="print training episode progress every N episodes")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--sweep-parameter", choices=("hidden-sizes", "learning-rate"),
        default="hidden-sizes",
    )
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument(
        "--fixed-hidden-sizes", type=int, nargs="+",
        help="selected hidden sizes used by the learning-rate sweep",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--gradient-clip", type=float, default=25.0)
    parser.add_argument(
        "--evaluate-saved", action="store_true",
        help="rebuild sweep results from completed final checkpoints without retraining",
    )
    parser.add_argument("--output-dir", type=Path,
                        default=Path("output/dqn-hyperparameter-sweep"))
    add_logging_args(parser)
    args = parser.parse_args()
    if args.report_every <= 0:
        parser.error("--report-every must be a positive integer")
    if args.num_seeds <= 0:
        parser.error("--num-seeds must be a positive integer")
    if args.eval_episodes <= 0:
        parser.error("--eval-episodes must be a positive integer")
    if args.sweep_parameter == "learning-rate":
        if not args.fixed_hidden_sizes or any(size <= 0 for size in args.fixed_hidden_sizes):
            parser.error("--fixed-hidden-sizes must contain positive integers")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    base = vars(args).copy()
    base["output_dir"] = str(args.output_dir)
    base["log_dir"] = None if args.log_dir is None else str(args.log_dir)
    if args.sweep_parameter == "hidden-sizes":
        candidates = [
            (label, hidden_sizes, args.learning_rate)
            for label, hidden_sizes in HYPERPARAMETER_CONFIGURATIONS.items()
        ]
    else:
        hidden_sizes = tuple(args.fixed_hidden_sizes)
        candidates = learning_rate_sweep_candidates(hidden_sizes)
    configs = []
    for label, hidden_sizes, learning_rate in candidates:
        for seed in range(args.seed_start, args.seed_start + args.num_seeds):
            logger_config_name = label if args.config_name is None else f"{args.config_name}-{label}"
            configs.append({
                **base,
                "label": label,
                "hidden_sizes": hidden_sizes,
                "learning_rate": learning_rate,
                "logger_config_name": logger_config_name,
                "seed": seed,
            })

    rows = []
    worker = evaluate_saved_run if args.evaluate_saved else run_one
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(worker, config): config for config in configs}
        for completed, future in enumerate(as_completed(futures), start=1):
            row = future.result()
            rows.append(row)
            print(f"[{completed}/{len(futures)}] "
                  f"{row['hyperparameter_configuration']} seed {row['seed']} "
                  f"joint revenue={row['joint_revenue']:.0f}", flush=True)

    candidate_order = [label for label, _, _ in candidates]
    rows.sort(key=lambda row: (
        candidate_order.index(row["hyperparameter_configuration"]), row["seed"]))
    summaries, best = aggregate(rows)
    best_hyperparameters = {
        "hyperparameter_configuration": best["hyperparameter_configuration"],
        "hidden_sizes": best["hidden_sizes"],
        "learning_rate": best["learning_rate"],
        "joint_revenue_mean": best["joint_revenue_mean"],
    }
    payload = {
        "configuration": _json_safe(base),
        "per_run": rows,
        "summary": summaries,
        "best_hyperparameters": best_hyperparameters,
    }
    json_path = args.output_dir / "hyperparameter_sweep.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    with (args.output_dir / "hyperparameter_sweep.csv").open(
            "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(best_hyperparameters, indent=2))
    print(f"Saved {json_path}")


def _json_safe(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return list(value)
    return value


if __name__ == "__main__":
    main()
