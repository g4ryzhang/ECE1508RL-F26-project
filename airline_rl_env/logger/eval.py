"""Evaluate frozen airline policies and log each market day's observations and revenue.

From the project root, for example:
    python -m airline_rl_env.logger.eval agent_a.pt agent_b.pt --experiment E3 --capacity 200 --seeds 100 --num-envs 8
    python -m airline_rl_env.logger.eval agent_a.pt fixed:250 --experiment E3 --capacity 200

Each environment plays one episode with its own demand seed. Omitting policy B
uses A's checkpoint for both airlines. All per-airline values are ordered A, B.
Choose the experiment, capacity and horizon used for training to reproduce its market.
In steps.jsonl, rewards are daily dollars. The details include the pre-action
observations, executed actions (null after sellout), posted prices, sales,
cumulative revenue and next observations. Join steps to evaluation.jsonl by
demand seed. All evaluation rows refer to checkpoint zero of this inference run.
Pass the printed directory to generate_reports --runs to plot the trajectories.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime, timezone
from functools import partial
from itertools import islice
from numbers import Integral
from pathlib import Path
import sys

import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from airline_rl_env.airline_env import AirlineEnv, Market
from airline_rl_env.DQN.dqn_agent import QNetwork
from airline_rl_env.logger.airline_logging import DEFAULT_LOG_DIR
from airline_rl_env.logger.experiment_logger import ExperimentLogger
from airline_rl_env.ppo.common import load_ppo_checkpoint


def _load_policy(spec, env):
    if spec.startswith("fixed:"):
        fare = int(spec.removeprefix("fixed:"))
        if fare not in env.fares:
            raise ValueError(f"Fixed fare {fare} is outside the environment's fare grid")
        action = env.fares.index(fare)
        return lambda obs: action, f"fixed_{fare}"

    checkpoint = torch.load(spec, map_location="cpu", weights_only=True)
    if checkpoint.get("kind") == "ppo":
        return load_ppo_checkpoint(checkpoint), "ppo"
    if "q" not in checkpoint:
        raise ValueError(f"Expected a PPO or DQN checkpoint at {spec}")

    state_dim = env.observation_space[0].shape[0]
    if checkpoint["state_dim"] != state_dim or tuple(checkpoint["prices"]) != env.fares:
        raise ValueError(f"DQN checkpoint {spec} does not match the observation size or fare grid")
    checkpoint_capacity = checkpoint.get("capacity")
    if checkpoint_capacity is not None and checkpoint_capacity != env.market.capacity:
        raise ValueError(
            f"DQN checkpoint {spec} was trained with capacity {checkpoint_capacity}, "
            f"not {env.market.capacity}"
        )
    network = QNetwork(
        state_dim, len(env.fares), hidden_sizes=checkpoint.get("hidden_sizes", (32, 32))
    )
    network.load_state_dict(checkpoint["q"])
    network.eval()

    def greedy_action(obs):
        return int(network(torch.as_tensor(obs, dtype=torch.float32)).argmax().item())

    return greedy_action, "dqn"


@torch.inference_mode()
def _play(seed, *, policies, experiment, market, horizon):
    env = AirlineEnv(experiment, market, horizon=horizon)
    steps = []
    try:
        obs, info = env.reset(seed=seed)
        while True:
            # A sold-out airline posts no fare. The joint API still expects an index.
            actions = tuple(policy(state) if active else None
                            for policy, state, active in zip(policies, obs, info["active"]))
            next_obs, rewards, terminated, truncated, info = env.step(
                tuple(0 if action is None else action for action in actions))
            steps.append((rewards, dict(
                observations=obs, actions=actions, prices=info["prices"], sales=info["sales"],
                remaining=info["remaining"], cumulative_revenue=info["revenue"],
                next_observations=next_obs, terminated=terminated, truncated=truncated,
            )))
            if terminated or truncated:
                return seed, steps, info
            obs = next_obs
    finally:
        env.close()


def run_inference(policy_a, policy_b=None, *, seeds, experiment="E3", market=Market(),
                  horizon=AirlineEnv.horizon, num_envs=4, output_dir=None, config_name=None):
    """Run one greedy episode per distinct seed and return the new logger directory."""
    seeds = list(seeds)
    if not seeds or any(isinstance(s, bool) or not isinstance(s, Integral) or s < 0 for s in seeds):
        raise ValueError("Provide nonnegative integer demand seeds")
    seeds = list(map(int, seeds))
    if len(set(seeds)) != len(seeds):
        raise ValueError("Provide distinct, nonnegative integer demand seeds")
    for name, value in (("num_envs", num_envs), ("horizon", horizon)):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    specs = [str(policy_a), str(policy_a if policy_b is None else policy_b)]
    specs = [s if s.startswith("fixed:") else str(Path(s).expanduser().resolve()) for s in specs]
    template = AirlineEnv(experiment, market, horizon=horizon)
    try:
        loaded = {spec: _load_policy(spec, template) for spec in dict.fromkeys(specs)}
    finally:
        template.close()
    act_a, label_a = loaded[specs[0]]
    act_b, label_b = loaded[specs[1]]
    benchmark = f"{label_a}_vs_{label_b}_greedy"
    if output_dir is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        name = f"{experiment}_A-{label_a}_B-{label_b}_capacity-{market.capacity}_{stamp}"
        output_dir = DEFAULT_LOG_DIR.parent / "inference" / name
    logger = ExperimentLogger(
        output_dir, experiment=experiment, config=config_name or benchmark, seed=seeds[0],
        record_steps=True, params=dict(mode="inference", policies=dict(zip(("A", "B"), specs)),
                                      market=asdict(market), fares=AirlineEnv.fares, horizon=horizon,
                                      eval_seeds=seeds, num_envs=num_envs, reward_units="dollars"),
    )
    play = partial(_play, policies=(act_a, act_b), experiment=experiment, market=market, horizon=horizon)
    pending = iter(seeds)
    with ThreadPoolExecutor(max_workers=min(num_envs, len(seeds))) as pool:
        # Bound buffered trajectories and keep the logger's episode/day counters on one thread.
        while batch := list(islice(pending, num_envs)):
            for seed, steps, final in pool.map(play, batch):
                for rewards, details in steps:
                    logger.step(rewards, env_seed=seed, **details)
                logger.end_episode(env_seed=seed, load_factor=final["load_factor"])
                # The same frozen pair was loaded before episode one of this inference run.
                logger.evaluation(benchmark, seed, final["revenue"], checkpoint=0,
                                  length=len(steps), load_factor=final["load_factor"])
    return logger.path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("policy_a", help="PPO or DQN checkpoint path, or fixed:FARE")
    parser.add_argument("policy_b", nargs="?", help="opponent policy (default: reuse policy A)")
    parser.add_argument("--experiment", choices=("E1", "E2", "E3", "E4"), default="E3")
    parser.add_argument("--capacity", type=int, default=Market().capacity, help="seats per airline")
    parser.add_argument("--horizon", type=int, default=AirlineEnv.horizon, help="days per episode")
    parser.add_argument("--seeds", type=int, default=100, help="number of consecutive demand seeds")
    parser.add_argument("--seed-offset", type=int, default=3_000_000, help="first demand seed")
    parser.add_argument("--num-envs", type=int, default=4, help="maximum concurrently running environments")
    parser.add_argument("--config-name", help="matchup label for reports")
    parser.add_argument("--output-dir", type=Path, help="exact log directory (default: named run under output/inference)")
    args = parser.parse_args()
    try:
        folder = run_inference(
            args.policy_a, args.policy_b, seeds=range(args.seed_offset, args.seed_offset + args.seeds),
            experiment=args.experiment, market=Market(capacity=args.capacity), horizon=args.horizon,
            num_envs=args.num_envs, output_dir=args.output_dir, config_name=args.config_name,
        )
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Inference failed: {exc}\n")
    print(f"Inference logs for {args.seeds} episode(s): {folder.resolve()}")


if __name__ == "__main__":
    main()
