"""Train two independent DQN agents in the simultaneous airline pricing game."""
import argparse
from collections import deque
import json
from pathlib import Path
import sys
import os
import numpy as np

# Add the project root so `airline_rl_env` is importable when this file is
# executed directly (rather than as a module from the project root).
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from airline_rl_env.airline_env import AirlineEnv, Market
from airline_rl_env.DQN.dqn_agent import DQNAgent
from airline_rl_env.logger.airline_logging import add_logging_args, create_experiment_logger, save_final_models
from airline_rl_env.logger.experiment_logger import summarize_actions


def _json_compatible(value):
    """Replace non-finite floats with JSON null while preserving structure."""
    if isinstance(value, dict):
        return {key: _json_compatible(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_compatible(item) for item in value]
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return None
    return value


def _constant_fare_revenue(experiment, action_a, action_b, seeds, market=None):
    """Mean episode revenue for a pair of constant-price policies."""
    market = Market() if market is None else market
    env = AirlineEnv(experiment, market)
    revenues = []
    for seed in seeds:
        _, info = env.reset(seed=seed)
        while True:
            _, _, terminated, truncated, info = env.step(action_a, action_b)
            if terminated or truncated:
                break
        revenues.append(info["revenue"])
    env.close()
    return np.mean(revenues, axis=0)


def estimate_constant_fare_benchmarks(experiment, seeds, market=None):
    """Estimate the paper's competitive and monopoly reference profits.

    The paper obtains these references by solving its market model.  This
    project uses a different, stochastic dollar-fare market, so we construct
    the analogous references on its 15-action grid.  The monopoly action
    maximizes joint revenue when both airlines post the same fare.  The Nash
    action is the symmetric fare with the smallest profitable unilateral
    deviation (zero regret when an exact grid Nash equilibrium exists).
    """
    market = Market() if market is None else market
    seeds = tuple(seeds)
    if not seeds:
        raise ValueError("benchmark evaluation requires at least one seed")
    n_actions = len(AirlineEnv.fares)
    payoff = np.empty((n_actions, n_actions, 2), dtype=np.float64)
    for action_a in range(n_actions):
        for action_b in range(n_actions):
            payoff[action_a, action_b] = _constant_fare_revenue(
                experiment, action_a, action_b, seeds, market)

    diagonal = payoff[np.arange(n_actions), np.arange(n_actions)]
    joint_diagonal = diagonal.sum(axis=1)
    monopoly_action = int(np.argmax(joint_diagonal))

    # A's best-response gain against a rival using each candidate symmetric
    # action.  Matched seeds make comparisons share the same market shocks.
    regrets = payoff[:, :, 0].max(axis=0) - diagonal[:, 0]
    nash_action = min(range(n_actions), key=lambda a: (regrets[a], -diagonal[a, 0]))
    # The model and policies are symmetric.  Averaging both sides removes the
    # small A/B imbalance caused by a finite set of stochastic benchmark runs.
    nash_profit = float(diagonal[nash_action].mean())
    monopoly_profit = float(diagonal[monopoly_action].mean())
    return {
        "nash_action": int(nash_action),
        "nash_fare": int(AirlineEnv.fares[nash_action]),
        "nash_revenue": [nash_profit, nash_profit],
        "nash_regret": float(regrets[nash_action]),
        "monopoly_action": int(monopoly_action),
        "monopoly_fare": int(AirlineEnv.fares[monopoly_action]),
        "monopoly_revenue": [monopoly_profit, monopoly_profit],
        "benchmark_episodes": len(seeds),
        "capacity": market.capacity,
    }


def collusion_index(revenue, nash_revenue, monopoly_revenue, gamma=0.5):
    """Paper Definition 3.2, including its signed-power extension."""
    revenue = np.asarray(revenue, dtype=np.float64)
    nash_revenue = np.asarray(nash_revenue, dtype=np.float64)
    monopoly_revenue = np.asarray(monopoly_revenue, dtype=np.float64)
    denominator = monopoly_revenue - nash_revenue
    if np.any(np.isclose(denominator, 0.0)):
        # As in the paper, the index is undefined when the competitive and
        # monopoly reference profits coincide (some tightly constrained
        # settings in this project, notably E1, can have this property).
        return float("nan"), [float("nan")] * len(revenue)
    gains = (revenue - nash_revenue) / denominator
    signed_powers = np.sign(gains) * np.abs(gains) ** gamma
    mean_power = float(np.mean(signed_powers))
    index = np.sign(mean_power) * abs(mean_power) ** (1.0 / gamma)
    return float(index), gains.tolist()


def run_greedy_episode(agents, experiment, seed, forced_actions=None, market=None):
    """Run one frozen greedy evaluation episode and return its trajectory.

    ``forced_actions`` maps one-based timesteps to ``(agent, action)``.  It is
    used to reproduce the paper's forced deviations at t=1 and t=9.
    """
    market = Market() if market is None else market
    forced_actions = forced_actions or {}
    env = AirlineEnv(experiment, market)
    obs, info = env.reset(seed=seed)
    trajectory = []
    while True:
        timestep = info["day"] + 1
        actions = [agents[i].act(obs[i], greedy=True) if info["active"][i] else 0
                   for i in range(2)]
        if timestep in forced_actions:
            agent_index, action = forced_actions[timestep]
            actions[agent_index] = action
        obs, rewards, terminated, truncated, info = env.step(tuple(actions))
        trajectory.append({
            "timestep": int(timestep),
            "actions": [int(a) for a in actions],
            "prices": [None if p is None else float(p) for p in info["prices"]],
            "rewards": [float(r) for r in rewards],
            "remaining": [float(x) for x in info["remaining"]],
            "cumulative_revenue": [float(x) for x in info["revenue"]],
        })
        if terminated or truncated:
            break
    env.close()
    return trajectory


def evaluation(agents, revenue_history, experiment, seed,
               benchmark_episodes=100, market=None):
    """Reproduce the paper's DQN evaluation on this project's market."""
    market = Market() if market is None else market
    benchmark_seed_start = seed + 1_000_000
    benchmarks = estimate_constant_fare_benchmarks(
        experiment, range(benchmark_seed_start, benchmark_seed_start + benchmark_episodes),
        market)
    nash_revenue = benchmarks["nash_revenue"]
    monopoly_revenue = benchmarks["monopoly_revenue"]
    history_indices = [collusion_index(r, nash_revenue, monopoly_revenue)[0]
                       for r in revenue_history]

    eval_seed = seed + 2_000_000
    baseline = run_greedy_episode(agents, experiment, eval_seed, market=market)
    baseline_revenue = baseline[-1]["cumulative_revenue"]
    baseline_index, baseline_gains = collusion_index(
        baseline_revenue, nash_revenue, monopoly_revenue)

    deviation_runs = {}
    for timestep in (1, 9):
        trajectory = run_greedy_episode(
            agents, experiment, eval_seed,
            forced_actions={timestep: (0, benchmarks["nash_action"])}, market=market)
        revenue = trajectory[-1]["cumulative_revenue"]
        index, gains = collusion_index(revenue, nash_revenue, monopoly_revenue)
        deviation_runs[str(timestep)] = {
            "forced_agent": "A",
            "forced_action": benchmarks["nash_action"],
            "forced_fare": benchmarks["nash_fare"],
            "revenue": revenue,
            "profit_vs_baseline_percent":
                (100 * np.asarray(revenue) / np.asarray(baseline_revenue)).tolist(),
            "collusion_index": index,
            "individual_profit_gains": gains,
            "trajectory": trajectory,
        }

    tail = max(1, int(np.ceil(0.1 * len(history_indices))))
    finite_tail = np.asarray(history_indices[-tail:], dtype=np.float64)
    mean_tail = (float(np.nanmean(finite_tail)) if np.isfinite(finite_tail).any()
                 else float("nan"))
    return {
        "protocol": {
            "greedy": True,
            "evaluation_episodes_per_pair": 1,
            "evaluation_seed": eval_seed,
            "forced_deviation_timesteps": [1, 9],
            "collusion_gamma": 0.5,
            "capacity": market.capacity,
        },
        "benchmarks": benchmarks,
        "training_collusion_index": history_indices,
        "last_10_percent_mean_collusion_index": mean_tail,
        "baseline": {
            "revenue": baseline_revenue,
            "collusion_index": baseline_index,
            "individual_profit_gains": baseline_gains,
            "trajectory": baseline,
        },
        "forced_deviations": deviation_runs,
    }


def train(experiment="E1", episodes=50_000, seed=0, report_every=500,
          save_every=5_000, checkpoint_dir="checkpoints", evaluate=True,
          benchmark_episodes=100, capacity=100, log_dir=None, config_name=None, *, eval_seeds=100):
    """Train and return two agents plus their per-episode revenue history."""
    if evaluate and eval_seeds < 1:
        raise ValueError("eval_seeds must be at least 1")
    market = Market(capacity=capacity)
    env = AirlineEnv(experiment, market)
    agents = [DQNAgent(env, episodes, seed=seed + 1),
              DQNAgent(env, episodes, seed=seed + 2)]
    recent_revenue = deque(maxlen=max(1, report_every))
    revenue_history = np.zeros((episodes, 2), dtype=np.float64)
    action_history = np.full((episodes, 2), np.nan, dtype=np.float64)
    greedy_action_history = np.full((episodes, 2), np.nan, dtype=np.float64)
    checkpoint_dir = Path(checkpoint_dir)
    params = dict(episodes=episodes, gamma=agents[0].gamma, learning_rate=agents[0].opt.param_groups[0]["lr"],
                  replay_capacity=agents[0].buffer.size, reward_divisor=max(env.fares) * env.market.capacity)
    logger = create_experiment_logger(
        env, "dqn_selfplay", seed, params, [agent.q for agent in agents],
        log_dir=log_dir, config_name=config_name,
    )

    for episode in range(episodes):
        obs, info = env.reset(seed=seed + episode)
        learner_active = [True, True]
        episode_actions = [[], []]
        episode_greedy_actions = [[], []]

        while True:
            # Both actions use the same pre-step observations.
            actions = []
            for i in range(2):
                if learner_active[i]:
                    # The paper plots both behavior actions and the fully
                    # greedy actions DQN would have selected at those states.
                    episode_greedy_actions[i].append(agents[i].act(obs[i], greedy=True))
                    action = agents[i].act(obs[i], episode)
                    episode_actions[i].append(action)
                else:
                    action = 0
                actions.append(action)
            actions = tuple(actions)
            next_obs, rewards, terminated, truncated, next_info = env.step(actions)

            for i in range(2):
                if not learner_active[i]:
                    continue
                # Sellout is terminal for this learner even if its rival continues.
                done = terminated or truncated or not next_info["active"][i]
                agents[i].remember(obs[i], actions[i], rewards[i], next_obs[i], done)
                learner_active[i] = not done

            obs, info = next_obs, next_info
            if terminated or truncated:
                break

        action_stats = summarize_actions(dict(zip(logger.agents, episode_actions)))
        logger.episode(info["revenue"], length=info["day"], load_factor=info["load_factor"],
                       env_seed=seed + episode, action_stats=action_stats)
        for role, agent in zip(logger.agents, agents):
            loss = agent.end_episode(episode)
            if loss is not None:
                logger.update(role, td_loss=loss, epsilon=agent.epsilon(episode))

        revenue_history[episode] = info["revenue"]
        for i in range(2):
            if episode_actions[i]:
                action_history[episode, i] = action_stats[logger.agents[i]]["mean"]
                greedy_action_history[episode, i] = np.mean(episode_greedy_actions[i])
        recent_revenue.append(info["revenue"])
        if report_every and (episode + 1) % report_every == 0:
            mean = np.mean(recent_revenue, axis=0)
            print(f"episode {episode + 1:>6}/{episodes} | "
                  f"epsilon {agents[0].epsilon(episode):.4f} | "
                  f"mean revenue A/B {mean[0]:.2f}/{mean[1]:.2f}")

        if save_every and (episode + 1) % save_every == 0:
            for i, agent in enumerate(agents):
                agent.save(checkpoint_dir / f"agent_{'ab'[i]}_{episode + 1}.pt", episode)

    def save(folder):
        for name, agent in zip(("agent_a.pt", "agent_b.pt"), agents):
            agent.save(folder / name, episodes - 1)

    save_final_models(logger, save, {"agent_a.pt": checkpoint_dir / "agent_a_final.pt",
                                     "agent_b.pt": checkpoint_dir / "agent_b_final.pt"})
    np.save(checkpoint_dir / "revenue_history.npy", revenue_history)
    np.save(checkpoint_dir / "action_history.npy", action_history)
    np.save(checkpoint_dir / "greedy_action_history.npy", greedy_action_history)
    env.close()

    if evaluate:
        results = evaluation(
            agents, revenue_history, experiment, seed, benchmark_episodes, market)
        (checkpoint_dir / "evaluation.json").write_text(
            json.dumps(_json_compatible(results), indent=2, allow_nan=False),
            encoding="utf-8")
        np.save(checkpoint_dir / "collusion_history.npy",
                results["training_collusion_index"])
        benchmark = results["benchmarks"]
        baseline = results["baseline"]
        # Use a common validation set across runs, beyond this run's training seeds.
        first_seed = max(2_000_000, seed + episodes)
        for validation_seed in range(first_seed, first_seed + eval_seeds):
            if validation_seed == results["protocol"]["evaluation_seed"]:
                trajectory = baseline["trajectory"]
            else:
                trajectory = run_greedy_episode(agents, experiment, validation_seed, market=market)
            final_day = trajectory[-1]
            logger.evaluation(
                "self_play_greedy", validation_seed, final_day["cumulative_revenue"],
                length=final_day["timestep"],
                load_factor=[1 - seats / market.capacity for seats in final_day["remaining"]],
            )
        print("paper-style evaluation | "
              f"capacity {capacity} | Nash ${benchmark['nash_fare']} | "
              f"monopoly ${benchmark['monopoly_fare']} | "
              f"greedy revenue A/B {baseline['revenue'][0]:.2f}/{baseline['revenue'][1]:.2f} | "
              f"collusion index {baseline['collusion_index']:.3f}")
    return agents, revenue_history


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=("E1", "E2", "E3", "E4"), default="E1")
    parser.add_argument("--episodes", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--report-every", type=int, default=500)
    parser.add_argument("--save-every", type=int, default=5_000)
    parser.add_argument("--checkpoint-dir", default="checkpoints-dqn")
    add_logging_args(parser)
    parser.add_argument("--benchmark-episodes", type=int, default=100,
                        help="held-out episodes used to estimate Nash/monopoly profits")
    parser.add_argument("--eval-seeds", type=int, default=100,
                        help="demand seeds for logged validation of the final greedy DQN pair")
    parser.add_argument("--capacity", type=int, default=100,
                        help="starting seats per airline")
    parser.add_argument("--skip-evaluation", action="store_true",
                        help="skip final policy validation and the paper-style evaluation")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(args.experiment, args.episodes, args.seed, args.report_every,
          args.save_every, args.checkpoint_dir, not args.skip_evaluation,
          args.benchmark_episodes, args.capacity, args.log_dir, args.config_name, eval_seeds=args.eval_seeds)
