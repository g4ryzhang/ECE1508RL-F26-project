"""Train two independent DQN agents in the simultaneous airline pricing game."""
import argparse
from collections import deque
from pathlib import Path
import sys
import os
import numpy as np

# Add the project root so `airline_rl_env` is importable when this file is
# executed directly (rather than as a module from the project root).
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from airline_rl_env.airline_env import AirlineEnv
from airline_rl_env.DQN.dqn_agent import DQNAgent
from airline_rl_env.logger.airline_logging import add_logging_args, create_experiment_logger, save_final_models


def train(experiment="E3", episodes=50_000, seed=0, report_every=500,
          save_every=5_000, checkpoint_dir="checkpoints", *, log_dir=None, config_name=None):
    """Train and return two agents plus their per-episode revenue history."""
    env = AirlineEnv(experiment)
    agents = [DQNAgent(env, episodes, seed=seed + 1),
              DQNAgent(env, episodes, seed=seed + 2)]
    recent_revenue = deque(maxlen=max(1, report_every))
    revenue_history = np.zeros((episodes, 2), dtype=np.float64)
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

        while True:
            # Both actions use the same pre-step observations.
            actions = tuple(agents[i].act(obs[i], episode)
                            if learner_active[i] else 0 for i in range(2))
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

        logger.episode(info["revenue"], length=info["day"], load_factor=info["load_factor"],
                       env_seed=seed + episode)
        for role, agent in zip(logger.agents, agents):
            loss = agent.end_episode(episode)
            if loss is not None:
                logger.update(role, td_loss=loss, epsilon=agent.epsilon(episode))

        revenue_history[episode] = info["revenue"]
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
    env.close()
    return agents, revenue_history


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=("E1", "E2", "E3", "E4"), default="E3")
    parser.add_argument("--episodes", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--report-every", type=int, default=500)
    parser.add_argument("--save-every", type=int, default=5_000)
    parser.add_argument("--checkpoint-dir", default="checkpoints-dqn")
    add_logging_args(parser)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(**vars(args))
