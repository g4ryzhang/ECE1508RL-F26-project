"""Train two independent DQN agents in the simultaneous airline pricing game."""
import argparse
from collections import deque
from pathlib import Path

import numpy as np

from airline_rl_env.airline_env import AirlineEnv
from airline_rl_env.DQN.dqn_agent import DQNAgent


def train(experiment="E3", episodes=50_000, seed=0, report_every=500,
          save_every=5_000, checkpoint_dir="checkpoints"):
    """Train and return two agents plus their per-episode revenue history."""
    env = AirlineEnv(experiment)
    agents = [DQNAgent(env, episodes, seed=seed + 1),
              DQNAgent(env, episodes, seed=seed + 2)]
    recent_revenue = deque(maxlen=max(1, report_every))
    revenue_history = np.zeros((episodes, 2), dtype=np.float64)
    checkpoint_dir = Path(checkpoint_dir)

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

        for agent in agents:
            agent.end_episode(episode)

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

    for i, agent in enumerate(agents):
        agent.save(checkpoint_dir / f"agent_{'ab'[i]}_final.pt", episodes - 1)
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
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(args.experiment, args.episodes, args.seed, args.report_every,
          args.save_every, args.checkpoint_dir)
