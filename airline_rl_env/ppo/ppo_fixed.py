"""Stage 1: train one PPO agent (airline A) against a fixed-fare airline B.

The PPO network, GAE and minibatch-update math live in common.py, shared
with ppo_selfplay.py since that part is identical either way; the rollout
loop here (collecting transitions from a single learner against a
stationary opponent) is specific to this script and kept readable
top-to-bottom, CleanRL-style. Run from anywhere, e.g.:

    python ppo_fixed.py --experiment E3 --fixed-fare 250

Defaults follow the reference paper's PPO specification (temp/Note.md section
5) as the common baseline across E1-E4 -- see common.py's module docstring.
"""
import argparse
import os
import random
import sys
import time

import gymnasium as gym
import numpy as np
import torch
import torch.optim as optim

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from logger.airline_logging import (add_logging_args, create_experiment_logger,  # noqa: E402
                                   save_final_models, summarize_posted_actions)
from airline_env import FixedOpponentEnv, Market  # noqa: E402

from common import (ActorCritic, EVAL_SEED_OFFSET, GAMMA, REWARD_SCALE,  # noqa: E402
                     compute_gae, entropy_schedule, greedy_action, ppo_update)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment", choices=["E1", "E2", "E3", "E4"], default="E3")
    p.add_argument("--fixed-fare", type=int, default=250, help="Airline B's constant fare in dollars")
    p.add_argument("--total-timesteps", type=int, default=30_000,
                    help="1000 episodes x our 30-day horizon, matching the paper's update count")
    p.add_argument("--num-envs", type=int, default=1,
                    help="paper uses a single environment -- parallel envs are shown to push "
                         "PPO toward competition and suppress the dynamics being studied")
    p.add_argument("--num-steps", type=int, default=30, help="rollout length per env per update")
    p.add_argument("--learning-rate", type=float, default=2.5e-4)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip-coef", type=float, default=0.2)
    p.add_argument("--ent-coef-start", type=float, default=0.03)
    p.add_argument("--ent-coef-floor", type=float, default=1e-4)
    p.add_argument("--ent-coef-floor-frac", type=float, default=0.75,
                    help="fraction of training at which the entropy coefficient reaches its floor")
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--update-epochs", type=int, default=20)
    p.add_argument("--num-minibatches", type=int, default=10)
    p.add_argument("--anneal-lr", dest="anneal_lr", action="store_true", default=False)
    p.add_argument("--no-anneal-lr", dest="anneal_lr", action="store_false")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--eval-seeds", type=int, default=50)
    add_logging_args(p)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--capacity", type=int, default=200,
                    help="per-airline inventory for the whole episode (Market.capacity); "
                         "project default as of the collusion-index fix (capacity=100 is a "
                         "degenerate Nash==monopoly regime for E1, see logger/collusion.py)")
    p.add_argument("--horizon", type=int, default=30,
                    help="episode length in days; overrides AirlineEnv.horizon on the "
                         "constructed instances (airline_env.py itself is unchanged) -- "
                         "for a hyperparameter sweep over episode length. --num-steps should "
                         "normally be set to match so one episode is exactly one update.")
    p.add_argument("--checkpoint", default=None, help="path to save the trained actor-critic")
    return p.parse_args()


def evaluate(agent, args, device, n_seeds, *, logger=None):
    """Deterministic (argmax) evaluation on held-out seeds, disjoint from training seeds."""
    env = FixedOpponentEnv(fixed_fare=args.fixed_fare, experiment=args.experiment,
                            market=Market(capacity=args.capacity))
    env.game.horizon = args.horizon
    revenues_a, revenues_b = [], []
    for seed in range(EVAL_SEED_OFFSET, EVAL_SEED_OFFSET + n_seeds):
        obs, info = env.reset(seed=seed)
        done = False
        while not done:
            action = greedy_action(agent, obs, device)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
        revenues_a.append(info["revenue"][0])
        revenues_b.append(info["revenue"][1])
        if logger is not None:
            logger.evaluation(f"greedy_vs_fixed_{args.fixed_fare}", seed, info["revenue"],
                              length=info["day"], load_factor=info["load_factor"])
    return float(np.mean(revenues_a)), float(np.mean(revenues_b))


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cpu")

    envs = gym.vector.SyncVectorEnv(
        [lambda: FixedOpponentEnv(fixed_fare=args.fixed_fare, experiment=args.experiment,
                                   market=Market(capacity=args.capacity))
         for _ in range(args.num_envs)]
    )
    for sub_env in envs.envs:
        sub_env.game.horizon = args.horizon

    agent = ActorCritic().to(device)
    optimizer = optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5)
    logger = create_experiment_logger(
        envs.envs[0].game, f"ppo_fixed_{args.fixed_fare}", args.seed, dict(vars(args), gamma=GAMMA),
        [agent], log_dir=args.log_dir, config_name=args.config_name,
    )

    batch_size = args.num_envs * args.num_steps
    num_updates = max(1, args.total_timesteps // batch_size)

    obs_buf = np.zeros((args.num_steps, args.num_envs, 5), dtype=np.float32)
    actions_buf = np.zeros((args.num_steps, args.num_envs), dtype=np.int64)
    logprobs_buf = np.zeros((args.num_steps, args.num_envs), dtype=np.float32)
    rewards_buf = np.zeros((args.num_steps, args.num_envs), dtype=np.float32)
    dones_buf = np.zeros((args.num_steps, args.num_envs), dtype=np.float32)
    values_buf = np.zeros((args.num_steps, args.num_envs), dtype=np.float32)
    valid_buf = np.zeros((args.num_steps, args.num_envs), dtype=np.float32)

    # Gymnasium's vector API autoresets on the step AFTER termination: that call ignores
    # whatever action we pass, returns reward 0 and the fresh reset observation, and is not
    # a real environment transition. `prev_done[i]` (carried across the whole run, not just
    # within one rollout) flags exactly that one filler step per env so it can be excluded
    # from every PPO loss below instead of corrupting the policy/value gradient.
    prev_done = np.zeros(args.num_envs, dtype=bool)

    # gymnasium's vector API seeds sub-env i with seed+i, so passing args.seed directly
    # would make consecutive --seed values (as run_seeds.py uses for independent training
    # replicates) share all but one of their per-env demand streams. Deriving num_envs
    # well-separated sub-seeds from args.seed avoids that -- matches VectorAirlineEnv's
    # own independent per-seed RNG in ppo_selfplay.py.
    sub_seeds = np.random.default_rng(args.seed).integers(0, 2**31 - 1, size=args.num_envs).tolist()
    next_obs_np, _ = envs.reset(seed=sub_seeds)
    next_obs = torch.as_tensor(next_obs_np, dtype=torch.float32, device=device)

    ep_return = np.zeros(args.num_envs, dtype=np.float64)
    daily_prices = [[] for _ in range(args.num_envs)]
    recent_episode_revenue = []
    global_step = 0
    start_time = time.time()

    for update in range(1, num_updates + 1):
        if args.anneal_lr:
            frac = 1.0 - (update - 1) / num_updates
            optimizer.param_groups[0]["lr"] = frac * args.learning_rate

        for step in range(args.num_steps):
            global_step += args.num_envs
            obs_buf[step] = next_obs.numpy()
            valid_buf[step] = ~prev_done

            with torch.no_grad():
                action, logprob, _, value = agent.get_action_and_value(next_obs)
            actions_buf[step] = action.numpy()
            logprobs_buf[step] = logprob.numpy()
            values_buf[step] = value.numpy()

            next_obs_np, reward, terminated, truncated, info = envs.step(action.numpy())
            done = np.logical_or(terminated, truncated)
            rewards_buf[step] = reward / REWARD_SCALE  # training signal only; logging below stays in real dollars
            dones_buf[step] = done

            ep_return += reward
            for i in range(args.num_envs):
                if prev_done[i]:
                    continue  # Vector autoreset did not execute a pricing action.
                daily_prices[i].append(info["prices"][i])
                if done[i]:
                    recent_episode_revenue.append(ep_return[i])
                    ep_return[i] = 0.0
                    logger.episode(info["revenue"][i], length=info["day"][i], load_factor=info["load_factor"][i],
                                   action_stats=summarize_posted_actions(daily_prices[i], envs.envs[i].game.fares))
                    daily_prices[i].clear()

            prev_done = done
            next_obs = torch.as_tensor(next_obs_np, dtype=torch.float32, device=device)

        with torch.no_grad():
            next_value = agent.get_value(next_obs).numpy()

        advantages, returns = compute_gae(rewards_buf, values_buf, dones_buf, next_value,
                                           gamma=GAMMA, gae_lambda=args.gae_lambda)

        valid_mask = valid_buf.reshape(-1) > 0.5
        b_obs = obs_buf.reshape(-1, 5)[valid_mask]
        b_actions = actions_buf.reshape(-1)[valid_mask]
        b_logprobs = logprobs_buf.reshape(-1)[valid_mask]
        b_values = values_buf.reshape(-1)[valid_mask]
        b_advantages = advantages.reshape(-1)[valid_mask]
        b_returns = returns.reshape(-1)[valid_mask]

        ent_coef = entropy_schedule(update, num_updates, args.ent_coef_start,
                                     args.ent_coef_floor, args.ent_coef_floor_frac)
        mean_loss = ppo_update(agent, optimizer, b_obs, b_actions, b_logprobs, b_values,
                                b_advantages, b_returns, ent_coef, args, device)

        if len(b_obs):
            logger.update("A", mean_loss=mean_loss, lr=optimizer.param_groups[0]["lr"], rollout=update)

        if update % args.log_every == 0 or update == num_updates:
            mean_rev = float(np.mean(recent_episode_revenue)) if recent_episode_revenue else float("nan")
            elapsed = time.time() - start_time
            print(f"update {update}/{num_updates} | step {global_step} | "
                  f"mean_episode_revenue_A={mean_rev:.1f} | loss={mean_loss:.3f} | "
                  f"ent_coef={ent_coef:.5f} | sps={global_step / max(elapsed, 1e-6):.0f}")
            recent_episode_revenue = []

    envs.close()

    rev_a, rev_b = evaluate(agent, args, device, args.eval_seeds, logger=logger)
    print(f"\nHeld-out eval ({args.eval_seeds} seeds, greedy policy): "
          f"A(PPO)={rev_a:.1f} vs B(${args.fixed_fare} fixed)={rev_b:.1f} "
          f"| advantage A-B={rev_a - rev_b:.1f}")

    checkpoint = args.checkpoint or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "checkpoints",
        f"ppo_fixed_{args.experiment}_{args.fixed_fare}.pt")
    def save(folder):
        torch.save({"kind": "ppo", "state_dict": agent.state_dict(), "args": vars(args)},
                   folder / "agent_a.pt")

    save_final_models(logger, save, {"agent_a.pt": checkpoint})
    print(f"Saved checkpoint to {checkpoint}")


if __name__ == "__main__":
    main()
