"""Stage 2: self-play PPO -- two independent agents (airlines A and B) learn
simultaneously against each other through the joint AirlineEnv API.

Each airline keeps its own network, optimizer and rollout buffer (per the
airline_env README's guidance for independent learners). The PPO network,
GAE and minibatch-update math live in common.py, shared with ppo_fixed.py
since that part is identical either way; everything here -- the
VectorAirlineEnv wrapper, and how rollouts get collected for two
co-adapting learners including the per-agent sellout mask in RolloutBuffer
-- is specific to self-play and kept readable top-to-bottom, CleanRL-style.

    python ppo_selfplay.py --experiment E3 --total-timesteps 400000
"""
import argparse
import os
import random
import sys
import time

import numpy as np
import torch
import torch.optim as optim

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from airline_env import AirlineEnv, Market  # noqa: E402
from logger.airline_logging import add_logging_args, create_experiment_logger, save_final_models  # noqa: E402

from common import (ActorCritic, EVAL_SEED_OFFSET, GAMMA, compute_gae,  # noqa: E402
                     greedy_action, ppo_update)


class VectorAirlineEnv:
    """Batches `num_envs` independent AirlineEnv games, stepped in lockstep.

    AirlineEnv is a plain Python class (not a gym.Env), so gymnasium.vector
    doesn't apply. Unlike gymnasium's default vector "next-step" autoreset
    (where a finished sub-env needs one extra step() call to actually reset,
    producing a dummy filler transition that must later be masked out), this
    resets a finished sub-env immediately, inside the SAME step() call that
    reports its termination: the real final reward/terminated flag for that
    call is reported correctly, and the observation returned for the next
    step is already the fresh reset observation. No filler-step masking is
    needed for joint-episode boundaries.

    Per-agent sellout before day 30 is a different, environment-intrinsic
    situation (the joint episode keeps running for the other airline) and is
    NOT resolved here -- `step()` returns each agent's own `active` flag as
    of that step precisely so callers (see RolloutBuffer below) can track it
    and stop feeding that agent's transitions into its own buffer once it
    goes inactive, per the airline_env README's guidance for independent
    learners.
    """

    def __init__(self, num_envs, experiment="E3", market=Market(), seed=0):
        self.num_envs = num_envs
        self.envs = [AirlineEnv(experiment, market) for _ in range(num_envs)]
        self._reset_rng = np.random.default_rng(seed)
        self.action_space = self.envs[0].action_space[0]
        self.observation_space = self.envs[0].observation_space[0]

    def _next_seed(self):
        return int(self._reset_rng.integers(0, 2**31 - 1))

    def reset(self, seed=None):
        if seed is not None:
            self._reset_rng = np.random.default_rng(seed)
        obs_a = np.zeros((self.num_envs, 5), dtype=np.float32)
        obs_b = np.zeros((self.num_envs, 5), dtype=np.float32)
        infos = []
        for i, env in enumerate(self.envs):
            (oa, ob), info = env.reset(seed=self._next_seed())
            obs_a[i], obs_b[i] = oa, ob
            infos.append(info)
        return (obs_a, obs_b), infos

    def step(self, actions_a, actions_b):
        """actions_a/actions_b: int arrays of shape (num_envs,), one fare index each.

        Returns (obs_a, obs_b), rewards (num_envs, 2), active (num_envs, 2),
        dones (num_envs,), infos (list of per-env info dicts). `active` and
        `infos` reflect the step just taken, before any autoreset.
        """
        obs_a = np.zeros((self.num_envs, 5), dtype=np.float32)
        obs_b = np.zeros((self.num_envs, 5), dtype=np.float32)
        rewards = np.zeros((self.num_envs, 2), dtype=np.float32)
        active = np.zeros((self.num_envs, 2), dtype=bool)
        dones = np.zeros(self.num_envs, dtype=bool)
        infos = []
        for i, env in enumerate(self.envs):
            (oa, ob), (ra, rb), terminated, truncated, info = env.step(
                int(actions_a[i]), int(actions_b[i]))
            rewards[i] = (ra, rb)
            active[i] = info["active"]
            dones[i] = terminated or truncated
            infos.append(info)
            if dones[i]:
                (oa, ob), _reset_info = env.reset(seed=self._next_seed())
            obs_a[i], obs_b[i] = oa, ob
        return (obs_a, obs_b), rewards, active, dones, infos

    def close(self):
        for env in self.envs:
            env.close()


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment", choices=["E1", "E2", "E3", "E4"], default="E3")
    p.add_argument("--total-timesteps", type=int, default=400_000)
    p.add_argument("--num-envs", type=int, default=16)
    p.add_argument("--num-steps", type=int, default=30, help="rollout length per env per update")
    p.add_argument("--learning-rate", type=float, default=3e-4)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip-coef", type=float, default=0.2)
    p.add_argument("--ent-coef", type=float, default=0.01)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--update-epochs", type=int, default=4)
    p.add_argument("--num-minibatches", type=int, default=4)
    p.add_argument("--anneal-lr", dest="anneal_lr", action="store_true", default=True)
    p.add_argument("--no-anneal-lr", dest="anneal_lr", action="store_false")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--eval-seeds", type=int, default=50)
    add_logging_args(p)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--checkpoint-a", default=None)
    p.add_argument("--checkpoint-b", default=None)
    return p.parse_args()


def evaluate(agent_a, agent_b, args, device, n_seeds, *, logger=None):
    """Deterministic (argmax) head-to-head evaluation on held-out seeds."""
    env = AirlineEnv(args.experiment, Market())
    revenue, gaps, load = [], [], []
    for seed in range(EVAL_SEED_OFFSET, EVAL_SEED_OFFSET + n_seeds):
        obs, info = env.reset(seed=seed)
        done = False
        prices = []
        while not done:
            a = greedy_action(agent_a, obs[0], device) if info["active"][0] else 0
            b = greedy_action(agent_b, obs[1], device) if info["active"][1] else 0
            obs, rewards, terminated, truncated, info = env.step(a, b)
            prices.append(info["prices"])
            done = terminated or truncated
        revenue.append(info["revenue"])
        load.append(info["load_factor"])
        if logger is not None:
            logger.evaluation("self_play_greedy", seed, info["revenue"],
                              length=info["day"], load_factor=info["load_factor"])
        gaps.extend(abs(x - y) for x, y in prices if x is not None and y is not None)
    revenue = np.array(revenue)
    load = np.array(load)
    return dict(
        revenue_a=float(revenue[:, 0].mean()), revenue_b=float(revenue[:, 1].mean()),
        load_a=float(load[:, 0].mean()), load_b=float(load[:, 1].mean()),
        mean_abs_gap=float(np.mean(gaps)) if gaps else float("nan"),
    )


class RolloutBuffer:
    """Per-agent rollout storage with the per-agent-sellout validity mask."""

    def __init__(self, num_steps, num_envs):
        shape = (num_steps, num_envs)
        self.obs = np.zeros(shape + (5,), dtype=np.float32)
        self.actions = np.zeros(shape, dtype=np.int64)
        self.logprobs = np.zeros(shape, dtype=np.float32)
        self.rewards = np.zeros(shape, dtype=np.float32)
        self.values = np.zeros(shape, dtype=np.float32)
        self.dones = np.zeros(shape, dtype=np.float32)   # terminal for THIS agent (own sellout or episode end)
        self.valid = np.zeros(shape, dtype=np.float32)   # False while skipping this agent's post-sellout steps
        # Sticky per-env flag: has this agent already gone inactive earlier in the current,
        # still-running episode? Reset to False whenever the joint episode (auto)resets.
        self.prev_inactive = np.zeros(num_envs, dtype=bool)

    def flatten_valid(self, advantages, returns):
        mask = self.valid.reshape(-1) > 0.5
        return (self.obs.reshape(-1, 5)[mask], self.actions.reshape(-1)[mask],
                self.logprobs.reshape(-1)[mask], advantages.reshape(-1)[mask],
                returns.reshape(-1)[mask])


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cpu")

    env = VectorAirlineEnv(args.num_envs, experiment=args.experiment, seed=args.seed)

    agent_a = ActorCritic().to(device)
    agent_b = ActorCritic().to(device)  # sequential draws from the same RNG stream, so already != agent_a
    optimizer_a = optim.Adam(agent_a.parameters(), lr=args.learning_rate, eps=1e-5)
    optimizer_b = optim.Adam(agent_b.parameters(), lr=args.learning_rate, eps=1e-5)
    logger = create_experiment_logger(
        env.envs[0], "ppo_selfplay", args.seed, dict(vars(args), gamma=GAMMA),
        [agent_a, agent_b], log_dir=args.log_dir, config_name=args.config_name,
    )

    batch_size = args.num_envs * args.num_steps
    num_updates = max(1, args.total_timesteps // batch_size)

    buf_a = RolloutBuffer(args.num_steps, args.num_envs)
    buf_b = RolloutBuffer(args.num_steps, args.num_envs)

    (obs_a_np, obs_b_np), _infos = env.reset(seed=args.seed)
    obs_a = torch.as_tensor(obs_a_np, dtype=torch.float32, device=device)
    obs_b = torch.as_tensor(obs_b_np, dtype=torch.float32, device=device)

    ep_revenue = np.zeros((args.num_envs, 2), dtype=np.float64)
    recent_revenue = []
    global_step = 0
    start_time = time.time()

    for update in range(1, num_updates + 1):
        if args.anneal_lr:
            frac = 1.0 - (update - 1) / num_updates
            optimizer_a.param_groups[0]["lr"] = frac * args.learning_rate
            optimizer_b.param_groups[0]["lr"] = frac * args.learning_rate

        for step in range(args.num_steps):
            global_step += args.num_envs
            buf_a.obs[step], buf_b.obs[step] = obs_a.numpy(), obs_b.numpy()
            buf_a.valid[step] = ~buf_a.prev_inactive
            buf_b.valid[step] = ~buf_b.prev_inactive

            with torch.no_grad():
                action_a, logprob_a, _, value_a = agent_a.get_action_and_value(obs_a)
                action_b, logprob_b, _, value_b = agent_b.get_action_and_value(obs_b)
            buf_a.actions[step], buf_a.logprobs[step], buf_a.values[step] = (
                action_a.numpy(), logprob_a.numpy(), value_a.numpy())
            buf_b.actions[step], buf_b.logprobs[step], buf_b.values[step] = (
                action_b.numpy(), logprob_b.numpy(), value_b.numpy())

            (obs_a_np, obs_b_np), rewards, active, dones, infos = env.step(
                action_a.numpy(), action_b.numpy())
            buf_a.rewards[step], buf_b.rewards[step] = rewards[:, 0], rewards[:, 1]
            # Terminal for THIS agent: it just went inactive (sold out), or the whole episode ended.
            buf_a.dones[step] = (~active[:, 0]) | dones
            buf_b.dones[step] = (~active[:, 1]) | dones

            ep_revenue += rewards
            for i in range(args.num_envs):
                if dones[i]:
                    recent_revenue.append(tuple(ep_revenue[i]))
                    logger.episode(ep_revenue[i], length=infos[i]["day"], load_factor=infos[i]["load_factor"])
                    ep_revenue[i] = 0.0

            buf_a.prev_inactive = np.where(dones, False, ~active[:, 0])
            buf_b.prev_inactive = np.where(dones, False, ~active[:, 1])

            obs_a = torch.as_tensor(obs_a_np, dtype=torch.float32, device=device)
            obs_b = torch.as_tensor(obs_b_np, dtype=torch.float32, device=device)

        with torch.no_grad():
            next_value_a = agent_a.get_value(obs_a).numpy()
            next_value_b = agent_b.get_value(obs_b).numpy()

        adv_a, ret_a = compute_gae(buf_a.rewards, buf_a.values, buf_a.dones, next_value_a,
                                    gamma=GAMMA, gae_lambda=args.gae_lambda)
        adv_b, ret_b = compute_gae(buf_b.rewards, buf_b.values, buf_b.dones, next_value_b,
                                    gamma=GAMMA, gae_lambda=args.gae_lambda)

        # Each flatten_valid(...) call returns (obs, actions, logprobs, advantages, returns)
        # for exactly this agent's kept (non-skipped) transitions -- unpacked straight into
        # ppo_update's matching positional args.
        loss_a = ppo_update(agent_a, optimizer_a, *buf_a.flatten_valid(adv_a, ret_a), args, device)
        loss_b = ppo_update(agent_b, optimizer_b, *buf_b.flatten_valid(adv_b, ret_b), args, device)
        for role, loss, buf, optimizer in (("A", loss_a, buf_a, optimizer_a),
                                           ("B", loss_b, buf_b, optimizer_b)):
            if buf.valid.any():
                logger.update(role, mean_loss=loss, lr=optimizer.param_groups[0]["lr"],
                              rollout=update, training_env_steps=global_step)

        if update % args.log_every == 0 or update == num_updates:
            if recent_revenue:
                mean_rev = np.mean(recent_revenue, axis=0)
            else:
                mean_rev = (float("nan"), float("nan"))
            elapsed = time.time() - start_time
            print(f"update {update}/{num_updates} | step {global_step} | "
                  f"mean_episode_revenue A={mean_rev[0]:.1f} B={mean_rev[1]:.1f} | "
                  f"loss_a={loss_a:.3f} loss_b={loss_b:.3f} | "
                  f"sps={global_step / max(elapsed, 1e-6):.0f}")
            recent_revenue = []

    env.close()

    stats = evaluate(agent_a, agent_b, args, device, args.eval_seeds, logger=logger)
    print(f"\nHeld-out self-play eval ({args.eval_seeds} seeds, greedy policies): "
          f"A={stats['revenue_a']:.1f} B={stats['revenue_b']:.1f} "
          f"| load A={stats['load_a']:.2f} B={stats['load_b']:.2f} "
          f"| mean |fare gap|={stats['mean_abs_gap']:.1f}")

    ckpt_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    path_a = args.checkpoint_a or os.path.join(ckpt_dir, f"ppo_selfplay_{args.experiment}_A.pt")
    path_b = args.checkpoint_b or os.path.join(ckpt_dir, f"ppo_selfplay_{args.experiment}_B.pt")
    def save(folder):
        for filename, agent in (("agent_a.pt", agent_a), ("agent_b.pt", agent_b)):
            torch.save({"kind": "ppo", "state_dict": agent.state_dict(), "args": vars(args)},
                       folder / filename)

    save_final_models(logger, save, {"agent_a.pt": path_a, "agent_b.pt": path_b})
    print(f"Saved checkpoints to {path_a} and {path_b}")


if __name__ == "__main__":
    main()
