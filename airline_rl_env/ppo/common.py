"""Shared PPO building blocks: actor-critic network, GAE, the minibatch update
step, and a couple of small helpers/constants used by both ppo_fixed.py and
ppo_selfplay.py.

Each script's rollout-collection loop (how transitions get gathered, which
differs meaningfully between a single learner vs. a stationary opponent and
two learners updating each other's environment) is intentionally kept
duplicated and readable top-to-bottom, CleanRL-style. But the PPO minibatch
update itself is pure tensor math, identical in both settings -- keeping one
copy here means a fix (e.g. the NaN-std and gradient-domination issues this
implementation hit during testing) only has to happen once.
"""
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

GAMMA = 1.0  # README: undiscounted revenue is the objective; episodes are always finite-horizon.
EVAL_SEED_OFFSET = 10_000  # held-out eval seeds start here, disjoint from any reasonable training --seed.


def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


class ActorCritic(nn.Module):
    """MLP actor-critic for the airline env's 5-dim observation, 15-way discrete action."""

    def __init__(self, obs_dim=5, n_actions=15, hidden=64):
        super().__init__()
        self.critic = nn.Sequential(
            layer_init(nn.Linear(obs_dim, hidden)), nn.Tanh(),
            layer_init(nn.Linear(hidden, hidden)), nn.Tanh(),
            layer_init(nn.Linear(hidden, 1), std=1.0),
        )
        self.actor = nn.Sequential(
            layer_init(nn.Linear(obs_dim, hidden)), nn.Tanh(),
            layer_init(nn.Linear(hidden, hidden)), nn.Tanh(),
            layer_init(nn.Linear(hidden, n_actions), std=0.01),
        )

    def get_value(self, obs):
        return self.critic(obs).squeeze(-1)

    def get_action_and_value(self, obs, action=None):
        logits = self.actor(obs)
        dist = Categorical(logits=logits)
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action), dist.entropy(), self.critic(obs).squeeze(-1)


def greedy_action(agent, obs, device=torch.device("cpu")):
    """Argmax fare index under the trained policy, for deterministic evaluation."""
    with torch.no_grad():
        t_obs = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
        return int(agent.actor(t_obs).argmax(dim=-1).item())


def load_ppo_checkpoint(checkpoint, device=torch.device("cpu")):
    """Build an ActorCritic from a checkpoint dict (as saved by ppo_fixed.py /
    ppo_selfplay.py: {"kind": "ppo", "state_dict": ..., "args": ...}) and
    return a greedy policy callable, obs -> action index in [0, 14]. This is
    the one place PPO-specific checkpoint loading lives, so
    experiments/policy.py's dispatch-by-kind logic can stay generic.
    """
    agent = ActorCritic().to(device)
    agent.load_state_dict(checkpoint["state_dict"])
    agent.eval()
    return lambda obs: greedy_action(agent, obs, device)


def compute_gae(rewards, values, dones, next_value, gamma=1.0, gae_lambda=0.95):
    """Standard GAE(lambda). rewards/values/dones have shape (T, N); next_value is (N,).

    `dones[t, n]` marks the transition at step t as terminal for stream n -
    either the episode truly ended there, or (self-play) that agent sold out
    on day t. The bootstrap from t+1 is zeroed out exactly at those steps, and
    no further transitions should be appended to a stream after its own
    terminal step until its episode is reset.
    """
    T, N = rewards.shape
    advantages = np.zeros_like(rewards)
    last_gae = np.zeros(N)
    next_values = np.concatenate([values[1:], next_value[None, :]], axis=0)
    for t in reversed(range(T)):
        mask = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_values[t] * mask - values[t]
        last_gae = delta + gamma * gae_lambda * mask * last_gae
        advantages[t] = last_gae
    returns = advantages + values
    return advantages, returns


def ppo_update(agent, optimizer, obs, actions, logprobs, advantages, returns, args, device):
    """One PPO update (several epochs of clipped-surrogate minibatch SGD) over a
    single agent's already-flattened, already-valid-masked rollout.

    `args` only needs clip_coef, ent_coef, vf_coef, max_grad_norm, update_epochs
    and num_minibatches -- both training scripts' argparse CLIs define all six
    with the same names and meaning. Returns the mean loss over every
    minibatch in this update (not just the last one), which is what's worth
    logging: any single minibatch's loss swings wildly update to update and
    isn't representative on its own.
    """
    obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device)
    actions_t = torch.as_tensor(actions, dtype=torch.long, device=device)
    logprobs_t = torch.as_tensor(logprobs, dtype=torch.float32, device=device)
    advantages_t = torch.as_tensor(advantages, dtype=torch.float32, device=device)
    returns_t = torch.as_tensor(returns, dtype=torch.float32, device=device)

    n = obs_t.shape[0]
    if n == 0:
        # Every transition in this window was masked out for this agent -- possible if
        # --num-steps doesn't divide evenly into the env's 30-day horizon, so an update
        # window can land entirely inside a stretch where this agent is already inactive
        # (see the per-agent sellout masking in ppo_selfplay.py's RolloutBuffer). Nothing
        # to learn from; skip the update rather than dividing by zero below.
        return float("nan")
    minibatch_size = max(1, n // args.num_minibatches)
    idxs = np.arange(n)
    loss_sum, loss_count = 0.0, 0

    for _epoch in range(args.update_epochs):
        np.random.shuffle(idxs)
        for start in range(0, n, minibatch_size):
            mb = idxs[start:start + minibatch_size]
            _, newlogprob, entropy, newvalue = agent.get_action_and_value(obs_t[mb], actions_t[mb])
            ratio = (newlogprob - logprobs_t[mb]).exp()

            mb_adv = advantages_t[mb]
            # unbiased=False: torch's default (Bessel-corrected) std is NaN for a
            # 1-sample minibatch, which then poisons every later update irreversibly.
            mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std(unbiased=False) + 1e-8)

            pg_loss1 = -mb_adv * ratio
            pg_loss2 = -mb_adv * torch.clamp(ratio, 1 - args.clip_coef, 1 + args.clip_coef)
            pg_loss = torch.max(pg_loss1, pg_loss2).mean()
            v_loss = 0.5 * ((newvalue - returns_t[mb]) ** 2).mean()
            entropy_loss = entropy.mean()
            loss = pg_loss - args.ent_coef * entropy_loss + args.vf_coef * v_loss

            optimizer.zero_grad()
            loss.backward()
            # Clipped separately: revenue (and so the value loss) is ~10^4 in this env,
            # dwarfing the advantage-normalized policy loss. A single combined
            # clip_grad_norm_ over all parameters rescales by the critic's huge norm and
            # crushes the actor's gradient to ~0, silently preventing the policy from
            # ever moving. Clipping each sub-network against its own norm avoids that.
            nn.utils.clip_grad_norm_(agent.actor.parameters(), args.max_grad_norm)
            nn.utils.clip_grad_norm_(agent.critic.parameters(), args.max_grad_norm)
            optimizer.step()

            loss_sum += loss.item()
            loss_count += 1
    return loss_sum / loss_count
