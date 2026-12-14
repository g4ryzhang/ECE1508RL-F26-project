"""Shared PPO building blocks: actor-critic network, GAE, the minibatch update
step, and a couple of small helpers/constants used by both ppo_fixed.py and
ppo_selfplay.py.

Each script's rollout-collection loop (how transitions get gathered, which
differs meaningfully between a single learner vs. a stationary opponent and
two learners updating each other's environment) is intentionally kept
duplicated and readable top-to-bottom, CleanRL-style. But the PPO minibatch
update itself is pure tensor math, identical in both settings -- keeping one
copy here means a fix only has to happen once.

Hyperparameters here follow the reference paper's PPO specification
(temp/Note.md section 5) as the common baseline for every experiment (E1-E4),
so that E1-vs-E2-vs-E3 comparisons differ only in the environment's demand
model, not also in how training was tuned. Per-experiment deltas (e.g. a
larger total-timesteps budget for a harder experiment) should be documented
at the point they're set, not silently baked in here.
"""
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

GAMMA = 1.0  # README: undiscounted revenue is the objective; episodes are always finite-horizon.
EVAL_SEED_OFFSET = 10_000  # held-out eval seeds start here, disjoint from any reasonable training --seed.

REWARD_SCALE = 100 * 450  # Market().capacity x AirlineEnv.fares[-1]: a safe upper bound on any
# single day's revenue for one airline (selling its entire remaining capacity at the top fare).
# The paper normalizes rewards to [0, 1] via min/max possible reward; this is the equivalent
# bound for our default Market(). Normalizing by it is what makes the paper's combined
# (non-separated) gradient clipping safe here -- see ppo_update's clip_grad_norm_ call.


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

    def get_action_and_value(self, obs, action=None, generator=None):
        """`generator`: an optional torch.Generator for sampling. In self-play,
        both agents' action sampling otherwise draws from the SAME ambient
        default generator in a fixed per-step call order (agent A always
        before agent B) for the entire run -- confirmed by controlled testing
        (fare_wars/asymmetry_investigation.py) to produce a persistent,
        seed-independent revenue advantage for whichever agent is sampled
        first, unrelated to network initialization order or environment
        symmetry. Passing each agent its own generator removes this.
        """
        logits = self.actor(obs)
        dist = Categorical(logits=logits)
        if action is None:
            if generator is not None:
                action = torch.multinomial(dist.probs, 1, generator=generator).squeeze(-1)
            else:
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
    return a greedy policy callable, obs -> action index in [0, 14].
    """
    agent = ActorCritic().to(device)
    agent.load_state_dict(checkpoint["state_dict"])
    agent.eval()
    return lambda obs: greedy_action(agent, obs, device)


def entropy_schedule(update, num_updates, start=0.03, floor=1e-4, floor_frac=0.75):
    """Exponential decay from `start` to `floor`, reaching the floor at
    `floor_frac` of the way through training (temp/Note.md section 5):

        ent_coef(e) = max(floor, start * (floor / start) ** (e / (floor_frac * E)))

    `update` is the 1-indexed update/episode counter training loops already
    use; `num_updates` is the total planned for this run (E). Tie this to the
    real training length -- a run that's shortened or extended should pass
    its own `num_updates` so the schedule stretches with it.
    """
    progress = (update - 1) / max(1, floor_frac * num_updates)
    return max(floor, start * (floor / start) ** progress)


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


def ppo_update(agent, optimizer, obs, actions, logprobs, values, advantages, returns, ent_coef, args, device,
               rng=None):
    """One PPO update (several epochs of clipped-surrogate minibatch SGD) over a
    single agent's already-flattened, already-valid-masked rollout.

    `values` are the pre-update value estimates from rollout time (needed for
    clipped value loss, below). `ent_coef` is passed explicitly rather than
    read from `args` because it follows `entropy_schedule` above and changes
    every update. `args` otherwise only needs clip_coef, vf_coef,
    max_grad_norm, update_epochs and num_minibatches -- both training
    scripts' argparse CLIs define all five with the same names and meaning.

    `rng`: an optional np.random.Generator for minibatch shuffling. In
    self-play, both agents' updates otherwise shuffle via the SAME ambient
    global numpy RNG, agent A's update always running (and consuming from
    that shared state) before agent B's -- part of the same shared-RNG bug as
    `ActorCritic.get_action_and_value`'s `generator` parameter; see there.

    Returns the mean loss over every minibatch in this update (not just the
    last one), which is what's worth logging: any single minibatch's loss
    swings wildly update to update and isn't representative on its own.
    """
    obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device)
    actions_t = torch.as_tensor(actions, dtype=torch.long, device=device)
    logprobs_t = torch.as_tensor(logprobs, dtype=torch.float32, device=device)
    values_t = torch.as_tensor(values, dtype=torch.float32, device=device)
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
        (rng.shuffle if rng is not None else np.random.shuffle)(idxs)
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

            # Clipped value loss: the update can't move the value estimate for a
            # transition by more than clip_coef in one step, same spirit as the
            # policy clip above -- matches the paper's "value loss, with clipping".
            v_unclipped = (newvalue - returns_t[mb]) ** 2
            v_clipped_pred = values_t[mb] + torch.clamp(
                newvalue - values_t[mb], -args.clip_coef, args.clip_coef)
            v_clipped = (v_clipped_pred - returns_t[mb]) ** 2
            v_loss = 0.5 * torch.max(v_unclipped, v_clipped).mean()

            entropy_loss = entropy.mean()
            loss = pg_loss - ent_coef * entropy_loss + args.vf_coef * v_loss

            optimizer.zero_grad()
            loss.backward()
            # Combined clip (matches the paper): safe here because rewards are
            # normalized by REWARD_SCALE before training (see the training scripts),
            # which keeps the value loss gradient from dwarfing the policy gradient --
            # verified empirically (actor/critic gradient norms became comparable,
            # vs. a ~10^5x imbalance under raw dollar-scale rewards).
            nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
            optimizer.step()

            loss_sum += loss.item()
            loss_count += 1
    return loss_sum / loss_count
