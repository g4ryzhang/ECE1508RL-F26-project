"""DQN pricing agent for the two-airline game. Contains the agent only, no market model.

How the environment code should use it (one agent per airline):

    agent = DQNAgent(env)                              # reads settings from the env
    for episode in range(N):
        ...reset the market...
        for day in range(30):
            s = obs[airline]                           # AirlineEnv already normalizes it
            a = agent.act(s, episode)                   # index into prices
            ...environment sells tickets at agent.prices[a] ...
            s2 = agent.make_state(day + 1, ...)
            # done is true for this airline on sellout, even if its rival continues.
            agent.remember(s, a, reward, s2, done)
            # Do not store later transitions while this airline is inactive.
        agent.end_episode(episode)                      # learning happens here
"""
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path

class QNetwork(nn.Module):
    """Maps a state to one Q-value (expected future revenue) for each price.

    The two hidden layers of 64 neurons follow Appendix B.2 (p. 18) and
    Table 2 (p. 19, ``Network layer sizes: [64, 64]``) of:
    https://arxiv.org/pdf/2410.18871
    """

    def __init__(self, state_dim, n_actions, hidden_sizes=(32, 32)):
        """Build a ReLU MLP with configurable hidden-layer widths."""
        super().__init__()
        hidden_sizes = tuple(int(size) for size in hidden_sizes)
        if not hidden_sizes or any(size <= 0 for size in hidden_sizes):
            raise ValueError("hidden_sizes must contain positive integers")
        layers = []
        input_size = state_dim
        for output_size in hidden_sizes:
            layers.extend((nn.Linear(input_size, output_size), nn.ReLU()))
            input_size = output_size
        layers.append(nn.Linear(input_size, n_actions))
        self.net = nn.Sequential(*layers)

    def forward(self, state):
        """Returns the Q-values for a state or a batch of states."""
        return self.net(state)


class ReplayBuffer:
    """Stores past experience so training can use random, less correlated samples."""

    def __init__(self, state_dim, size=200_000, seed=None):
        """Pre-allocates fixed-size arrays."""
        self.s = np.zeros((size, state_dim), np.float32)
        self.s2 = np.zeros((size, state_dim), np.float32)
        self.a = np.zeros(size, np.int64)
        self.r = np.zeros(size, np.float32)
        self.done = np.zeros(size, np.float32)
        self.size, self.n, self.ptr = size, 0, 0
        self.rng = np.random.default_rng(seed)

    def add(self, s, a, r, s2, done):
        """Saves one transition, overwriting the oldest when full."""
        k = self.ptr
        self.s[k], self.a[k], self.r[k], self.s2[k], self.done[k] = s, a, r, s2, done
        self.ptr = (k + 1) % self.size
        self.n = min(self.n + 1, self.size)

    def sample(self, batch_size):
        """Draws a random batch of transitions as tensors."""
        k = self.rng.integers(0, self.n, batch_size)
        return [torch.from_numpy(x[k]) for x in (self.s, self.a, self.r, self.s2, self.done)]


class DQNAgent:
    """One airline's learner: chooses prices, remembers outcomes and improves."""

    def __init__(self, env, total_episodes=50_000, gamma=1.0, lr=1e-3, seed=None,
                 hidden_sizes=(32, 32), batch_size=64, gradient_clip=25.0):
        """Creates an agent using settings read from AirlineEnv or FixedOpponentEnv."""
        game = getattr(env, "game", env)
        observation_space = game.observation_space
        action_space = game.action_space
        if hasattr(observation_space, "spaces"):  # Joint AirlineEnv tuple spaces.
            observation_space = observation_space[0]
        if hasattr(action_space, "spaces"):
            action_space = action_space[0]

        if len(observation_space.shape) != 1:
            raise ValueError("DQNAgent requires a one-dimensional observation space")
        if not hasattr(action_space, "n"):
            raise ValueError("DQNAgent requires a discrete action space")
        if not hasattr(game, "fares") or not hasattr(game, "market"):
            raise TypeError("env must be an AirlineEnv or FixedOpponentEnv")

        self.state_dim = observation_space.shape[0]
        self.prices = list(game.fares)
        if action_space.n != len(self.prices):
            raise ValueError("environment action count does not match its fare grid")
        self.total_episodes = total_episodes
        self.gamma = gamma
        self.hidden_sizes = tuple(int(size) for size in hidden_sizes)
        self.batch_size = int(batch_size)
        self.gradient_clip = float(gradient_clip)
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if not np.isfinite(self.gradient_clip) or self.gradient_clip <= 0:
            raise ValueError("gradient_clip must be positive and finite")
        self.capacity = game.market.capacity
        self.horizon = game.horizon
        self.rng = np.random.default_rng(seed)
        if seed is not None:
            torch.manual_seed(seed)
        self.q = QNetwork(self.state_dim, action_space.n, self.hidden_sizes)
        self.target = QNetwork(self.state_dim, action_space.n, self.hidden_sizes)
        self.sync_target()
        self.opt = torch.optim.Adam(self.q.parameters(), lr=lr, eps=1e-3)
        self.buffer = ReplayBuffer(self.state_dim, seed=seed)
        self.diagnostics = []

    def make_state(self, day, my_seats, rival_seats, my_last_price, rival_last_price):
        """Builds the same normalized observation returned by AirlineEnv."""
        top = max(self.prices)
        scale = lambda p: 0.0 if p is None else p / top
        return np.array([day / self.horizon, my_seats / self.capacity,
                         rival_seats / self.capacity,
                         scale(my_last_price), scale(rival_last_price)], np.float32)

    def epsilon(self, episode):
        """Exploration rate: decays exponentially from 1.0 to 0.015."""
        return 0.015 ** (episode / self.total_episodes)

    def act(self, state, episode=0, greedy=False):
        """Epsilon-greedy choice of a price index. Set greedy=True for evaluation."""
        state = np.asarray(state, dtype=np.float32)
        if state.shape != (self.state_dim,):
            raise ValueError(f"state must have shape ({self.state_dim},), got {state.shape}")
        if not greedy and self.rng.random() < self.epsilon(episode):
            return int(self.rng.integers(len(self.prices)))
        with torch.no_grad():
            return int(self.q(torch.from_numpy(state)).argmax())

    def remember(self, state, action, reward, next_state, done):
        """Stores one AirlineEnv transition, scaling its dollar reward for learning."""
        scaled_reward = reward / (max(self.prices) * self.capacity)
        self.buffer.add(state, action, scaled_reward, next_state, done)

    def learn(self, batch_size=None):
        """One gradient step towards r + gamma * max Q_target(next state)."""
        batch_size = self.batch_size if batch_size is None else batch_size
        if self.buffer.n < batch_size:
            return None
        s, a, r, s2, done = self.buffer.sample(batch_size)
        predicted = self.q(s).gather(1, a[:, None]).squeeze(1)
        with torch.no_grad():
            # done is used to zero out the target for terminal states, so the network doesn't try to predict beyond the end of the episode.
            target = r + self.gamma * (1 - done) * self.target(s2).max(1).values
        if not torch.isfinite(predicted).all() or not torch.isfinite(target).all():
            raise FloatingPointError("DQN produced non-finite Q-values or targets")
        loss = nn.functional.mse_loss(predicted, target)
        if not torch.isfinite(loss):
            raise FloatingPointError("DQN produced a non-finite loss")
        self.opt.zero_grad()
        loss.backward()
        gradient_norm = nn.utils.clip_grad_norm_(self.q.parameters(), self.gradient_clip)
        if not torch.isfinite(gradient_norm):
            raise FloatingPointError("DQN produced a non-finite gradient norm")
        self.opt.step()
        self.diagnostics.append((loss.item(), float(gradient_norm),
                                 float(predicted.detach().abs().max()),
                                 float(target.detach().abs().max())))
        return loss.item()

    def sync_target(self):
        """Copies the Q-network into the target network to keep targets stable."""
        self.target.load_state_dict(self.q.state_dict())

    def end_episode(self, episode):
        """Return the TD loss when an update runs. Sync the target every 200 episodes."""
        loss = None
        if episode >= self.total_episodes // 10 and episode % 4 == 0:
            loss = self.learn()
        if episode % 200 == 0:
            self.sync_target()
        return loss

    def save(self, path, episode=None):
        """Save network and optimizer state for evaluation or warm-started training."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "q": self.q.state_dict(), "target": self.target.state_dict(),
            "optimizer": self.opt.state_dict(), "episode": episode,
            "prices": self.prices, "state_dim": self.state_dim,
            "hidden_sizes": self.hidden_sizes, "batch_size": self.batch_size,
            "gradient_clip": self.gradient_clip, "capacity": self.capacity,
        }, path)

    def load(self, path, load_optimizer=False):
        """Load a checkpoint into an agent constructed from the same environment."""
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        if checkpoint["prices"] != self.prices or checkpoint["state_dim"] != self.state_dim:
            raise ValueError("checkpoint does not match this environment")
        if tuple(checkpoint.get("hidden_sizes", (64, 64))) != self.hidden_sizes:
            raise ValueError("checkpoint network architecture does not match this agent")
        if checkpoint.get("capacity", self.capacity) != self.capacity:
            raise ValueError("checkpoint capacity does not match this environment")
        self.q.load_state_dict(checkpoint["q"])
        self.target.load_state_dict(checkpoint["target"])
        if load_optimizer:
            self.opt.load_state_dict(checkpoint["optimizer"])
        return checkpoint.get("episode")


if __name__ == "__main__":
    # Smoke test against the real environment's standard single-agent adapter.
    from airline_rl_env.airline_env import FixedOpponentEnv

    env = FixedOpponentEnv(fixed_fare=250, experiment="E4")
    agent = DQNAgent(env, total_episodes=10, seed=0)
    obs, info = env.reset(seed=0)
    learner_active = True
    while True:
        action = agent.act(obs) if learner_active else 0
        next_obs, reward, terminated, truncated, info = env.step(action)
        if learner_active:
            learner_done = terminated or truncated or not info["active"][0]
            agent.remember(obs, action, reward, next_obs, learner_done)
            learner_active = not learner_done
        obs = next_obs
        if terminated or truncated:
            break
    print("OK: stored", agent.buffer.n, "transitions")
