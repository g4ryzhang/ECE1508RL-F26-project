"""Simultaneous two-airline pricing game and a single-agent Gymnasium adapter."""
from dataclasses import dataclass
from math import isfinite
from numbers import Integral

import gymnasium as gym
from gymnasium import spaces
import numpy as np


DAYS_PER_MONTH = 30
DEFAULT_MONTHLY_ARRIVALS = 300


@dataclass(frozen=True)
class Market:
    capacity: int = 100  # per airline (200 300 400)
    arrivals: float = DEFAULT_MONTHLY_ARRIVALS / DAYS_PER_MONTH  # market-wide daily rate
    # (reservation-value parameter, logit scale), both in dollars
    homogeneous: tuple[float, float] = (265., 55.)
    leisure: tuple[float, float] = (180., 40.)
    business: tuple[float, float] = (350., 70.)
    leisure_shares: tuple[float, float, float] = (.8, .5, .2)

    def __post_init__(self):
        if not isinstance(self.capacity, Integral) or self.capacity <= 0:
            raise ValueError("capacity must be a positive integer")
        if not isfinite(self.arrivals) or self.arrivals < 0:
            raise ValueError("arrivals must be finite and nonnegative")
        for v, scale in (self.homogeneous, self.leisure, self.business):
            if not isfinite(v) or not isfinite(scale) or scale <= 0:
                raise ValueError("Use a finite value and a positive finite scale")
        if len(self.leisure_shares) != 3 or not all(0 <= p <= 1 for p in self.leisure_shares):
            raise ValueError("Supply one leisure probability per 10-day phase")


class AirlineEnv:
    """Joint API. All pairs are ordered (A, B). Only feed obs[i] to policy i."""

    horizon = DAYS_PER_MONTH
    fares = tuple(range(100, 451, 25))

    def __init__(self, experiment="E3", market=Market(), *, horizon=None):
        if experiment not in ("E1", "E2", "E3", "E4"):
            raise ValueError("Expected E1, E2, E3 or E4")
        if horizon is not None:
            if isinstance(horizon, bool) or not isinstance(horizon, Integral) or horizon < 1:
                raise ValueError("horizon must be a positive integer")
            self.horizon = horizon
        self.experiment = experiment
        self.market = market
        self.action_space = spaces.Tuple(tuple(spaces.Discrete(len(self.fares)) for _ in range(2)))
        self.observation_space = spaces.Tuple(tuple(
            spaces.Box(0., 1., shape=(5,), dtype=np.float32) for _ in range(2)
        ))
        self._rng = np.random.default_rng()
        self._done = True

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
            self.action_space.seed(seed)
        self.day = 0  # completed days
        self.remaining = np.full(2, self.market.capacity, dtype=float)
        self.revenue = np.zeros(2)
        self._last = np.zeros(2)
        self._done = False
        return self._obs(), self._info()

    def _obs(self):
        x = self.remaining / self.market.capacity
        p = self._last / self.fares[-1]
        return tuple(np.array([self.day / self.horizon, x[i], x[1-i], p[i], p[1-i]],
                              dtype=np.float32) for i in range(2))

    def _info(self):
        return dict(day=self.day, remaining=tuple(self.remaining.tolist()),
                    active=tuple((self.remaining > 0).tolist()),
                    revenue=tuple(self.revenue.tolist()),
                    load_factor=tuple((1 - self.remaining / self.market.capacity).tolist()))

    def _expected_sales(self, prices):
        """E1 fluid demand. Recompute shares when a carrier hits capacity."""
        v, scale = self.market.homogeneous
        utility = np.array([(v - p) / scale for p in prices] + [0.])
        left = self.remaining.copy()
        demand = self.market.arrivals
        while demand > 0 and left.any():
            utility[:2][left <= 0] = -np.inf
            weights = np.exp(utility - utility.max())
            shares = weights[:2] / weights.sum()
            # Number of arrivals before the next sellout.
            limits = np.divide(left, shares, out=np.full(2, np.inf), where=shares > 0)
            batch = min(demand, limits.min())
            left -= batch * shares
            left[limits <= batch] = 0
            demand -= batch
        return self.remaining - left, self.market.arrivals, None

    def _sample_sales(self, prices):
        """One MNL draw per traveller. Reuse the same shocks across paired runs."""
        m = self.market
        n = int(self._rng.poisson(m.arrivals))
        leisure_count = None
        if self.experiment == "E2":
            v, scale = m.homogeneous
        else:
            phase = (self.day % DAYS_PER_MONTH) // 10
            leisure = self._rng.random(n) < m.leisure_shares[phase]
            leisure_count = int(leisure.sum())
            v, scale = np.where(leisure[:, None], m.leisure, m.business).T
            v, scale = v[:, None], scale[:, None]
        # Independent Gumbel shocks implement softmax over A, B and no purchase.
        scores = self._rng.gumbel(size=(n, 3))
        scores[:, :2] += (v - prices) / scale
        left = self.remaining.copy()
        for row in scores:
            if left[0] == 0:
                row[0] = -np.inf
            if left[1] == 0:
                row[1] = -np.inf
            choice = row.argmax()
            if choice < 2:
                left[choice] -= 1
        return self.remaining - left, n, leisure_count

    def step(self, action_a, action_b=None):
        """Accept step(a, b) or step((a, b)). Actions are fare indices."""
        if self._done:
            raise gym.error.ResetNeeded("Call reset() before stepping")
        actions = action_a if action_b is None else (action_a, action_b)
        if not self.action_space.contains(actions):
            raise ValueError("Supply two fare indices in [0, 14]")
        prices = np.array([self.fares[int(i)] for i in actions], dtype=float)
        offered = self.remaining > 0
        if self.experiment == "E1":
            sales, arrivals, leisure = self._expected_sales(prices)
        else:
            sales, arrivals, leisure = self._sample_sales(prices)
        rewards = prices * sales
        self.remaining -= sales
        self.revenue += rewards
        self._last = np.where(offered, prices, 0.)
        self.day += 1
        self._done = self.day == self.horizon or not self.remaining.any()
        info = self._info()
        info.update(prices=tuple(float(p) if active else None for p, active in zip(prices, offered)),
                    sales=tuple(sales.tolist()), arrivals=arrivals, leisure_arrivals=leisure,
                    no_purchase=max(0., float(arrivals - sales.sum())))
        return self._obs(), tuple(rewards.tolist()), self._done, False, info

    def close(self):
        pass


class FixedOpponentEnv(gym.Env):
    """Train airline A with a standard Gymnasium algorithm against fixed B."""
    metadata = {"render_modes": []}

    def __init__(self, fixed_fare=250, experiment="E4", market=Market()):
        self.game = AirlineEnv(experiment, market)
        self.fixed_action = self.game.fares.index(fixed_fare)
        self.action_space = self.game.action_space[0]
        self.observation_space = self.game.observation_space[0]

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        obs, info = self.game.reset(seed=seed, options=options)
        return obs[0], info

    def step(self, action):
        obs, rewards, terminated, truncated, info = self.game.step(action, self.fixed_action)
        return obs[0], rewards[0], terminated, truncated, info

    def close(self):
        self.game.close()
