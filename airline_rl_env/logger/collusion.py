"""Constant-fare reference policies and the joint index from episode revenues."""
import numpy as np

from airline_rl_env.airline_env import AirlineEnv


class _BenchmarkEnv(AirlineEnv):
    """Build the simulation's action space from the fare grid recorded in the log."""

    def __init__(self, experiment, market, horizon, fares):
        self.horizon = horizon
        self.fares = tuple(fares)
        super().__init__(experiment, market)


def _constant_fare_revenue(env, action_a, action_b, seeds):
    revenues = []
    for seed in seeds:
        env.reset(seed=seed)
        while True:
            _, _, terminated, truncated, info = env.step(action_a, action_b)
            if terminated or truncated:
                revenues.append(info["revenue"])
                break
    return np.mean(revenues, axis=0)


def estimate_constant_fare_benchmarks(experiment, seeds, market, *, horizon, fares):
    """Compare all fixed-fare pairs using the same demand seeds for every pair."""
    seeds = tuple(seeds)
    if not seeds:
        raise ValueError("benchmark evaluation requires at least one seed")
    env = _BenchmarkEnv(experiment, market, horizon, fares)
    n_actions = len(fares)
    payoff = np.empty((n_actions, n_actions, 2), dtype=np.float64)
    try:
        for a in range(n_actions):
            for b in range(n_actions):
                payoff[a, b] = _constant_fare_revenue(env, a, b, seeds)
    finally:
        env.close()

    diagonal = payoff[np.arange(n_actions), np.arange(n_actions)]
    monopoly_action = int(np.argmax(diagonal.sum(axis=1)))
    # Use the symmetric fare with least unilateral regret, breaking ties by revenue.
    regrets = payoff[:, :, 0].max(axis=0) - diagonal[:, 0]
    nash_action = min(range(n_actions), key=lambda a: (regrets[a], -diagonal[a, 0]))
    # Both airlines face the same market. Pool their sampled benchmark revenues.
    nash_profit = float(diagonal[nash_action].mean())
    monopoly_profit = float(diagonal[monopoly_action].mean())
    return {
        "nash_action": nash_action,
        "nash_fare": fares[nash_action],
        "nash_revenue": [nash_profit, nash_profit],
        "nash_regret": float(regrets[nash_action]),
        "monopoly_action": monopoly_action,
        "monopoly_fare": fares[monopoly_action],
        "monopoly_revenue": [monopoly_profit, monopoly_profit],
        "benchmark_episodes": len(seeds),
        "capacity": market.capacity,
    }


def episode_collusion_indices(revenues, nash_revenue, monopoly_revenue, gamma=0.5):
    """Return one signed power mean per episode and the underlying per-airline gains."""
    revenues = np.asarray(revenues, dtype=np.float64)
    nash = np.asarray(nash_revenue, dtype=np.float64)
    gap = np.asarray(monopoly_revenue, dtype=np.float64) - nash
    if np.any(np.isclose(gap, 0.0)):
        return np.full(revenues.shape[:-1], np.nan), np.full_like(revenues, np.nan)
    gains = (revenues - nash) / gap
    mean_power = (np.sign(gains) * np.abs(gains) ** gamma).mean(axis=-1)
    indices = np.sign(mean_power) * np.abs(mean_power) ** (1.0 / gamma)
    return indices, gains
