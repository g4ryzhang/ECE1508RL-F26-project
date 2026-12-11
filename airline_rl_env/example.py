"""Evaluate two policies. Run python example.py for the fixed-fare smoke test."""
import numpy as np

from airline_env import AirlineEnv


def play(env, policy_a, policy_b, seed):
    obs, info = env.reset(seed=seed)
    history = []
    while True:
        # Each policy sees only its own observation before either action is applied.
        a = policy_a(obs[0]) if info['active'][0] else 0
        b = policy_b(obs[1]) if info['active'][1] else 0
        obs, rewards, terminated, truncated, info = env.step(a, b)
        history.append(dict(info, rewards=rewards))
        if terminated or truncated:
            return history


def summarize(history):
    prices = [day['prices'] for day in history]
    a, b = history[-1]['revenue']
    gaps = [abs(x-y) for x, y in prices if x is not None and y is not None]
    return {'revenue': (a, b), 'advantage_A': a-b,
            'load_factor': history[-1]['load_factor'],
            'mean_posted': tuple(float(np.mean([p for p in side if p is not None]))
                                 for side in zip(*prices)),
            'mean_absolute_gap': float(np.mean(gaps))}

def trace_e1(seed=42):
    """Run one E1 episode and display daily environment transitions."""

    env = AirlineEnv("E1")
    obs, info = env.reset(seed=seed)

    # Format normalized observation vectors
    def vector(x):
        return "[" + " ".join(f"{v:.4f}" for v in x) + "]"

    print(f"E1 | seed={seed} | random fares")
    print("Observation: [time own_seats rival_seats own_fare rival_fare]")

    # Initial observations before any actions
    print("Reset A", vector(obs[0]), "\n B", vector(obs[1]))

    for day in range(1, env.horizon + 1):

        # Both airlines independently select random fare indices
        actions = env.action_space.sample()

        # Apply both actions simultaneously
        obs, rewards, terminated, truncated, info = env.step(actions)

        # Display daily market information
        print(f"\nDay {day:02d} | arrivals={info['arrivals']:g} "
              f"| no purchase={info['no_purchase']:.2f}")

        # Display each airline's results and next observation
        for i, name in enumerate("AB"):

            price = info["prices"][i]
            fare = f"${price:.0f}" if price is not None else "sold out"

            print(f"  {name} | fare={fare:>8} | sold={info['sales'][i]:5.2f} "
                  f"| left={info['remaining'][i]:6.2f} "
                  f"| reward=${rewards[i]:7.2f} "
                  f"| total=${info['revenue'][i]:8.2f} "
                  f"| obs={vector(obs[i])}")

        # display env history
        print(info)

        # Stop when both airlines sell out or day 30 is reached
        if terminated or truncated:
            break

    env.close()


if __name__ == '__main__':

    # run E1 experiment once
    trace_e1()


    # run 4 experiment over 100 rng seeds

    # for experiment in ('E1'): #, 'E2', 'E3', 'E4'):
    #     env = AirlineEnv(experiment)
    #     fixed = env.fares.index(250) # constant policy: agent action = $250 at all times
    #     runs = [summarize(play(env, lambda obs: fixed, lambda obs: fixed, seed))
    #             for seed in range(100)]
    #     print(experiment, 'A and B at $250, 100 episodes')
    #     for key in runs[0]:
    #         values = [run[key] for run in runs]
    #         print(' ', key, np.round(np.mean(values, axis=0), 3))
    #         if key == 'revenue':
    #             print('  revenue SD', np.round(np.std(values, axis=0, ddof=1), 2))
