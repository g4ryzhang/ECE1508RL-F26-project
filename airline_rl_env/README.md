# Airline pricing game

Two airlines post simultaneous daily fares for up to 30 days. Each starts with 100 seats and maximizes its own undiscounted revenue (gamma = 1) for this objective. Assume there are no cancellations, overbooking, marginal costs, communication, or terminal value for empty seats.

## Start here

Use Python 3.10+ and run these commands from the extracted directory.

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python example.py
```

`example.py` contains an experiment E1 run with random policy for both agents. Detailed traces are shown over the 30-day period where observation of both agents at every env step is printed.

The commented out example compares two $250 policies over 100 seeds in each market. Replace either callable in play() with a trained policy returning an integer. It reports episode revenue and sample SD, revenue advantage A minus B, load factors, and daily posted fares. The absolute fare gap uses only days when both airlines posted a fare. Each episode gets equal weight.

## Independent DQN or PPO

```python
from airline_env import AirlineEnv

env = AirlineEnv("E3")
obs, info = env.reset(seed=42)
while True:
    # Replace the two samples with agent_a.act(obs[0]) and agent_b.act(obs[1]).
    a = env.action_space[0].sample()
    b = env.action_space[1].sample()
    next_obs, rewards, terminated, truncated, info = env.step(a, b)
    # Store (obs[i], action_i, rewards[i], next_obs[i], terminated)
    # separately for each agent before replacing obs.
    obs = next_obs
    if terminated or truncated:
        print(info["revenue"])
        break
```

- The joint interface uses Gymnasium spaces and a five-item step result with paired observations and rewards. It also accepts env.step((a, b)). Both actions are chosen before either agent sees the new fares.
- Each policy gets a float32 vector of length 5. In order, these are completed days / 30, own seats left / capacity, rival seats left / capacity, own previous fare / 450, rival previous fare / 450. Observing rival inventory is part of this design. Reset returns [0, 1, 1, 0, 0]. The last decision occurs at 29/30.
- Each action is an index 0 through 14. Dollar fare = 100 + 25 \* index. For example, env.fares.index(250) is 6. The reward is own daily fare times tickets sold, in dollars.
- Day 30 or both airlines selling out ends the game. Truncation is always false. After one sells out, pass any valid index for it. Its fare is excluded from choice and logged as None, its next fare feature is zero and reward is zero. A fare actually offered on the sellout day remains visible the next morning.
- For independent learning, mark the transition that exhausts a carrier's stock terminal for that learner and skip its subsequent inactive transitions. Let the rival finish. Keep separate network weights, exploration RNGs and replay buffers or rollout batches. Use the same held-out market seeds across matchups. Seed policies separately.
- The info dictionary is for evaluation. It includes completed day, remaining seats, active flags for the next step, cumulative revenue and load factors. Steps add posted prices, daily sales, arrivals, leisure arrivals (None in E1/E2), and no-purchase count. Pairs always use (A, B). Keep diagnostics out of policy inputs.

## Experiments and modeling choices

| Experiment | Daily arrivals  | Choice                                               |
| ---------- | --------------- | ---------------------------------------------------- |
| E1         | Constant 10     | Deterministic expected demand, homogeneous customers |
| E2         | Poisson mean 10 | Individual random choices, homogeneous customers     |
| E3         | Poisson mean 10 | Individual random choices, segmented customer types  |

E1 uses fractional seats to preserve exact symmetry and avoid artificial jumps from rounding. If one carrier fills, the remaining demand is allocated using the surviving carrier and no purchase. E2 adds both arrival and choice randomness. E2 through sell whole seats sequentially, updating availability after each customer.

The multinomial logit model assigns weight exp((v - fare) / scale) to each available airline and 1 to no purchase. Divide each weight by their sum to get probabilities. In E3, each customer's probability of being leisure is 80%, 50%, then 20% across successive 10-day periods. The rest are business travellers. The random draws are generated independently of prices so paired evaluations see the same customers and preference shocks on overlapping days.

The arrival rate, homogeneous parameters, and fixed baseline are adjustable starting assumptions. The leisure and business settings come from the earlier proposal. The homogeneous pair uses their arithmetic midpoints. These are synthetic parameters. Check load factors and revenue across a range of fixed fares before freezing them for training.

Longer episodes keep the default demand at 300 market-wide arrivals per 30 days (exact in E1, in expectation in E2–E3). The E3 leisure-share schedule repeats every 30 days. Both self-play trainers and the inference runner accept the following configurations for a horizon comparison:

| `--horizon` | Potential arrivals over the full episode | `--capacity` per airline at the same starting seats-to-demand ratio |
| ----------: | ---------------------------------------: | ------------------------------------------------------------------: |
|          30 |                                      300 |                                                                 200 |
|          60 |                                      600 |                                                                 400 |
|          90 |                                      900 |                                                                 600 |
|         180 |                                    1,800 |                                                               1,200 |

The capacity column scales from the 30-day, 200-seat baseline. Capacity is each airline's starting inventory for the entire episode. Seats do not refill between months, and the episode can end early if both airlines sell out.

```python
from airline_env import AirlineEnv, FixedOpponentEnv, Market

market = Market(capacity=100, arrivals=10, homogeneous=(265, 55),
                leisure=(180, 40), business=(350, 70),
                leisure_shares=(0.8, 0.5, 0.2))
game = AirlineEnv("E3", market)
solo = FixedOpponentEnv(fixed_fare=250, experiment="E3", market=market)
obs, info = solo.reset(seed=7)
obs, reward, terminated, truncated, info = solo.step(5)
```

FixedOpponentEnv is a standard gymnasium.Env for a single learner controlling A. It returns one observation and a scalar reward. It retains the market horizon, so A can receive zero rewards after selling out while B finishes. Use the joint interface for two learning agents. The package contains the simulator and evaluation helpers only.
