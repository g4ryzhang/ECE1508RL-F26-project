# DQN for the airline pricing game

DQN implementation for the two-airline pricing environment in [`airline_env.py`](../airline_env.py). The self-play trainer runs two independent agents through the joint `AirlineEnv` API. Each agent has its own online network, target network, optimizer, and replay buffer.

## Setup

Run the following commands from the repository root.

```sh
python -m pip install -r airline_rl_env/requirements.txt
```

## Files

| File | What it does |
|---|---|
| [`dqn_agent.py`](dqn_agent.py) | Defines the ReLU Q-network, replay buffer, epsilon-greedy policy, and DQN update. It also provides a short smoke check against a fixed-fare opponent. |
| [`train_dqn.py`](train_dqn.py) | Trains two DQN agents in self-play, saves checkpoints, and evaluates the final greedy pair against constant-fare benchmarks. |
| [`hyperparameter_sweep.py`](hyperparameter_sweep.py) | Sweeps hidden-layer widths or learning rates across training seeds and ranks settings by mean joint revenue in greedy self-play. |
| `checkpoints/` | Contains selected saved policy pairs from previous experiments. |

## Running training

```sh
# Default 30-day E1 self-play
python -m airline_rl_env.DQN.train_dqn --experiment E1 --checkpoint-dir output/dqn-e1

# 180-day E1 self-play with capacity scaled from the 200-seat, 30-day baseline
python -m airline_rl_env.DQN.train_dqn --experiment E1 --horizon 180 --capacity 1200 --benchmark-episodes 1 --eval-seeds 1 --checkpoint-dir output/dqn-e1-h180
```

The trainer prints progress, saves both airlines' final checkpoints, and runs a greedy evaluation. The 60-, 90-, and 180-day comparison uses 400, 600, and 1,200 starting seats per airline, respectively. See the [environment README](../README.md) for the horizon and capacity setup.

| Flag | Default | Meaning |
|---|---|---|
| `--experiment` | `E1` | Demand setting, from `E1` through `E3`. |
| `--episodes`, `--seed` | `50000`, `0` | Number of self-play episodes and the initial training seed. |
| `--horizon`, `--capacity` | `30`, `300` | Maximum number of days and starting seats per airline. These are CLI defaults. |
| `--hidden-sizes`, `--learning-rate` | Experiment-specific | ReLU hidden-layer widths (for example, `--hidden-sizes 32 32`) and Adam learning rate. |
| `--batch-size`, `--gradient-clip` | `64`, `25` | Replay minibatch size and maximum gradient norm. |
| `--report-every`, `--save-every` | `500`, `5000` | Progress and intermediate checkpoint intervals in episodes. Set `--save-every 0` to save only the final pair. |
| `--checkpoint-dir` | `checkpoints-dqn` | Output directory for checkpoints and training arrays. |
| `--benchmark-episodes`, `--eval-seeds` | `100`, `100` | Demand seeds per constant-fare matchup and held-out seeds for greedy validation, respectively. One of each is sufficient for deterministic E1. |
| `--log-dir`, `--config-name` | `output/runs`, `dqn_selfplay` | Parent directory for logs and label shown in reports. |
| `--skip-evaluation` | Off | Skip final benchmarking and validation while still saving the trained pair. |

## Evaluation and plots

The checkpoint directory contains `agent_a_final.pt`, `agent_b_final.pt`, and NumPy arrays for episode revenue, mean action indices, and learner diagnostics. With evaluation enabled, `evaluation.json` records the constant-fare Nash and monopoly references, the final greedy trajectory, and the effects of forcing A to the Nash fare on days 1 and 9 when those days fit the horizon.

To evaluate saved policies and plot daily pricing actions, revenue, and inventory, use the same experiment, capacity, and horizon as in training:

```sh
python -m airline_rl_env.logger.eval output/dqn-e1-h180/agent_a_final.pt output/dqn-e1-h180/agent_b_final.pt --experiment E1 --capacity 1200 --horizon 180 --seeds 1 --output-dir output/inference/dqn-e1-h180
python -m airline_rl_env.logger.generate_reports --runs output/inference/dqn-e1-h180
```

For training curves, pass the training log directory printed by the trainer to `generate_reports --runs`. See the [logger README](../logger/README.md) for report contents and comparison options.

## Running the tests

```sh
python -m airline_rl_env.DQN.dqn_agent
(cd airline_rl_env && python -m unittest discover -s tests -v)
```

The first command checks transition collection against a fixed $250 fare. The second runs the shared environment tests.

## Design notes

- **Independent learners.** Both airlines select fares from their pre-step observations. When one airline sells out, its last transition is terminal and its replay buffer stops receiving transitions until the next episode.
- **Reward scaling.** Each daily reward is divided by the maximum fare times starting capacity before it enters replay. Training reports and evaluation continue to use dollars.
- **Update schedule.** Each agent uses a 200,000-transition replay buffer and the mean squared TD error with an undiscounted target (`gamma = 1.0`). Learning starts after the first 10% of episodes, with one gradient update every four episodes once a full batch is available. The target network is copied every 200 episodes. Epsilon decays exponentially from 1.0 toward 0.015. Greedy evaluation disables exploration.

## Hyperparameter sweep and selected defaults

For E1–E3, we first compared network depths and widths at learning rate `1e-3`, then tested `1e-4`, `1e-3`, and `1e-2` with the best architecture for each experiment. Each setting was trained for 50,000 episodes across five training seeds and ranked by mean joint revenue in greedy self-play.

| Experiment | Hidden-layer widths | Learning rate |
|---|---|---|
| E1 | 32, 32 | `1e-4` |
| E2 | 32, 32 | `1e-3` |
| E3 | 128, 128 | `1e-2` |

```sh
# Stage 1: architecture sweep
python -m airline_rl_env.DQN.hyperparameter_sweep --experiment E1 --sweep-parameter hidden-sizes --eval-episodes 1 --output-dir output/dqn-sweep/e1-architecture

# Stage 2: learning-rate sweep at the selected architecture
python -m airline_rl_env.DQN.hyperparameter_sweep --experiment E1 --sweep-parameter learning-rate --fixed-hidden-sizes 32 32 --eval-episodes 1 --output-dir output/dqn-sweep/e1-learning-rate
```

The sweep uses the default 30-day horizon and writes CSV and JSON summaries to the requested output directory. Use the default 100 evaluation episodes for stochastic demand in E2 and E3.

## What we've found so far

- **The selected network size differs by demand setting.** The two-layer, 32-unit network led the architecture sweep in E1 and E2. The two-layer, 128-unit network led in E3.
- **A longer horizon did not consistently bring fares closer to the constant-fare Nash benchmark.** In the 180-day E1 run, one DQN airline alternated between $200 and $450 for much of the greedy evaluation. In the 180-day E2 run, both airlines cut fares to $100 near departure. These are single-training-seed observations, and the horizon comparison also scales starting capacity.
