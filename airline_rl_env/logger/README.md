# Experiment logging and reporting

Use one `ExperimentLogger` per experiment, configuration and independent training seed. Keep agent roles consistent across runs. The logger uses the Python standard library. Analysis requires NumPy and pandas, the airline benchmarks use Gymnasium, and charts require Matplotlib. Python 3.10+.

## Logs from the project trainers

`ppo/ppo_fixed.py`, `ppo/ppo_selfplay.py`, and `python -m airline_rl_env.DQN.train_dqn` create a fresh run under the project’s `output/runs/` directory and print its path. Pass `--log-dir PATH` to choose a different parent. Use `--config-name NAME` to label a hyperparameter setting consistently across its training seeds.

Each completed market episode contributes one row with A and B revenue in dollars, episode length, and load factors. PPO logs mean loss per rollout for each learner with valid samples. DQN logs TD loss when a gradient update occurs. The final checkpoint in each run contains the learned policy or policies. The trainers also export the models to their usual checkpoint paths.

To evaluate a saved checkpoint and inspect its daily actions, fares, and revenue, see [Run inference with `eval.py`](#run-inference-with-evalpy).

Both PPO trainers log one result per market seed from their existing greedy evaluation (50 seeds starting at 10000 by default). To compare runs, pass their printed paths to `report()` as shown in section 6.

DQN logs the final pair's greedy self-play under `self_play_greedy` in `evaluation.jsonl`. Set `--eval-seeds` to choose the number of validation episodes (default 100). The seed range starts at 2,000,000 or immediately after the last training seed, whichever is greater. Use `--eval-seeds 1` for deterministic E1. The report gives each airline's mean revenue and sample SD in `evaluation_by_seed.csv`. The separate `--benchmark-episodes` option controls the constant-fare reference estimates.


## 1. Import existing history

```python
from airline_rl_env.logger.experiment_logger import ExperimentLogger, report

logger = ExperimentLogger(
    "runs/E3_64x64_42", experiment="E3", config="DQN64x64_vs_DQN64x64",
    seed=42, params={"hidden": [64,64], "lr": 0.001},
)
for a,b in zip(revenue_A, revenue_B, strict=True):
    logger.episode((a,b))   # raw dollar totals for the entire episode

# For an evaluation that has already been run, preserve the actual seed and mode.
for seed, a, b in evaluation_history:
    logger.evaluation("self_play_greedy", seed, (a,b), split="validation")
report([logger.path], "reports/E3_42")
```

Supply length and seconds to episode() when available. Use `agents=("A",)` and a scalar return if all you have is A. For a history of only one averaged series use `agents=("pair_average",)`. Individual results cannot be reconstructed from that average. If evaluation seeds were lost, use a unique row index as the eval_seed and set `seed_unknown=True` in evaluation details. Never use such indices for matched-seed comparisons. For saved earlier evaluations, specify `checkpoint=500` etc. after importing training. Only the final point is available if you saved only final evaluation results.

## 2. Log live training

```python
from time import perf_counter
from airline_rl_env.logger.experiment_logger import ExperimentLogger

logger = ExperimentLogger(
    "runs/E3_dqn_ppo_42", experiment="E3", config="DQN64_vs_PPO64", seed=42,
    agents=("A","B"), trainable_params=total_trainable_parameters,
    params={"A": config_A, "B": config_B, "market": market_settings,
            "fares": list(env.fares), "horizon": env.horizon,
            "reward_units": "USD or project dollars"}, record_steps=False,
)

for ep in range(1, 10_001):
    start = perf_counter()
    obs, _ = env.reset(seed=training_seeds[ep-1])
    while True:
        actions = (agent_a.act(obs[0]), agent_b.act(obs[1]))
        nxt, rewards, terminated, truncated, info = env.step(actions)
        logger.step(rewards, actions=actions, prices=info["prices"], sales=info["sales"],
                    remaining=info["remaining"], arrivals=info["arrivals"])
        # Keep your replay collection, rollout handling and learning here.
        # Pass raw rewards to the logger before any scaling for optimization.
        obs = nxt
        if terminated or truncated:
            break
    # Include any end-of-episode training in the timer. Exclude validation and saving.
    logger.end_episode(seconds=perf_counter()-start, env_seed=training_seeds[ep-1],
                       terminated=terminated, truncated=truncated)
    if logger.due(every=500, total=10_000):
        logger.checkpoint(save_models)
        # Call validation here with separate frozen policies.
```

These snippets use placeholders for your agent methods, model state, settings and data. See the two executable examples for standalone loops. Use either step + end_episode OR episode per episode. If you already accumulate returns, just call `logger.episode((total_a,total_b), length=days, seconds=elapsed)`.

| When | Persist | How it is used |
|---|---|---|
| Once per run | Algorithm and network per agent, seed, optimizer settings, learning rate, gamma, exploration schedule, reward scaling, market, observation encoding, action map, code revision, parameter count, device | Reproduce comparisons and plot model size |
| Every environment step | Accumulate both unscaled rewards in memory | Episode returns, length, environment step count |
| Optional step trace | Day, actions, prices, sales, inventory, demand, optional observations and flags | Strategy and diagnostic analysis. Enable record_steps=True |
| Each update or rollout | Agent, diagnostics from the learner, optional true update count | Debug learning dynamics independently of episode length |
| Each episode | Returns, training seconds, optional demand seed and ending reason | Curves, tail, drawdown, speed |
| Every 500 episodes and final | Model snapshots, checkpoint counters and benchmark results per evaluation seed | Evaluate and revisit policies |
| After selection | New held-out test seeds with split="test" | Estimate final generalization |

Use JSON-compatible metadata and details. The raw files are meta.json, episodes.jsonl and optional steps.jsonl, updates.jsonl, evaluation.jsonl. Each JSONL line is one record. Local run and report directories must be new. Use one writer per log directory. For vector environments keep separate sums and lengths for each environment, then call episode() on completion. For asynchronous updates the episode-based step counter cannot account for in-flight vector transitions, so supply the actual global step as an extra metric. Track the number of trainable parameters consistently across models, excluding frozen copies and counting shared weights once.

## 3. Log learner diagnostics

Call update() once per optimizer update or use a consistent aggregation interval. Each call gets a per-agent log index, completed episode count and current training step. Use finite numeric scalars. If averaging multiple updates, include the actual optimizer step, number of updates and sample count.

```python
logger.update("A", td_loss=loss, mean_abs_td=abs_td_mean, mean_q=mean_q,
              epsilon=epsilon, grad_norm=preclip_norm, lr=lr)
logger.update("B", actor_loss=actor_loss, critic_loss=critic_loss, entropy=entropy,
              approx_kl=kl, clip_fraction=clip_fraction, explained_variance=ev)
# A different learner can supply any other numeric fields.
from airline_rl_env.logger.experiment_logger import diagnostics
df = diagnostics(logger.path)
df[df.agent=="A"].plot(x="env_steps", y="metrics.td_loss")
```

For DQN compute the absolute TD error using your actual training target. Track mean Q on a fixed observation set for a more comparable scale. For PPO compare old and new log probabilities of the same sampled actions. Clip fraction is the share with abs(exp(new_logp - old_logp) - 1) > clip_epsilon. Explained variance is 1 - var(target - value) / var(target). Skip it if target variance is zero. Keep the same target scale. These diagnostics require access to the learner and cannot be inferred from episode revenue. Loss magnitudes across different objectives are not comparable.

## 4. Save policies and resume state

`logger.checkpoint(save_models)` gives your function an empty temporary directory. It must write files there synchronously. The utility adds manifest.json with configuration, episode, environment steps and logged update counts, then publishes the folder as checkpoints/ep_000500 etc. The callback owns serialization and loading. It can use PyTorch, Keras, NumPy, a tabular policy or another format. It must include both trained agents to reproduce self-play.

Example PyTorch callback, assuming agents A and B are DQN and PPO respectively.

```python
def save_models(folder):
    torch.save({"A_online": online_q.state_dict(),
                "B_actor": actor.state_dict(),
                "observation_stats": observation_stats},
               folder / "inference.pt")
```

For inference save model definitions/settings, policy weights including buffers, normalizers, action mapping and fixed opponent details. DQN needs the online network. PPO needs the actor and any shared encoder. Save critic state if you plan to inspect values. Use deterministic action selection for a greedy benchmark. If sampling from PPO, record a separate mode and policy sampling seed. Document schedules, network definitions and seeds in params.

For continued training also include these in a separate resume snapshot, for example every 2,000 episodes and at the end, or more frequently if training is expensive.

- Both agents' optimizer states, LR schedulers, gradient scaler, pending gradients if accumulating, actual update counts, global step, exploration schedule and any running normalization statistics.
- DQN target weights, replay contents, indices and priorities if used, pending n-step transitions, and target update counters.
- PPO critic, buffers with observations, actions, old log probabilities, rewards, values and end masks, bootstrap state, advantages and returns as applicable. Saving just after a completed rollout update can avoid pending buffers.
- Python, NumPy, framework CPU/GPU, dedicated sampler, environment and action-space RNG states, or an equivalent deterministic reset schedule. Include state of all independent generators. If mid-episode, include the environment, recurrent hidden state and current observation.
- The checkpoint hook serializes only what you supply. It does not implement restoration or guarantee exact replay. For resumed training create a new directory and record the parent checkpoint, or import the prior history in order with episode() to preserve episode numbering. Do not count a continuation as another training seed.

## 5. Validate without interfering with training

At the checkpoint use a separate environment, independent policy copies in inference mode, frozen normalizers, no gradient tracking, no replay writes, and isolated random generators. Agent methods should return action indices. For deterministic DQN and PPO use greedy Q and maximum-probability actions. The wrapper does not change your model's mode or exploration settings.

```python
from airline_env import AirlineEnv
from airline_example import validate_airlines

validate_airlines(logger, lambda: AirlineEnv("E3"), frozen_a, frozen_b,
                  range(100_000,100_050))
```

This runs the joint pair and each learned agent against $250 in its original airline position. For A_vs_fixed read A. For fixed_vs_B read B. The other position is the baseline. Use the same market parameters as training. For E1 with deterministic policies only one evaluation episode per policy pair is needed. For E2–E4 start with 50–100 validation seeds per checkpoint. Reuse validation seeds across configurations and reserve disjoint test seeds. When sampling actions use a new policy instance or local generator seeded per episode.

```python
# Alternative generic API. The outer factory is called once per evaluation seed.
logger.evaluate(make_env, lambda seed: lambda obs: (frozen_a(obs[0]), frozen_b(obs[1])),
                range(100_000,100_050), benchmark="self_play_greedy")
```

Use either validate_airlines or this generic call for the same benchmark. Evaluating the same checkpoint/benchmark/seed/split twice is rejected. If your existing evaluation loop works, keep it and call evaluation() instead. Reusing the same trained pair across validation is deliberate. Test only once after selecting the model. A checkpoint series can also be generated later if earlier model snapshots exist.

## 6. Compare configurations

From the project root, run these commands to generate reports for the training logs in `output/runs/`.

```sh
python -m pip install -r airline_rl_env/requirements.txt
python -m airline_rl_env.logger.generate_reports
```

The command prints the new report directory under `output/reports/`. Each experiment gets its own folder with training CSVs and plots, evaluation tables when evaluation episodes were logged, and `learner_updates.csv` when optimizer diagnostics were logged. Use `--runs DIR [DIR ...]` to compare selected runs, `--log-dir PATH` for a different collection of logs, or `--no-plots` for CSVs only. Repeated runs of the same configuration and seed can be selected individually.

```python
from pathlib import Path
from airline_rl_env.logger.experiment_logger import report
summary, scores = report(sorted(Path("runs").glob("E3_*")), "reports/E3_comparison",
                         window=200, tail=1000, trend=2000)
```

Use one experiment, identical role order and training budget, and a unique config label for each hyperparameter set. Use fresh output folders. Analyze A, B and their per-episode arithmetic mean separately. Use the individual rows for mixed matchups. Never rank a learner by a mean that includes the fixed opponent.

- training_by_seed.csv contains final mean and sample SD, CV in percent, raw-return OLS slope per 100 episodes, episode-normalized AUC (mean of all raw returns), and maximum peak-to-trough drop in the rolling mean, plus time and step totals if known. Tail and trend windows shrink for short histories. Incomplete rolling windows, undefined CV or missing timing give blanks.
- `learning_curves.csv` provides raw episode revenue plus rolling and cumulative means and sample SDs. Rolling mean charts show lines only. Cumulative mean charts shade ±1 SD of episode revenue from episode two onward, using all episodes so far. For multiple training seeds, the line averages the seed means and the cumulative band width averages their within-seed SDs. The standalone SD and validation plots show variation across training seeds when available.
- Tail box plots pool episode observations for descriptive use only. Final model-size plots require parameter count and a validation score at the last episode.
- For each multi-agent configuration, the `agents_*.png` charts overlay A and B on the same axes for cumulative mean, rolling mean, and rolling standard deviation of episode revenue. By default, all curves in an experiment share a 200-episode window. When the shortest run has fewer than 200 episodes, the report uses one fifth of its length, rounded down, with a minimum of two. The CLI prints the selected window and `training_by_seed.csv` records it in `rolling_window`. An explicit `--window N` uses exactly N episodes. Runs with fewer than N completed episodes have no rolling values.
- `*_action_mean.png` shows each airline’s mean executed fare index per episode. Shading spans ±1 sample SD across the days the airline posted a fare, including its sellout day. A single posted fare gives a mean and an undefined SD. For multiple seeds, lines average the per-seed means and band widths average the available per-seed SDs. The underlying `action_count`, `action_mean`, and `action_sd` appear in `learning_curves.csv`. New training logs save these statistics. Older runs can supply them through complete daily traces containing paired `actions` and `prices`; revenue-only runs omit the action chart.
- `*_revenue_auc.png` shows cumulative area under the raw episode-revenue curve through each episode. Each episode contributes its revenue over one unit of width, so `revenue_auc` in the CSV is the running sum. At the last episode, dividing it by the episode count gives the existing `normalized_auc`. Compare agents at the same episode budget.
- `collusion_index.png` shows one joint score per training episode, with a line for each configuration and seed. The report uses A and B's logged dollar returns and simulates the constant-fare policies on the run's market, horizon and fare grid. The competitive reference minimizes unilateral deviation regret among equal-fare pairs. The monopoly reference maximizes joint revenue among those pairs. All runs with matching settings share the same references. E1 needs one deterministic simulation per fare pair. For stochastic markets, `--benchmark-episodes N` controls the number of matched demand seeds per pair (default 100, starting at 1,000,000).
- `collusion_index.csv` contains each airline's gain, `(episode revenue - Nash revenue) / (monopoly revenue - Nash revenue)`, and their joint index. The index takes the mean of the two signed square roots, then squares it and restores its sign. Both airlines matching the competitive reference gives 0 and both matching the joint-profit reference gives 1. Values can fall outside that range. Coincident reference revenues give blank scores and an explanation on the chart. `collusion_benchmarks.csv` records the fares, per-airline reference revenues, regret and market settings used for each run.
- This episode-total calculation equals the paper's average of daily normalized gains when the daily benchmark revenue gap is constant throughout the episode. It is an approximation when that gap varies. [Paper, Definition 3.2](https://www.ifaamas.org/Proceedings/aamas2025/pdfs/p803.pdf#page=3)
- training_summary.csv groups independent runs by configuration, role and budget. evaluation_episodes.csv retains raw outcomes. evaluation_by_seed.csv averages validation or test episodes within each training run. evaluation_summary.csv aggregates these run means with equal weight, separating split, opponent, action mode and checkpoint. Benchmark names must encode opponent and action mode. Validation curves omit test data.
- Summary intervals are descriptive percentile bootstraps of 3,000 resamples of independent training seeds, emitted for at least three runs. With few seeds inspect raw points too. Repeated demand draws do not substitute for retraining. Compare matched budgets, seeds, market settings and evaluation modes. A stable reward does not establish game-theoretic convergence.

## 7. Plot inference trajectories

### Run inference with `eval.py`

From the project root, pass the checkpoint for airline A first and the opponent for airline B second. The runner detects PPO and DQN checkpoints and selects actions greedily. Find the trainer's `.pt` files under `output/runs/<training-run>/checkpoints/ep_<episode>/`. To replay a trained self-play pair, pass `agent_a.pt` and `agent_b.pt` from the same checkpoint directory.

This example evaluates DQN as A against PPO as B in a 200-seat E3 market. Replace the two paths with your checkpoint files.

```sh
python -m airline_rl_env.logger.eval "path/to/dqn/agent_a.pt" "path/to/ppo/agent_b.pt" --experiment E3 --capacity 200 --horizon 30 --seed-offset 3000000 --seeds 100 --num-envs 8
```

This plays 100 episodes with demand seeds 3,000,000 through 3,000,099, running up to eight environments concurrently with the same frozen policies. Use the same seed range and market settings to compare matchups. The CLI defaults to E3, 100 seats per airline, 30 days, 100 seeds starting at 3,000,000, and four concurrent environments.

To evaluate A against an airline that always posts $250, use `fixed:250` as B. Omitting B uses A's checkpoint for both airlines.

```sh
python -m airline_rl_env.logger.eval "path/to/agent_a.pt" fixed:250 --experiment E3 --capacity 200
```

The runner prints its new directory under `output/inference/`, for example `E3_A-dqn_B-ppo_capacity-200_<timestamp>`. Use `--config-name NAME` to label the matchup in reports or `--output-dir PATH` to choose an exact new run directory.

| Inference log | What to inspect |
|---|---|
| `meta.json` | Checkpoint paths by role, market settings, fare grid, and the full list of demand seeds in `params.eval_seeds`. |
| `steps.jsonl` | One market day per row. `rewards` holds A and B's daily dollar revenue. `details` contains observations, action indices, posted fares, sales, remaining seats, cumulative revenue, and next observations. Actions and fares are null after sellout. |
| `episodes.jsonl` | Total revenue for each airline, episode length, demand seed, and final load factors. |
| `evaluation.jsonl` | One validation result per demand seed for the frozen matchup. Match `eval_seed` here to `details.env_seed` in the step log. |

### Generate plots

Pass the directory printed by `eval.py` to the reporting command. Use `--log-dir output/inference` to report all runs there.

```sh
python -m airline_rl_env.logger.generate_reports --runs "output/inference/YOUR_RUN_FOLDER"
```

Look under `output/reports/<batch>/inference/<run-folder>/`. The report reads the step log and works with both timestamp-only and configuration-based run names. Each plot follows each airline within each seed, using the environment's own day counter starting at 1.

| File | Quantity at each timestep |
|---|---|
| `actions_vs_timestep.png` | Executed fare index. The line ends after the airline's last posted fare. |
| `revenue_vs_timestep.png` | Dollars earned by that airline on that day. |
| `inventory_vs_timestep.png` | Seats remaining after that day's sales. |

Color identifies the environment seed and line style identifies the airline. Larger runs use a seed color scale and retain every trajectory. `inference_trajectories.csv` contains each plotted value, including blank actions after sellout. Use `--no-plots` for the CSV alone.

The report also overlays airlines A and B in `mean_action_vs_timestep.png`, `mean_inventory_vs_timestep.png`, and `mean_revenue_vs_timestep.png`. Each line is the airline's mean across environment seeds at that timestep. Its shaded band spans ±1 sample standard deviation. A single observation contributes to the mean, and shading requires at least two. The action chart includes only seeds where that airline posted a fare. Daily revenue and inventory include recorded zeros after an airline sells out. Each seed contributes through its last recorded timestep.
