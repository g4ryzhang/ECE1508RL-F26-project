# Cross-algorithm experiment infrastructure

This folder is shared by every algorithm used in this project (PPO today, DQN soon), and owned by neither. It's where "run airline A with X and airline B with Y, for any X/Y in {fixed fare, random, PPO checkpoint, DQN checkpoint, ...}" lives, so that question never has to be answered separately per algorithm.

## The core idea

Every policy, regardless of algorithm, is reduced to the same thing: a plain callable `obs -> action index in [0, 14]`. Fixed fares and random policies already are one trivially; a trained checkpoint just needs a loader that produces one. Once that's true, nothing downstream — training against a frozen opponent, or evaluating any pair head-to-head — needs to know or care which algorithm it's talking to.

## Files

| File | What it does |
|---|---|
| `policy.py` | `load_policy(spec, device) -> (callable, name)`. Resolves `"fixed:<fare>"`, `"random"`, or a checkpoint path (dispatched by a `"kind"` field inside the checkpoint) to that uniform callable. |
| `opponent_env.py` | `FrozenOpponentEnv` — a standard `gymnasium.Env` for training one learner (airline A) against *any* frozen policy for B, resolved via `load_policy`. Generalizes `airline_env.FixedOpponentEnv`, which only supports a constant fare. |
| `evaluate.py` | CLI + `run_match`/`run_matrix` for matched-seed evaluation of any policy combination, including full matrices (e.g. the project's E4 plan: PPO vs DQN vs fixed vs random, all pairs, one command). |
| `run_seeds.py` | Launches N independent training runs (different `--seed`) of `ppo_fixed.py` or `ppo_selfplay.py`, saving each seed's checkpoint(s) under a seed-indexed name. |
| `aggregate.py` | Discovers checkpoints from `run_seeds.py` and reports the median/IQR/spread of each metric **across training seeds** — see "Multiple training seeds" below for why this is a different (and necessary) thing from `evaluate.py`'s eval-seed averaging. |
| `test_experiments_smoke.py` | Correctness tests for all of the above. |

## Adding a new algorithm (e.g. DQN)

1. Save your trained model with a `"kind"` field:
   ```python
   torch.save({"kind": "dqn", "state_dict": ..., "args": ...}, path)
   ```
   (Any other fields you need are fine — `policy.py` only reads `"kind"`.)

2. Write one loader function that takes `(checkpoint_dict, device)` and returns a callable `obs -> int action in [0, 14]` — see `ppo/common.py`'s `load_ppo_checkpoint` for exactly this shape with PPO.

3. Add one branch to `load_policy()` in `policy.py`:
   ```python
   elif kind == "dqn":
       policy = your_module.load_dqn_checkpoint(checkpoint, device)
   ```

That's it — `FrozenOpponentEnv`, `evaluate.py`'s matches and matrices, and anything else built on `load_policy` work with your checkpoints immediately, no further changes needed.

This is deliberately a plain `if/elif` dispatch rather than a plugin registry: with two or three algorithms total, explicit is easier to follow than indirection.

## Multiple training seeds

`evaluate.py`'s `--seeds` controls *evaluation* seeds: how many different demand realizations one already-trained, fixed policy gets tested against. That's a different axis from *training* seeds: how much the outcome of training itself varies with the random initialization/exploration of the run. We were only covering the first one. The reference paper (`temp/Note.md`) is explicit that training-seed variance matters a lot here — "report medians and spread over at least 10 seeds, ideally 40" — and specifically warns that self-play results "vary a lot between seeds."

```sh
# Train 10 independent seeds (the default; override with --num-seeds)
python run_seeds.py ppo_fixed --tag E3_250 --experiment E3 --fixed-fare 250 \
    --total-timesteps 900000 --num-envs 32 --num-seeds 10
python run_seeds.py ppo_selfplay --tag E3 --experiment E3 \
    --total-timesteps 900000 --num-envs 32 --num-seeds 10

# Then aggregate across those seeds (not just across eval seeds for one of them)
python aggregate.py --mode fixed --tag E3_250 --opponent fixed:250 --experiment E3
python aggregate.py --mode selfplay --tag E3 --experiment E3                # A vs its own B, per seed
python aggregate.py --mode selfplay --tag E3 --experiment E3 --opponent random  # does it generalize?
```

Any flag `ppo_fixed.py`/`ppo_selfplay.py` accepts can be forwarded through `run_seeds.py` (e.g. `--total-timesteps`, `--num-envs`); `--seed` and the checkpoint path(s) are set per iteration and can't be overridden. `--num-seeds` defaults to 10 (the paper's stated minimum) and is fully configurable — bump it to 40 for a cleaner median once you know a setting is worth the extra training time.

## What's *not* here yet

**Live joint training of two different algorithms** (e.g. a DQN learner and a PPO learner updating simultaneously against each other, the way `ppo/ppo_selfplay.py` does for two PPO learners) is intentionally not built. It's a structurally different problem from evaluation — it needs each algorithm's own update step wired into a shared step loop — and depends on the DQN implementation's actual API, which doesn't exist yet. `AirlineEnv`'s joint API is already algorithm-agnostic, so nothing here blocks adding this later; it just isn't guessed at blind.

## Quick examples

```sh
cd experiments

# One detailed match
python evaluate.py ../ppo/checkpoints/ppo_fixed_E3_250.pt fixed:300 --experiment E3

# A matrix: 2 PPO checkpoints and a DQN checkpoint vs a fixed fare and random
python evaluate.py ppo_a.pt,ppo_b.pt,dqn_a.pt fixed:250,random --experiment E3

# Train a new learner against any frozen opponent (in your own training script)
from opponent_env import FrozenOpponentEnv
env = FrozenOpponentEnv("checkpoints/some_dqn_checkpoint.pt", experiment="E3")
```
