# PPO for the airline pricing game

PPO implementation for the two-airline pricing environment in `airline_rl_env/airline_env.py`. Two training stages, matching the environment's own staging suggestion: validate against a stationary opponent first, then try self-play.

## Setup

```sh
cd airline_rl_env
python -m pip install -r requirements.txt   # now includes torch
cd ppo
```

## Files

| File | What it does |
|---|---|
| `common.py` | Shared, environment-agnostic PPO building blocks: the `ActorCritic` MLP, GAE advantage estimation, the minibatch PPO update step, `greedy_action`/`load_ppo_checkpoint` helpers, and two shared constants (`GAMMA`, `EVAL_SEED_OFFSET`). Both training scripts import from here, and `load_ppo_checkpoint` is also the hook `../experiments/policy.py` calls into so PPO checkpoints work in cross-algorithm evaluation. |
| `ppo_fixed.py` | **Stage 1.** Trains one PPO agent (airline A) against a constant-fare airline B, using `FixedOpponentEnv` + `gymnasium.vector.SyncVectorEnv`. |
| `ppo_selfplay.py` | **Stage 2.** Trains two independent PPO agents (A and B) against each other through the joint `AirlineEnv` API, each with its own network, optimizer, and rollout buffer. Also defines `VectorAirlineEnv`, which batches N independent `AirlineEnv` games for self-play (needed because `AirlineEnv` isn't a `gym.Env`, so `gymnasium.vector` doesn't apply to it directly) -- kept in this file since it has exactly one caller. |
| `test_ppo_smoke.py` | Correctness tests: network/GAE shape checks, a hand-computed GAE check, `VectorAirlineEnv` autoreset behavior, a targeted check of the per-agent sellout-masking logic (see below), and end-to-end smoke runs of both training scripts. |
| `checkpoints/` | Where trained models get saved (gitignored). |

Only `common.py` is shared between the two training scripts. Each script's *rollout-collection loop* — how transitions actually get gathered, which differs meaningfully between "one learner vs. a stationary opponent" and "two learners simultaneously updating each other's environment" — is intentionally kept separate and readable top-to-bottom, CleanRL-style.

Evaluating trained checkpoints (including against other algorithms, like DQN once it exists) lives one level up, in `../experiments/` — see that folder's README. Checkpoints saved here carry `"kind": "ppo"` so that layer knows how to load them.

## Running training

```sh
# Stage 1: PPO vs a fixed fare
python ppo_fixed.py --experiment E3 --fixed-fare 250 --total-timesteps 400000

# Stage 2: self-play
python ppo_selfplay.py --experiment E3 --total-timesteps 400000
```

Both print periodic progress (mean episode revenue, loss, steps/sec), run a held-out greedy-policy evaluation at the end, and save checkpoint(s) to `checkpoints/`.

Common flags (same names on both scripts):

| Flag | Default | Meaning |
|---|---|---|
| `--experiment` | `E3` | `E1`/`E2`/`E3`/`E4`, per `airline_env.py` |
| `--total-timesteps` | `400000` | total environment steps across all parallel envs |
| `--num-envs` | `16` | parallel environments per update |
| `--num-steps` | `30` | rollout length per env per update (one episode) |
| `--learning-rate`, `--gae-lambda`, `--clip-coef`, `--ent-coef`, `--vf-coef`, `--max-grad-norm`, `--update-epochs`, `--num-minibatches` | standard PPO hyperparameters | |
| `--seed` | `1` | training seed |
| `--eval-seeds` | `50` | held-out seeds for the final evaluation |
| `--checkpoint` (fixed) / `--checkpoint-a`, `--checkpoint-b` (selfplay) | `checkpoints/...` | where to save |

`ppo_fixed.py` also takes `--fixed-fare` (airline B's constant fare, default `250`).

## Evaluating a checkpoint

```sh
cd ../experiments

# PPO (trained vs $250) against a different fixed fare
python evaluate.py ../ppo/checkpoints/ppo_fixed_E3_250.pt fixed:300 --experiment E3

# Does it actually beat acting randomly?
python evaluate.py ../ppo/checkpoints/ppo_fixed_E3_250.pt random --experiment E3

# Sweep airline A against every fixed fare $100-$450
python evaluate.py ../ppo/checkpoints/ppo_fixed_E3_250.pt sweep --experiment E3

# Two self-play checkpoints head-to-head
python evaluate.py ../ppo/checkpoints/ppo_selfplay_E3_A.pt ../ppo/checkpoints/ppo_selfplay_E3_B.pt --experiment E3
```

See `../experiments/README.md` for the full matched-seed evaluation CLI, including running a whole matrix of matchups (any mix of fixed fares, random, and checkpoints from any algorithm) in one command.

## Running the tests

```sh
python -m unittest -v               # from airline_rl_env/: the original environment tests
cd ppo && python test_ppo_smoke.py   # the PPO tests
cd ../experiments && python test_experiments_smoke.py  # the cross-algorithm policy/eval tests
```

## Design notes worth knowing before you dig in

- **Per-agent sellout masking (self-play only).** One airline can sell out before day 30 while the other keeps trading. `ppo_selfplay.py`'s `RolloutBuffer` tracks each agent's own `active` flag and stops recording transitions for an agent once it's sold out, until the joint episode resets — per the top-level README's guidance for independent learners. This is the part of the implementation most likely to have a subtle bug, so it has a dedicated test (`SelfplaySelloutMaskingTests` in `test_ppo_smoke.py`) that reproduces a known sellout day and checks the mask step by step.
- **`VectorAirlineEnv` resets same-step, not next-step.** Gymnasium's default vector autoreset needs an extra `step()` call to actually reset a finished sub-env, producing a dummy filler transition that has to be masked out (handled manually in `ppo_fixed.py`, since `FixedOpponentEnv` *is* a standard `gym.Env`). `VectorAirlineEnv` (defined in `ppo_selfplay.py`) instead resets a finished sub-env immediately inside the same `step()` call, avoiding that extra bookkeeping for self-play.
- **Actor and critic gradients are clipped separately.** Revenue (and so the value loss) is on the order of $10⁴ in this environment, dwarfing the advantage-normalized policy loss. Clipping the whole network's gradient as one vector lets the critic's huge gradient norm silently crush the actor's — the policy would stop moving almost entirely without ever throwing an error. See `common.ppo_update` for where this is handled.
- **`gamma = 1.0` is fixed, not a tunable hyperparameter.** The environment's own objective is undiscounted revenue, and every episode is finite-horizon (≤30 days), so this is correct rather than a simplification.

## What we've found so far

**Caveat on everything below: these are single-training-seed observations.** The reference paper notes (`../../temp/Note.md`) specifically warn that self-play results "vary a lot between seeds" and that "one seed proves nothing." Use `../experiments/run_seeds.py` + `../experiments/aggregate.py` to check whether a finding below holds up across multiple training seeds before treating it as a property of the environment rather than of one run.

- **`ppo_fixed.py` works well on E1/E2**: converges close to the true best response to a $250 opponent, and clearly beats a random policy (~$22.5k vs. ~$18.1k on held-out seeds).
- **E3 needs more training budget.** E3's demand model adds a leisure/business segmentation that shifts every 10 days, on top of Poisson/MNL noise. The default settings (300k steps, 16 envs) landed in a weak local optimum that lost to random; tripling the budget (900k steps, 32 envs) recovered it to a thin win over random. Expect to need more steps (and possibly multiple seeds) for E3/E4.
- **Self-play agents don't automatically generalize.** Two agents trained purely against each other reach a reasonable-looking split *between themselves*, but several lose to a random opponent when tested independently. The mechanism: the only opponent-awareness each policy has is the rival's fare from one day ago, so both sides tend to discover a mutually reinforcing "undercut whatever I last saw" habit — a narrow, co-adapted equilibrium calibrated to this one specific training partner, not a generally strong pricing policy. If you need robustness to varied opponents, train against a mixed pool (fixed fares, random, past self-play checkpoints) rather than pure self-play.
