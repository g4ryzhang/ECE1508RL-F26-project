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
python ppo_fixed.py --experiment E3 --fixed-fare 250

# Stage 2: self-play
python ppo_selfplay.py --experiment E3
```

Both print periodic progress (mean episode revenue, loss, entropy coefficient, steps/sec), run a held-out greedy-policy evaluation at the end, and save checkpoint(s) to `checkpoints/`.

Common flags (same names on both scripts) — **defaults match the reference paper's PPO specification** (`../../temp/Note.md` section 5) as the shared baseline across E1-E4, so comparing experiments isn't confounded by also comparing different training setups. See "Why these defaults" below before changing any of them:

| Flag | Default | Meaning |
|---|---|---|
| `--experiment` | `E3` | `E1`/`E2`/`E3`/`E4`, per `airline_env.py` |
| `--total-timesteps` | `30000` | 1,000 episodes × our 30-day horizon — matches the paper's *update count* (it updates once per episode), since our horizon is longer than theirs (20 periods) |
| `--num-envs` | `1` | single environment — the paper found parallel envs push PPO toward competition and suppress the dynamics being studied |
| `--num-steps` | `30` | rollout length per env per update (one episode) |
| `--learning-rate` | `2.5e-4` | |
| `--anneal-lr` / `--no-anneal-lr` | off | |
| `--update-epochs` | `20` | |
| `--num-minibatches` | `10` | safe here because of the NaN-std fix in `common.ppo_update` (see below) — the paper's own notes flag this setting as risky without it |
| `--ent-coef-start`, `--ent-coef-floor`, `--ent-coef-floor-frac` | `0.03`, `1e-4`, `0.75` | entropy coefficient decays exponentially from start to floor, reaching the floor at `floor_frac` of training — see `common.entropy_schedule` |
| `--gae-lambda`, `--clip-coef`, `--vf-coef`, `--max-grad-norm` | `0.95`, `0.2`, `0.5`, `0.5` | |
| `--seed` | `1` | training seed |
| `--eval-seeds` | `50` | held-out seeds for the final evaluation |
| `--capacity` | `100` | per-airline inventory for the whole episode (`Market.capacity`) — for a hyperparameter sweep over inventory size |
| `--horizon` | `30` | episode length in days; overrides `AirlineEnv.horizon` on the constructed instances (`airline_env.py` itself is unchanged). Set `--num-steps` to match so one episode is exactly one update, and scale `--total-timesteps` if you want the same *number of episodes* of training (e.g. `--horizon 60 --num-steps 60 --total-timesteps 60000`) |
| `--checkpoint` (fixed) / `--checkpoint-a`, `--checkpoint-b` (selfplay) | `checkpoints/...` | where to save |

`ppo_fixed.py` also takes `--fixed-fare` (airline B's constant fare, default `250`).

`ppo_selfplay.py` also takes `--log-actions` (off by default): logs each episode's mean fare index per agent (masked to that agent's active days) as an `ACTIONLOG` line, for a collusion-index-over-training analysis (see `../../temp/Note.md`'s Figure 2/5 — this is what backs that section of the presentation report).

Per-experiment tuning (e.g. a larger `--total-timesteps` for a harder experiment) is expected and fine — just document the reason at the point you set it, rather than letting configs silently diverge.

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
- **Rewards are normalized before training (`common.REWARD_SCALE`).** Revenue is on the order of $10⁴ in this environment, which badly dwarfs the advantage-normalized policy loss if left unnormalized — it crushes the actor's gradient under combined clipping (below) without ever throwing an error. `REWARD_SCALE` (capacity × top fare, a safe upper bound on one day's revenue) is applied only to the training signal; everything logged/reported stays in real dollars. Matches the paper's own reward normalization, and was verified empirically to fix the underlying scale mismatch (actor/critic gradient norms went from a ~10⁵× imbalance to roughly comparable).
- **Gradient clipping is a single combined `clip_grad_norm_` over all parameters**, matching the paper — this is only safe *because* of the reward normalization above. An earlier version of this code clipped the actor and critic separately as a workaround before reward normalization existed; that's no longer necessary.
- **Value loss is clipped**, matching the paper's "value loss, with clipping" — see `common.ppo_update`.
- **Entropy coefficient follows an exponential decay schedule** (`common.entropy_schedule`), not a flat constant — 0.03 → 0.0001, reaching the floor at 75% of training. This matters more than it might look: the paper ties *when* exploration dies down directly to when collusion-like coordination has room to emerge.
- **`gamma = 1.0` is fixed, not a tunable hyperparameter.** The environment's own objective is undiscounted revenue, and every episode is finite-horizon (≤30 days), so this is correct rather than a simplification — independently true regardless of the paper.

## What we've found so far

**Caveat on everything below: these are single-training-seed observations.** The reference paper notes (`../../temp/Note.md`) specifically warn that self-play results "vary a lot between seeds" and that "one seed proves nothing." Use `../experiments/run_seeds.py` + `../experiments/aggregate.py` to check whether a finding below holds up across multiple training seeds before treating it as a property of the environment rather than of one run.

All results below use the current paper-matching baseline (single environment, 30,000 steps/1,000 episodes) — see "Why these defaults" above.

- **E1 (deterministic demand): self-play settles above the competitive reference, not below it.** Head-to-head: A=$25,540 / B=$24,218 — above the $25,000 "both post $250" symmetric reference — both sides fully sell out (load 1.00/1.00), and both beat a random opponent (+$6,730 / +$5,625). `ppo_fixed` against a stationary $250 opponent lands close behind it (A=$23,714 vs. B=$25,000) and clearly beats random too (+$4,797, load 0.97/0.98).
- **E2 (stochastic demand) is noisier, and `ppo_fixed`'s single-learner result is the softest in the project.** Its training curve never settles into E1's clean plateau; the final policy beats random by only +$2,571, versus +$4,797 on E1 and +$4,914 on E3. Plausibly needs more samples to average out the added Poisson/MNL noise than the current 30,000-step budget gives a single learner — not yet tested.
- **E3 (stochastic, segmented demand): self-play learns a genuinely time-varying strategy.** Fares rise specifically during the business-traveler-heavy back third of the 30-day horizon, then drop as inventory needs clearing — visible in the day-by-day price trace, not just a single number. Self-play's load factor also drops below 1.0 for the first time (0.77/0.83) — consistent with either higher-price discipline or segmented demand simply not materializing enough buyers; not disentangled yet.
- **Self-play training-seed variance is real, not hypothetical.** A 5-seed E1 sweep (`run_seeds.py` + `aggregate.py`) found 4 seeds landing self-play B in the $23,900–$25,350 range, but one seed settled at just $18,852 — a training run where the pair landed in a meaningfully worse split. Any single-seed result above should be read with that spread in mind.
- **A reconstructed Nash/monopoly collusion index never shows a competitive phase for E1 self-play.** Solving E1's demand model as a one-shot, capacity-unconstrained game gives a $100 competitive and $225 monopoly reference fare; by that index, self-play opens already above the monopoly reference and stays there for the whole run, unlike the paper's reported "converge to competition, then rise to collusion" shape. Not yet resolved whether that's the reference's own simplification (it ignores capacity scarcity, which this market has from day one), a hyperparameter difference, or seed-specific — only checked on one seed so far.
- **Inventory size matters more than learning rate for how collusive self-play gets.** A small E1 sweep (capacity 50 to 400, single seed each) found the collusion index nearly flat across two orders of magnitude of learning rate, but rising clearly with scarcer inventory and falling below the monopoly reference as inventory grows abundant relative to the market's fixed ~10 arrivals/day. At the extreme (capacity 400), load factors collapse to 0.25/0.38 and self-play's usual A > B pattern even reverses in this one run — unexplained, flagged rather than papered over.
