# ECE1508RL-F26-project

A two-airline competitive pricing environment and RL agents (PPO, DQN) trained
to study tacit collusion in simultaneous pricing games, following
[Friedrich, Pásztor & Ramponi (AAMAS 2025)](https://www.ifaamas.org/Proceedings/aamas2025/pdfs/p803.pdf).
Two airlines post simultaneous daily fares over a finite horizon, each trying
to maximize its own revenue; we train independent agents against each other
and measure how close their learned behavior sits to competitive vs.
monopoly (collusive) pricing.

Project for ECE1508 Reinforcement Learning, Fall 2026.

## Quickstart

```sh
python -m pip install -r requirements.txt
jupyter notebook demo.ipynb
```

[`demo.ipynb`](demo.ipynb) runs top to bottom and reproduces the full analysis
pipeline — Nash/monopoly benchmarks, non-learning baselines, evaluation of
every trained PPO/DQN checkpoint, cross-play, forced deviation, and figures —
**from the checkpoints already committed in this repo, with no retraining**.
It finishes in about 4 minutes (the cross-play section, which runs every
PPO-checkpoint x DQN-checkpoint matchup, is most of that time).

One scope note, explained in full in the notebook itself: two of the three
required slide figures (`slide_E1_training.png`, `slide_E2_training.png`) show
fare trajectories *during* training, which needs per-episode training logs
that are gitignored (large, regenerable training exhaust, not results). The
notebook displays the already-committed copies of those two instead of
recomputing them; everything else, including the third slide figure, is
regenerated live.

## Repo layout

| Path | What's there |
|---|---|
| `airline_rl_env/airline_env.py` | The environment itself (`AirlineEnv`, `Market`, `FixedOpponentEnv`) — see [`airline_rl_env/README.md`](airline_rl_env/README.md) for the full API, observation/action spec, and experiment definitions (E1–E3) |
| `airline_rl_env/ppo/` | PPO training (vs. a fixed opponent, and self-play) — see [`airline_rl_env/ppo/README.md`](airline_rl_env/ppo/README.md) |
| `airline_rl_env/DQN/` | DQN training (`train_dqn.py`, `dqn_agent.py`) — run `python -m airline_rl_env.DQN.train_dqn --experiment E3` |
| `airline_rl_env/collusion_analysis/` | The analysis pipeline `demo.ipynb` drives — Nash/monopoly benchmarks, baselines, evaluation, cross-play, figures — see [`airline_rl_env/collusion_analysis/README.md`](airline_rl_env/collusion_analysis/README.md) for the full pipeline table and how to regenerate any individual figure |
| `airline_rl_env/logger/` | Shared experiment logging/reporting used by both trainers — see [`airline_rl_env/logger/README.md`](airline_rl_env/logger/README.md) |
| `figures/collusion_analysis/` | Tracked PNGs (benchmarks, evaluation, cross-play, training-progress figures) |
| `demo.ipynb` | Click-through reproduction notebook (see Quickstart above) |

## Setup

Requires Python 3.10+.

```sh
python -m pip install -r requirements.txt
python -m unittest -v   # from airline_rl_env/ — the environment's own tests
```

`requirements.txt` at the repo root includes everything needed to run the
notebook (`jupyter`, `ipykernel`, `nbformat`) on top of the environment/training
dependencies (`numpy`, `gymnasium`, `torch`, `pandas`, `matplotlib`).

## Training your own agents

```sh
cd airline_rl_env
python ppo/ppo_selfplay.py --experiment E3        # PPO self-play
python -m DQN.train_dqn --experiment E3           # DQN self-play
```

See each module's README (linked above) for the full flag reference and
design notes. Checkpoints land under `ppo/checkpoints/` / `DQN/checkpoints/`
(gitignored by default; only the final checkpoints used for the committed
results are tracked, under the `fare_wars/` subfolders).

## Findings

Per-experiment (E1/E2/E3) self-play outcomes relative to Nash/monopoly
references, PPO vs. DQN, cross-play, and the capacity-140 vs. capacity-200
comparison are covered in the final report. `ppo/README.md` (linked above,
"What we've found so far") also carries some tracked, module-specific notes.
