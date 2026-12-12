"""Aggregate evaluation results across multiple INDEPENDENTLY TRAINED seeds.

Not to be confused with evaluation seeds (which vary demand for one fixed,
already-trained policy -- see evaluate.py's --seeds). This varies the
TRAINING run itself: it discovers checkpoints produced by run_seeds.py and
reports the median and spread of each metric across them. This is the
axis of variation the reference paper insists on ("one seed proves
nothing... report medians and spread over at least 10 seeds" -- see
temp/Note.md) and that every result reported earlier in this project was
missing.

Two modes:
  --mode selfplay --tag <tag>
      Discovers (A, B) checkpoint pairs from run_seeds.py ppo_selfplay runs
      and evaluates each seed's A against its own B (head-to-head), unless
      --opponent is given, in which case each seed's A and B are instead
      evaluated separately against that fixed/random opponent.
  --mode fixed --tag <tag> --opponent <spec>
      Discovers single checkpoints from run_seeds.py ppo_fixed runs and
      evaluates each seed's checkpoint against --opponent.

Examples:
    python aggregate.py --mode selfplay --tag E3 --experiment E3
    python aggregate.py --mode selfplay --tag E3 --experiment E3 --opponent random
    python aggregate.py --mode fixed --tag E3_250 --opponent fixed:250 --experiment E3
"""
import argparse
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluate import EVAL_SEED_OFFSET, run_match  # noqa: E402

DEFAULT_CHECKPOINT_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "ppo", "checkpoints", "seeds")


def discover_fixed_seeds(checkpoint_dir, tag):
    paths = sorted(glob.glob(os.path.join(checkpoint_dir, f"{tag}_seed*.pt")))
    if not paths:
        raise FileNotFoundError(f"No checkpoints matching '{tag}_seed*.pt' in {checkpoint_dir} "
                                 "-- run run_seeds.py ppo_fixed first.")
    return paths


def discover_selfplay_seeds(checkpoint_dir, tag):
    a_paths = sorted(glob.glob(os.path.join(checkpoint_dir, f"{tag}_seed*_A.pt")))
    if not a_paths:
        raise FileNotFoundError(f"No checkpoints matching '{tag}_seed*_A.pt' in {checkpoint_dir} "
                                 "-- run run_seeds.py ppo_selfplay first.")
    pairs = []
    for a_path in a_paths:
        b_path = a_path[:-len("_A.pt")] + "_B.pt"
        if not os.path.exists(b_path):
            raise FileNotFoundError(f"Found {a_path} but not its pair {b_path}")
        pairs.append((a_path, b_path))
    return pairs


def _summarize_run(runs):
    return {
        "revenue_a": float(np.mean([r["revenue"][0] for r in runs])),
        "revenue_b": float(np.mean([r["revenue"][1] for r in runs])),
        "advantage_a": float(np.mean([r["advantage_A"] for r in runs])),
        "mean_abs_gap": float(np.mean([r["mean_absolute_gap"] for r in runs])),
    }


def aggregate(experiment, pairs, seeds, label=""):
    """pairs: list of (spec_a, spec_b), one per training seed. Prints and
    returns the median / IQR / min / max of each metric across seeds."""
    seeds = list(seeds)
    per_seed = [_summarize_run(run_match(experiment, spec_a, spec_b, seeds, verbose=False))
                for spec_a, spec_b in pairs]

    title = f" ({label})" if label else ""
    print(f"\n=== Aggregated across {len(pairs)} training seeds{title}, "
          f"{len(seeds)} eval seeds each ===")
    for key in per_seed[0]:
        values = np.array([s[key] for s in per_seed])
        lo, med, hi = np.percentile(values, [25, 50, 75])
        print(f"  {key:<14} median={med:9.1f}  IQR=[{lo:9.1f}, {hi:9.1f}]  "
              f"min={values.min():9.1f}  max={values.max():9.1f}")
    return per_seed


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=["fixed", "selfplay"], required=True)
    p.add_argument("--tag", required=True, help="the --tag used when running run_seeds.py")
    p.add_argument("--opponent", default=None, help="'fixed:<fare>' or 'random'. Required for "
                                                      "--mode fixed; optional for --mode selfplay "
                                                      "(evaluates each side against it separately "
                                                      "instead of A vs its own B)")
    p.add_argument("--experiment", choices=["E1", "E2", "E3", "E4"], default="E3")
    p.add_argument("--seeds", type=int, default=100, help="evaluation seeds per training seed")
    p.add_argument("--seed-offset", type=int, default=EVAL_SEED_OFFSET)
    p.add_argument("--checkpoint-dir", default=DEFAULT_CHECKPOINT_DIR)
    return p.parse_args()


def main():
    args = parse_args()
    eval_seeds = range(args.seed_offset, args.seed_offset + args.seeds)

    if args.mode == "fixed":
        if not args.opponent:
            raise ValueError("--mode fixed requires --opponent")
        checkpoints = discover_fixed_seeds(args.checkpoint_dir, args.tag)
        pairs = [(ckpt, args.opponent) for ckpt in checkpoints]
        return aggregate(args.experiment, pairs, eval_seeds, label=f"vs {args.opponent}")

    pairs = discover_selfplay_seeds(args.checkpoint_dir, args.tag)
    if args.opponent:
        a_results = aggregate(args.experiment, [(a, args.opponent) for a, _ in pairs],
                               eval_seeds, label=f"A vs {args.opponent}")
        b_results = aggregate(args.experiment, [(b, args.opponent) for _, b in pairs],
                               eval_seeds, label=f"B vs {args.opponent}")
        return a_results, b_results
    return aggregate(args.experiment, pairs, eval_seeds, label="A vs its own B")


if __name__ == "__main__":
    main()
