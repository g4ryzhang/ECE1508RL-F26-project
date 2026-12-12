"""Launch N independent training runs (different --seed each) of ppo_fixed.py
or ppo_selfplay.py, saving every seed's checkpoint(s) under a seed-indexed
name. Pairs with aggregate.py, which discovers these and reports results
across training seeds, not just across evaluation seeds for one policy.

Why this exists: every result in this project so far came from training
ONE seed per setting. The reference paper (temp/Note.md) is explicit that
this isn't enough -- "one seed proves nothing... report medians and spread
over at least 10 seeds, ideally 40" -- and specifically warns that
self-play results "vary a lot between seeds." This is the tool to actually
check that, instead of assuming it.

All arguments after `algo` are forwarded verbatim to the underlying
training script (so any of its flags work here too: --experiment,
--total-timesteps, --num-envs, --fixed-fare, ...). --seed and the
checkpoint flag(s) are set by this script per iteration and override
anything forwarded with the same name.

    python run_seeds.py ppo_fixed --tag E3_250 --experiment E3 --fixed-fare 250 \\
        --total-timesteps 900000 --num-envs 32 --num-seeds 10

    python run_seeds.py ppo_selfplay --tag E3 --experiment E3 \\
        --total-timesteps 900000 --num-envs 32 --num-seeds 10
"""
import argparse
import os
import subprocess
import sys

PPO_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "ppo")
SCRIPTS = {"ppo_fixed": "ppo_fixed.py", "ppo_selfplay": "ppo_selfplay.py"}
DEFAULT_NUM_SEEDS = 10  # the reference paper's stated minimum ("at least 10, ideally 40")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("algo", choices=sorted(SCRIPTS), help="which training script to repeat")
    p.add_argument("--num-seeds", type=int, default=DEFAULT_NUM_SEEDS)
    p.add_argument("--seed-start", type=int, default=1)
    p.add_argument("--tag", default=None, help="label embedded in each checkpoint's filename "
                                                 "(e.g. the experiment name) -- defaults to `algo`")
    p.add_argument("--checkpoint-dir", default=os.path.join(PPO_DIR, "checkpoints", "seeds"),
                    help="where seed-indexed checkpoints are written")
    return p.parse_known_args()  # unknown args are forwarded to the training script


def main():
    args, extra = parse_args()
    script = os.path.join(PPO_DIR, SCRIPTS[args.algo])
    tag = args.tag or args.algo
    os.makedirs(args.checkpoint_dir, exist_ok=True)

    paths = []
    for i, seed in enumerate(range(args.seed_start, args.seed_start + args.num_seeds), start=1):
        print(f"\n=== {args.algo} seed {seed} ({i}/{args.num_seeds}) ===")
        if args.algo == "ppo_fixed":
            ckpt = os.path.join(args.checkpoint_dir, f"{tag}_seed{seed}.pt")
            cmd = [sys.executable, script] + extra + ["--seed", str(seed), "--checkpoint", ckpt]
            subprocess.run(cmd, check=True)
            paths.append(ckpt)
        else:
            ckpt_a = os.path.join(args.checkpoint_dir, f"{tag}_seed{seed}_A.pt")
            ckpt_b = os.path.join(args.checkpoint_dir, f"{tag}_seed{seed}_B.pt")
            cmd = [sys.executable, script] + extra + [
                "--seed", str(seed), "--checkpoint-a", ckpt_a, "--checkpoint-b", ckpt_b]
            subprocess.run(cmd, check=True)
            paths.append((ckpt_a, ckpt_b))

    print(f"\nTrained {args.num_seeds} seeds ({args.algo}, tag={tag!r}). Checkpoints:")
    for p in paths:
        print(" ", p)
    print(f"\nAggregate with: python aggregate.py --mode "
          f"{'fixed --opponent fixed:250' if args.algo == 'ppo_fixed' else 'selfplay'} --tag {tag}")
    return paths


if __name__ == "__main__":
    main()
