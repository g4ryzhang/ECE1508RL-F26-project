"""Generate training learning curves and inference trajectories from saved airline logs."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

if not __package__:  # Allow running this file directly as well as with python -m.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "airline_rl_env.logger"

from .airline_logging import DEFAULT_LOG_DIR
from .experiment_logger import diagnostics, report
from .inference_report import report_inference


def generate_reports(folders, output_dir, *, window=None, tail=1000, trend=2000, plots=True,
                     benchmark_episodes=100, plot_bin_size=1, plot_progress_points=None):
    """Write a fresh batch of reports under output_dir and return its path."""
    import pandas as pd

    groups = defaultdict(list)
    inference_runs = []
    seen = {}
    for folder in sorted(map(Path, folders)):
        meta_path = folder / "meta.json"
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            experiment, config, seed = meta["experiment"], meta["config"], meta["seed"]
        except (KeyError, ValueError, TypeError) as exc:
            raise ValueError(f"Invalid metadata in {meta_path}: {exc}") from exc
        if not experiment or Path(experiment).name != experiment or experiment in (".", ".."):
            raise ValueError(f"Invalid experiment directory name in {meta_path}: {experiment!r}")
        if (meta.get("params") or {}).get("mode") == "inference":
            inference_runs.append(folder.resolve())
            continue
        key = (experiment, config, seed)
        if key in seen:
            raise ValueError(f"{seen[key]} and {folder} both describe {key}. "
                             "Pass the run directories to include explicitly, choosing one per seed and configuration.")
        seen[key] = folder
        groups[experiment].append((folder, config, seed))
    if not groups and not inference_runs:
        raise ValueError("No logs found. Supply run directories or use --log-dir.")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    batch = output_dir / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    with TemporaryDirectory(dir=output_dir) as tmp:
        staging = Path(tmp) / "reports"
        for folder in dict.fromkeys(inference_runs):
            dest = staging / "inference" / folder.name
            suffix = 1
            while dest.exists():  # Custom run paths can share a directory name.
                suffix += 1
                dest = dest.with_name(f"{folder.name}_{suffix}")
            report_inference(folder, dest, plots=plots)
        for experiment, entries in sorted(groups.items()):
            dest = staging / experiment
            summary, _ = report([folder for folder, _, _ in entries], dest, window=window,
                                tail=tail, trend=trend, plots=plots, benchmark_episodes=benchmark_episodes,
                                plot_bin_size=plot_bin_size, plot_progress_points=plot_progress_points)
            print(f"{experiment} rolling window: {summary['rolling_window'].iat[0]} episodes")
            updates = []
            for folder, config, seed in entries:
                frame = diagnostics(folder)
                if not frame.empty:
                    updates.append(frame.assign(experiment=experiment, config=config, seed=seed))
            if updates:
                pd.concat(updates, ignore_index=True).to_csv(dest / "learner_updates.csv", index=False)
        staging.rename(batch)
    return batch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--log-dir", type=Path, default=DEFAULT_LOG_DIR,
                        help="directory containing run folders (default: project output/runs)")
    inputs.add_argument("--runs", type=Path, nargs="+", metavar="DIR",
                        help="select individual run folders instead of discovering all logs")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_LOG_DIR.parent / "reports",
                        help="parent for timestamped report folders (default: project output/reports)")
    parser.add_argument("--window", type=int, help="rolling window in episodes (default: 200, "
                        "or one fifth of the shortest run if under 200, with a minimum of 2)")
    parser.add_argument("--tail", type=int, default=1000, help="final episodes used for summary statistics")
    parser.add_argument("--trend", type=int, default=2000, help="final episodes used to estimate revenue trend")
    parser.add_argument("--no-plots", action="store_true", help="write CSV files only")
    scale = parser.add_mutually_exclusive_group()
    scale.add_argument("--plot-bin-size", type=int, default=1,
                       help="average this many consecutive episodes per training-chart point (default: 1)")
    scale.add_argument("--plot-progress-points", type=int,
                       help="map each run to a common training-progress axis and average within each point")
    parser.add_argument("--benchmark-episodes", type=int, default=100,
                        help="matched demand seeds per fare pair for collusion benchmarks (default: 100, one for E1)")
    args = parser.parse_args()
    try:
        folders = args.runs
        if folders is None:
            if not args.log_dir.is_dir():
                raise ValueError(f"Log directory does not exist: {args.log_dir}")
            folders = [meta.parent for meta in args.log_dir.glob("*/meta.json")]
        batch = generate_reports(folders, args.output_dir, window=args.window, tail=args.tail,
                                 trend=args.trend, plots=not args.no_plots, benchmark_episodes=args.benchmark_episodes,
                                 plot_bin_size=args.plot_bin_size,
                                 plot_progress_points=args.plot_progress_points)
    except ModuleNotFoundError as exc:
        parser.exit(1, f"Missing reporting dependency {exc.name!r}. Install airline_rl_env/logger/requirements.txt.\n")
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Report generation failed: {exc}\n")
    print(f"Reports for {len(folders)} run(s): {batch.resolve()}")


if __name__ == "__main__":
    main()
