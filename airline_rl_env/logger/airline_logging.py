"""Configure experiment logging and archive final checkpoints for airline trainers."""
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
import re
from shutil import copyfile

from .experiment_logger import ExperimentLogger, summarize_actions


DEFAULT_LOG_DIR = Path(__file__).resolve().parents[2] / "output" / "runs"


def add_logging_args(parser):
    parser.add_argument("--log-dir", help="parent directory for per-run logs (default: project output/runs)")
    parser.add_argument("--config-name", help="report label shared by all training seeds of a configuration")


def summarize_posted_actions(daily_prices, fares):
    """Convert actual posted fares to action indices, excluding days after sellout."""
    indices = {fare: i for i, fare in enumerate(fares)}
    return summarize_actions({
        role: [indices[day[i]] for day in daily_prices if day[i] is not None]
        for i, role in enumerate(("A", "B"))
    })


def create_experiment_logger(game, trainer, seed, params, networks, *, log_dir=None, config_name=None):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    config = config_name or trainer
    config_slug = re.sub(r"[^a-zA-Z0-9_-]", "_", config)[:80]
    folder = Path(log_dir or DEFAULT_LOG_DIR) / (
        f"{game.experiment}_{config_slug}_seed{seed}_{stamp}")
    logger = ExperimentLogger(
        folder, experiment=game.experiment, config=config, seed=seed,
        params=dict(params, trainer=trainer, market=asdict(game.market), horizon=game.horizon,
                    fares=game.fares, reward_units="dollars"),
        trainable_params=sum(p.numel() for net in networks for p in net.parameters() if p.requires_grad),
    )
    print(f"Training log: {logger.path}")
    return logger


def save_final_models(logger, save, destinations):
    """Archive this run's final models, then export to the trainers' usual paths."""
    checkpoint = logger.checkpoint(save)
    for filename, destination in destinations.items():
        path = Path(destination)
        path.parent.mkdir(parents=True, exist_ok=True)
        copyfile(checkpoint / filename, path)
