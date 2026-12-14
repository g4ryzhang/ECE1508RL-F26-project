"""Plot day-by-day trajectories from a saved inference run."""
import json
from pathlib import Path

from .experiment_logger import records


def report_inference(folder, output_dir, *, plots=True):
    """Write step data, individual trajectories and per-airline mean/SD plots."""
    import pandas as pd

    folder = Path(folder)
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    if meta.get("params", {}).get("mode") != "inference":
        raise ValueError(f"Expected an inference run in {folder}")

    rows = []
    for step in records(folder, "steps"):
        details = step["details"]
        for i, agent in enumerate(meta["agents"]):
            rows.append((details["env_seed"], agent, step["day"], details["actions"][i],
                         step["rewards"][agent], details["remaining"][i]))
    if not rows:
        raise ValueError(f"No inference steps in {folder / 'steps.jsonl'}")
    frame = pd.DataFrame(rows, columns=["env_seed", "agent", "timestep", "action", "revenue", "remaining"])
    frame = frame.sort_values(["env_seed", "agent", "timestep"])
    frame["action"] = frame["action"].astype("Int64")  # Missing after sellout; zero is a real fare index.

    dest = Path(output_dir)
    dest.mkdir(parents=True, exist_ok=False)
    frame.to_csv(dest / "inference_trajectories.csv", index=False)
    if plots:
        _plot_trajectories(frame, meta, dest)
    return dest


def _plot_trajectories(frame, meta, dest):
    import numpy as np
    from matplotlib import colormaps
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    seeds = frame.env_seed.unique()  # Sorted by report_inference.
    seed_position = {seed: i for i, seed in enumerate(seeds)}
    agents = meta["agents"]
    styles = dict(zip(agents, ("-", "--")))
    trajectories = list(frame.groupby(["env_seed", "agent"], sort=False))
    # Each logged row is one seed's observation for this airline and day.
    by_day = frame.groupby(["agent", "timestep"])[["action", "revenue", "remaining"]].agg(["mean", "std"])
    small_run = len(trajectories) <= 12
    cmap = colormaps["tab10" if small_run else "viridis"]
    norm = Normalize(0, max(1, len(seeds) - 1))
    capacity = meta["params"]["market"]["capacity"]
    description = f"{meta['experiment']}  /  {meta['config']}  /  {capacity} seats per airline"
    last_day = frame.timestep.max()

    for field, trajectory_name, mean_name, title, ylabel in (
        ("action", "actions", "mean_action", "Pricing actions", "Fare action index"),
        ("revenue", "revenue", "mean_revenue", "Daily revenue", "Revenue earned per timestep ($)"),
        ("remaining", "inventory", "mean_inventory", "Remaining inventory", "Seats after timestep"),
    ):
        fig = Figure(figsize=(9, 5), layout="constrained")
        ax = fig.subplots()
        for (seed, agent), trajectory in trajectories:
            position = seed_position[seed]
            color = cmap(position) if small_run else cmap(norm(position))
            ax.plot(trajectory.timestep, trajectory[field].to_numpy(dtype=float, na_value=np.nan),
                    label=f"{agent} · seed {seed}", color=color, linestyle=styles[agent],
                    drawstyle="steps-mid" if field == "action" else "default",
                    marker=".", markersize=3 if small_run else 2, lw=1.4 if small_run else 0.8,
                    alpha=1 if small_run else 0.6)
        ax.set_title(f"{title}\n{description}", loc="left")
        ax.set(xlabel="Environment timestep (day)", ylabel=ylabel, xlim=(0.5, last_day + 0.5))
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, min_n_ticks=1))
        if field == "action":
            ax.set_ylim(-0.5, len(meta["params"]["fares"]) - 0.5)
            ax.yaxis.set_major_locator(MaxNLocator(integer=True, min_n_ticks=1))
        elif field == "remaining":
            ax.set_ylim(-0.02 * capacity, 1.02 * capacity)
        else:
            ax.set_ylim(bottom=0)
        ax.grid(axis="y", alpha=0.2)
        if small_run:
            ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), frameon=False)
        else:
            # Keep all lines visible without a legend entry for every seed/agent pair.
            handles = [Line2D([], [], color="0.25", linestyle=styles[a], label=f"Airline {a}") for a in agents]
            ax.legend(handles=handles, loc="upper right", frameon=False)
            ticks = np.linspace(0, len(seeds) - 1, min(6, len(seeds)), dtype=int)
            bar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=ax, ticks=ticks)
            bar.set_ticks(ticks, labels=[str(seeds[i]) for i in ticks])
            bar.set_label("Environment seed")
        fig.savefig(dest / f"{trajectory_name}_vs_timestep.png", dpi=150)
        fig.clear()

        fig = Figure(figsize=(9, 5), layout="constrained")
        ax = fig.subplots()
        for agent in agents:
            stats = by_day[field].xs(agent, level="agent")
            days = stats.index.to_numpy()
            mean = stats["mean"].to_numpy(dtype=float, na_value=np.nan)
            sd = stats["std"].to_numpy(dtype=float, na_value=np.nan)
            line, = ax.plot(days, mean, label=f"Airline {agent}", linestyle=styles[agent],
                            marker=".", lw=2, drawstyle="steps-mid" if field == "action" else "default")
            band_days, lower, upper = days, mean - sd, mean + sd
            valid = np.flatnonzero(np.isfinite(sd))
            if valid.size == 0:
                continue
            if valid.size == 1:
                # Give a band observed on just one day visible width.
                i = valid[0]
                band_days = days[i] + np.array([-0.2, 0.2])
                lower, upper = lower[i], upper[i]
            ax.fill_between(band_days, lower, upper, color=line.get_color(), alpha=0.18,
                            step="mid" if field == "action" else None, linewidth=0)
        ax.set_title(f"Mean {title.lower()} across seeds\n{description}", loc="left")
        ax.set(xlabel="Environment timestep (day)", ylabel=ylabel, xlim=(0.5, last_day + 0.5))
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, min_n_ticks=1))
        ax.grid(axis="y", alpha=0.2)
        ax.legend(title="Shading shows ±1 sample SD where available", frameon=False)
        fig.savefig(dest / f"{mean_name}_vs_timestep.png", dpi=150)
        fig.clear()
