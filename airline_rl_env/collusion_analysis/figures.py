"""The three slide figures (mean fare over training for E1/E2, mean fare by
day of episode for E3), exact styling, plus a growing set of diagnostic
variants (by-agent splits, all-seeds overlays, cross-play, revenue/seats).

    python -m airline_rl_env.collusion_analysis.figures --training E1 --runs <ppo_run1> <ppo_run2> ... --dqn-runs <dqn_run1> ...
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "airline_rl_env"))
RESULTS = ROOT / "output" / "collusion_analysis" / "results_cap200"

from logger.experiment_logger import records  # noqa: E402

FARES_LOW, FARES_HIGH = 100, 450
BG = "#FAF7F2"
PPO_COLOR = "#2B7684"
DQN_COLOR = "#B4533B"
NASH_COLOR = "#7A6447"
MONO_COLOR = "#3B2A20"
FIG_W_PX, FIG_H_PX, DPI = 1600, 1120, 160


def _fig_ax():
    from matplotlib.figure import Figure
    fig = Figure(figsize=(FIG_W_PX / DPI, FIG_H_PX / DPI), dpi=DPI, facecolor=BG)
    ax = fig.add_subplot(111)
    ax.set_facecolor(BG)
    return fig, ax


def _style_common(ax, fig, out_path, ylim=(FARES_LOW, FARES_HIGH), ylabel="Mean fare ($)",
                  legend_loc="upper left", legend_handles=None):
    # Font sizes chosen so axis labels/legend clear 44px at this figure's fixed
    # 1600x1120 px / 160 dpi: px = pt * dpi / 72, so 22pt -> ~49px, 24pt -> ~53px.
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.tick_params(labelsize=22)
    ax.set_ylabel(ylabel, fontsize=24)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    if legend_handles is not None:
        legend = ax.legend(handles=legend_handles, loc=legend_loc, fontsize=22, frameon=False)
    else:
        legend = ax.legend(loc=legend_loc, fontsize=22, frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, facecolor=BG)


def _fare_series_by_pct(run_folders, n_bins=100):
    """Mean fare (both agents averaged) per training episode, binned onto a 0-100%
    x-axis, averaged across the given seeds' runs with the 1-SD-across-seeds band."""
    per_seed_binned = []
    for folder in run_folders:
        rows = list(records(folder, "episodes"))
        if not rows:
            continue
        n = len(rows)
        fares = []
        for r in rows:
            means = [r["details"]["action_stats"][ag]["mean"] for ag in ("A", "B")
                     if r["details"]["action_stats"][ag]["mean"] is not None]
            fares.append(100 + 25 * np.mean(means) if means else np.nan)
        fares = np.array(fares)
        pct = np.linspace(0, 100, n, endpoint=False) + (100 / n) / 2
        bin_edges = np.linspace(0, 100, n_bins + 1)
        binned = np.full(n_bins, np.nan)
        for b in range(n_bins):
            mask = (pct >= bin_edges[b]) & (pct < bin_edges[b + 1])
            if mask.any():
                binned[b] = np.nanmean(fares[mask])
        per_seed_binned.append(binned)
    arr = np.array(per_seed_binned)  # (n_seeds, n_bins)
    x = (np.linspace(0, 100, n_bins + 1)[:-1] + np.linspace(0, 100, n_bins + 1)[1:]) / 2
    mean = np.nanmean(arr, axis=0)
    sd = np.nanstd(arr, axis=0) if arr.shape[0] > 1 else np.zeros_like(mean)
    return x, mean, sd


def _fare_series_by_pct_per_agent(run_folders, n_bins=100):
    """Like _fare_series_by_pct, but keeps airline A and B separate instead of
    averaging them -- for inspecting within-pair (A vs B) symmetry, which the
    standard slide figure (training_figure, averaged over both airlines)
    deliberately hides."""
    per_seed_binned = {"A": [], "B": []}
    for folder in run_folders:
        rows = list(records(folder, "episodes"))
        if not rows:
            continue
        n = len(rows)
        pct = np.linspace(0, 100, n, endpoint=False) + (100 / n) / 2
        bin_edges = np.linspace(0, 100, n_bins + 1)
        for ag in ("A", "B"):
            fares = np.array([
                100 + 25 * r["details"]["action_stats"][ag]["mean"]
                if r["details"]["action_stats"][ag]["mean"] is not None else np.nan
                for r in rows
            ])
            binned = np.full(n_bins, np.nan)
            for b in range(n_bins):
                mask = (pct >= bin_edges[b]) & (pct < bin_edges[b + 1])
                if mask.any():
                    binned[b] = np.nanmean(fares[mask])
            per_seed_binned[ag].append(binned)
    x = (np.linspace(0, 100, n_bins + 1)[:-1] + np.linspace(0, 100, n_bins + 1)[1:]) / 2
    out = {}
    for ag in ("A", "B"):
        arr = np.array(per_seed_binned[ag])
        out[ag] = (np.nanmean(arr, axis=0), np.nanstd(arr, axis=0) if arr.shape[0] > 1 else np.zeros(n_bins))
    return x, out


def training_figure_by_agent(experiment, ppo_runs, dqn_runs, out_path, shade=False):
    """Diagnostic (not one of the 3 standard slide figures): 4 lines -- PPO-A, PPO-B,
    DQN-A, DQN-B -- so within-pair (A vs B) divergence is visible instead of
    averaged away. Same axes/references as training_figure for comparability."""
    bench = json.loads((RESULTS / "benchmarks.json").read_text())[experiment]
    fig, ax = _fig_ax()
    for color, label, runs in ((PPO_COLOR, "PPO", ppo_runs), (DQN_COLOR, "DQN", dqn_runs)):
        if not runs:
            continue
        x, by_agent = _fare_series_by_pct_per_agent(runs)
        for ag, style in (("A", "-"), ("B", "--")):
            mean, sd = by_agent[ag]
            ax.plot(x, mean, color=color, linewidth=2.5, linestyle=style, label=f"{label} {ag}")
            if shade:
                ax.fill_between(x, mean - sd, mean + sd, color=color, alpha=0.12, linewidth=0)
    _draw_refs(ax, bench)
    ax.set_xlabel("Training completed (%)", fontsize=24)
    ax.set_xlim(0, 100)
    _style_common(ax, fig, out_path)


def _draw_refs(ax, bench):
    nash_fare = bench["nash_main"]["fare_a"] if bench.get("nash_main") else None
    mono_fare = bench["monopoly_symmetric"]["fare_a"]
    if nash_fare is not None:
        ax.axhline(nash_fare, color=NASH_COLOR, linestyle="--", linewidth=2,
                   label=f"Nash (${nash_fare:.0f})")
    ax.axhline(mono_fare, color=MONO_COLOR, linestyle=":", linewidth=2,
               label=f"Monopoly (${mono_fare:.0f})")


def training_figure(experiment, ppo_runs, dqn_runs, out_path):
    bench = json.loads((RESULTS / "benchmarks.json").read_text())[experiment]
    fig, ax = _fig_ax()
    if ppo_runs:
        x, mean, sd = _fare_series_by_pct(ppo_runs)
        ax.plot(x, mean, color=PPO_COLOR, linewidth=2.5, label="PPO")
        ax.fill_between(x, mean - sd, mean + sd, color=PPO_COLOR, alpha=0.18, linewidth=0)
    if dqn_runs:
        x, mean, sd = _fare_series_by_pct(dqn_runs)
        ax.plot(x, mean, color=DQN_COLOR, linewidth=2.5, label="DQN")
        ax.fill_between(x, mean - sd, mean + sd, color=DQN_COLOR, alpha=0.18, linewidth=0)
    _draw_refs(ax, bench)
    ax.set_xlabel("Training completed (%)", fontsize=24)
    ax.set_xlim(0, 100)
    _style_common(ax, fig, out_path)


def fare_by_day_figure(experiment, ppo_day_paths, dqn_day_paths, out_path):
    bench = json.loads((RESULTS / "benchmarks.json").read_text())[experiment]
    fig, ax = _fig_ax()
    days = np.arange(1, 31)
    for color, label, paths in ((PPO_COLOR, "PPO", ppo_day_paths), (DQN_COLOR, "DQN", dqn_day_paths)):
        if not paths:
            continue
        stacks = []
        for p in paths:
            d = json.loads(Path(p).read_text())
            a = np.array(d["fare_path_day_mean_a"])
            b = np.array(d["fare_path_day_mean_b"])
            stacks.append(np.nanmean(np.vstack([a, b]), axis=0))
        stacks = np.array(stacks)
        mean = np.nanmean(stacks, axis=0)
        sd = np.nanstd(stacks, axis=0) if stacks.shape[0] > 1 else np.zeros_like(mean)
        ax.plot(days, mean, color=color, linewidth=2.5, label=label)
        ax.fill_between(days, mean - sd, mean + sd, color=color, alpha=0.18, linewidth=0)
    _draw_refs(ax, bench)
    ax.set_xlabel("Day", fontsize=24)
    ax.set_xlim(1, 30)
    _style_common(ax, fig, out_path)


def fare_by_day_figure_by_agent(experiment, ppo_day_paths, dqn_day_paths, out_path, shade=True):
    """Diagnostic (not one of the 3 standard slide figures): 4 lines -- PPO-A, PPO-B,
    DQN-A, DQN-B -- instead of fare_by_day_figure's 2 (averaged over both
    airlines), so within-pair (A vs B) divergence in the day-by-day fare path
    is visible rather than averaged away."""
    bench = json.loads((RESULTS / "benchmarks.json").read_text())[experiment]
    fig, ax = _fig_ax()
    days = np.arange(1, 31)
    for color, label, paths in ((PPO_COLOR, "PPO", ppo_day_paths), (DQN_COLOR, "DQN", dqn_day_paths)):
        if not paths:
            continue
        stacks = {"A": [], "B": []}
        for p in paths:
            d = json.loads(Path(p).read_text())
            stacks["A"].append(np.array(d["fare_path_day_mean_a"]))
            stacks["B"].append(np.array(d["fare_path_day_mean_b"]))
        for ag, style in (("A", "-"), ("B", "--")):
            arr = np.array(stacks[ag])
            mean = np.nanmean(arr, axis=0)
            sd = np.nanstd(arr, axis=0) if arr.shape[0] > 1 else np.zeros_like(mean)
            ax.plot(days, mean, color=color, linewidth=2.5, linestyle=style, label=f"{label} {ag}")
            if shade:
                ax.fill_between(days, mean - sd, mean + sd, color=color, alpha=0.12, linewidth=0)
    _draw_refs(ax, bench)
    ax.set_xlabel("Day", fontsize=24)
    ax.set_xlim(1, 30)
    _style_common(ax, fig, out_path)


def _day_path_sold_and_revenue(path, capacity):
    """Reconstructs per-seed day-by-day seats-sold and revenue curves from the
    saved mean fare and mean remaining-inventory arrays (both already averaged
    over eval episodes for that seed): seats sold on day t = remaining[t-1] -
    remaining[t] (remaining[-1] := capacity), revenue[t] = fare[t] * sold[t].
    Fare is NaN on days an airline is already sold out -- treated as 0 revenue,
    which is correct since sold[t] is ~0 those days too. This is an
    approximation (mean-of-fare times mean-of-sold, not mean-of-revenue), same
    simplification the existing fare-by-day figures already make by plotting
    per-seed means rather than raw per-episode arrays."""
    d = json.loads(Path(path).read_text())
    out = {}
    for ag in ("a", "b"):
        fare = np.nan_to_num(np.array(d[f"fare_path_day_mean_{ag}"]), nan=0.0)
        remaining = np.array(d[f"inventory_path_day_mean_{ag}"])
        prev = np.concatenate([[capacity], remaining[:-1]])
        sold = np.clip(prev - remaining, 0, None)
        out[ag.upper()] = dict(sold=sold, revenue=fare * sold)
    return out


def _by_agent_day_figure(experiment, ppo_day_paths, dqn_day_paths, out_path, extract, ylabel,
                         shade=True, cumulative=True):
    """Shared plotting loop for the by-day diagnostics (revenue, seats sold,
    cumulative or not): 4 lines -- PPO-A, PPO-B, DQN-A, DQN-B -- same A/B-split
    convention as training_figure_by_agent and fare_by_day_figure_by_agent.
    `extract(day_path_dict) -> {"A": per-day array, "B": per-day array}` picks
    which reconstructed quantity to plot; `cumulative` controls whether it's
    cumsum'd first or plotted as the raw per-day value."""
    bench = json.loads((RESULTS / "benchmarks.json").read_text())[experiment]
    capacity = bench["capacity"]
    fig, ax = _fig_ax()
    days = np.arange(1, 31)
    ymax = 0
    for color, label, paths in ((PPO_COLOR, "PPO", ppo_day_paths), (DQN_COLOR, "DQN", dqn_day_paths)):
        if not paths:
            continue
        stacks = {"A": [], "B": []}
        for p in paths:
            per_agent = _day_path_sold_and_revenue(p, capacity)
            vals = extract(per_agent)
            stacks["A"].append(np.cumsum(vals["A"]) if cumulative else vals["A"])
            stacks["B"].append(np.cumsum(vals["B"]) if cumulative else vals["B"])
        for ag, style in (("A", "-"), ("B", "--")):
            arr = np.array(stacks[ag])
            mean = np.nanmean(arr, axis=0)
            sd = np.nanstd(arr, axis=0) if arr.shape[0] > 1 else np.zeros_like(mean)
            ax.plot(days, mean, color=color, linewidth=2.5, linestyle=style, label=f"{label} {ag}")
            if shade:
                ax.fill_between(days, mean - sd, mean + sd, color=color, alpha=0.12, linewidth=0)
            ymax = max(ymax, float(np.nanmax(mean + sd)))
    ax.set_xlabel("Day", fontsize=24)
    ax.set_xlim(1, 30)
    _style_common(ax, fig, out_path, ylim=(0, ymax * 1.08), ylabel=ylabel, legend_loc="upper left")


def cumulative_revenue_by_day_figure_by_agent(experiment, ppo_day_paths, dqn_day_paths, out_path, shade=True):
    """Diagnostic: cumulative revenue by day of episode, 4 lines (PPO-A, PPO-B,
    DQN-A, DQN-B)."""
    _by_agent_day_figure(experiment, ppo_day_paths, dqn_day_paths, out_path,
                        extract=lambda d: {ag: d[ag]["revenue"] for ag in ("A", "B")},
                        ylabel="Cumulative revenue ($)", shade=shade)


def cumulative_seats_sold_by_day_figure_by_agent(experiment, ppo_day_paths, dqn_day_paths, out_path, shade=True):
    """Diagnostic: cumulative seats sold by day of episode, 4 lines (PPO-A,
    PPO-B, DQN-A, DQN-B) -- same reconstruction as the revenue version, just
    plotting seats instead of fare x seats."""
    _by_agent_day_figure(experiment, ppo_day_paths, dqn_day_paths, out_path,
                        extract=lambda d: {ag: d[ag]["sold"] for ag in ("A", "B")},
                        ylabel="Cumulative seats sold", shade=shade)


def seats_sold_by_day_figure_by_agent(experiment, ppo_day_paths, dqn_day_paths, out_path, shade=True):
    """Diagnostic: seats sold ON each day of the episode (not cumulative), 4
    lines (PPO-A, PPO-B, DQN-A, DQN-B)."""
    _by_agent_day_figure(experiment, ppo_day_paths, dqn_day_paths, out_path,
                        extract=lambda d: {ag: d[ag]["sold"] for ag in ("A", "B")},
                        ylabel="Seats sold that day", shade=shade, cumulative=False)


def fare_by_day_figure_all_seeds(experiment, ppo_day_paths, dqn_day_paths, out_path):
    """Diagnostic: every individual seed's fare-by-day trajectory drawn as its
    own line (no mean/SD collapse) -- lets you see the actual seed-to-seed
    spread directly instead of through a shaded band. A and B are still
    averaged together per seed (same convention as fare_by_day_figure), so
    this is "5 lines per algorithm," not 20."""
    import matplotlib.lines as mlines
    bench = json.loads((RESULTS / "benchmarks.json").read_text())[experiment]
    fig, ax = _fig_ax()
    days = np.arange(1, 31)
    proxies = []
    for color, label, paths in ((PPO_COLOR, "PPO", ppo_day_paths), (DQN_COLOR, "DQN", dqn_day_paths)):
        if not paths:
            continue
        for p in paths:
            d = json.loads(Path(p).read_text())
            a = np.array(d["fare_path_day_mean_a"])
            b = np.array(d["fare_path_day_mean_b"])
            curve = np.nanmean(np.vstack([a, b]), axis=0)
            ax.plot(days, curve, color=color, linewidth=1.6, alpha=0.7)
        proxies.append(mlines.Line2D([], [], color=color, linewidth=2.5, label=label))
    _draw_refs(ax, bench)
    # Per-seed lines are unlabeled (avoids a 10-entry legend); only the Nash/Monopoly
    # axhlines from _draw_refs carry labels, so grab those to add to our PPO/DQN proxies.
    ref_handles, _ = ax.get_legend_handles_labels()
    ax.set_xlabel("Day", fontsize=24)
    ax.set_xlim(1, 30)
    _style_common(ax, fig, out_path, legend_handles=proxies + ref_handles)


def fare_by_day_figure_all_seeds_by_agent(experiment, ppo_day_paths, dqn_day_paths, out_path):
    """Diagnostic: every individual seed's fare-by-day trajectory, A and B
    NOT averaged -- 5 seeds x 2 agents x 2 algorithms = 20 lines (10 solid
    "A" lines, 10 dashed "B" lines, split 5/5 by color between PPO and DQN).
    Same no-mean/SD-collapse idea as fare_by_day_figure_all_seeds, but also
    keeps the within-pair A/B split visible, same convention as
    fare_by_day_figure_by_agent."""
    import matplotlib.lines as mlines
    bench = json.loads((RESULTS / "benchmarks.json").read_text())[experiment]
    fig, ax = _fig_ax()
    days = np.arange(1, 31)
    proxies = []
    for color, label, paths in ((PPO_COLOR, "PPO", ppo_day_paths), (DQN_COLOR, "DQN", dqn_day_paths)):
        if not paths:
            continue
        for p in paths:
            d = json.loads(Path(p).read_text())
            for ag, style in (("a", "-"), ("b", "--")):
                curve = np.array(d[f"fare_path_day_mean_{ag}"])
                ax.plot(days, curve, color=color, linewidth=1.4, linestyle=style, alpha=0.7)
        for ag_label, style in (("A", "-"), ("B", "--")):
            proxies.append(mlines.Line2D([], [], color=color, linewidth=2.5, linestyle=style,
                                         label=f"{label} {ag_label}"))
    _draw_refs(ax, bench)
    ref_handles, _ = ax.get_legend_handles_labels()
    ax.set_xlabel("Day", fontsize=24)
    ax.set_xlim(1, 30)
    _style_common(ax, fig, out_path, legend_handles=proxies + ref_handles)


def cross_play_fare_by_day_figure(experiment, cross_day_path, out_path):
    """Diagnostic: mean fare by day of episode when every PPO checkpoint is
    paired against every DQN checkpoint (see cross_play_fare_by_day.py -- 100
    matchups, PPO always role A, DQN always role B). The SD band here is
    across those 100 matchups, which mixes which-PPO-seed/role,
    which-DQN-seed/role, and residual eval noise into one band -- a
    descriptive summary of spread across matchups, not a clean single-source
    error bar like the self-play day-path figures' seed-only SD."""
    bench = json.loads((RESULTS / "benchmarks.json").read_text())[experiment]
    d = json.loads(Path(cross_day_path).read_text())
    fig, ax = _fig_ax()
    days = np.arange(1, 31)
    for color, label, key in ((PPO_COLOR, "PPO (vs. any DQN)", "ppo_curves"),
                              (DQN_COLOR, "DQN (vs. any PPO)", "dqn_curves")):
        arr = np.array(d[key])  # (100, 30)
        mean = np.nanmean(arr, axis=0)
        sd = np.nanstd(arr, axis=0)
        ax.plot(days, mean, color=color, linewidth=2.5, label=label)
        ax.fill_between(days, mean - sd, mean + sd, color=color, alpha=0.18, linewidth=0)
    _draw_refs(ax, bench)
    ax.set_xlabel("Day", fontsize=24)
    ax.set_xlim(1, 30)
    _style_common(ax, fig, out_path)


def cross_play_revenue_by_day_figure(experiment, cross_day_path, out_path, cumulative=True):
    """Diagnostic: revenue by day of episode across the same 100 PPO-vs-DQN
    matchups as cross_play_fare_by_day_figure, reconstructed the same way as
    _day_path_sold_and_revenue (seats sold on day t = remaining[t-1] -
    remaining[t], revenue[t] = fare[t] * sold[t])."""
    bench = json.loads((RESULTS / "benchmarks.json").read_text())[experiment]
    capacity = bench["capacity"]
    d = json.loads(Path(cross_day_path).read_text())
    fig, ax = _fig_ax()
    days = np.arange(1, 31)
    ymax = 0
    for color, label, fare_key, rem_key in (
        (PPO_COLOR, "PPO (vs. any DQN)", "ppo_curves", "ppo_remaining"),
        (DQN_COLOR, "DQN (vs. any PPO)", "dqn_curves", "dqn_remaining"),
    ):
        fares = np.nan_to_num(np.array(d[fare_key]), nan=0.0)  # (100, 30)
        remaining = np.array(d[rem_key])  # (100, 30)
        prev = np.concatenate([np.full((remaining.shape[0], 1), capacity), remaining[:, :-1]], axis=1)
        sold = np.clip(prev - remaining, 0, None)
        revenue = fares * sold
        if cumulative:
            revenue = np.cumsum(revenue, axis=1)
        mean = np.nanmean(revenue, axis=0)
        sd = np.nanstd(revenue, axis=0)
        ax.plot(days, mean, color=color, linewidth=2.5, label=label)
        ax.fill_between(days, mean - sd, mean + sd, color=color, alpha=0.18, linewidth=0)
        ymax = max(ymax, float(np.nanmax(mean + sd)))
    ax.set_xlabel("Day", fontsize=24)
    ax.set_xlim(1, 30)
    ylabel = "Cumulative revenue ($)" if cumulative else "Revenue that day ($)"
    _style_common(ax, fig, out_path, ylim=(0, ymax * 1.08), ylabel=ylabel, legend_loc="upper left")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--kind", choices=["training", "fare_by_day"], required=True)
    p.add_argument("--experiment", required=True)
    p.add_argument("--ppo-runs", nargs="*", default=[])
    p.add_argument("--dqn-runs", nargs="*", default=[])
    p.add_argument("--ppo-day-paths", nargs="*", default=[])
    p.add_argument("--dqn-day-paths", nargs="*", default=[])
    p.add_argument("--out", required=True)
    args = p.parse_args()
    (RESULTS / "figs").mkdir(parents=True, exist_ok=True)
    if args.kind == "training":
        training_figure(args.experiment, args.ppo_runs, args.dqn_runs, args.out)
    else:
        fare_by_day_figure(args.experiment, args.ppo_day_paths, args.dqn_day_paths, args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
