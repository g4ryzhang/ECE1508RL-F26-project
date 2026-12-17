"""Algorithm-independent training logs and comparisons. Python 3.10+.

Use a separate log directory per training seed/configuration. No RL framework
imports. pandas, numpy and matplotlib are needed only for analysis.
"""
from __future__ import annotations

import json
import math
import tempfile
import shutil
from pathlib import Path
from numbers import Integral
from collections import defaultdict
from itertools import groupby, islice
from warnings import warn
from statistics import fmean, stdev


def _scalar(x):
    if hasattr(x, "tolist"):
        return x.tolist()
    if isinstance(x, Path):
        return str(x)
    raise TypeError(f"Convert {type(x)} to a JSON-compatible value first")


def _json(obj):
    return json.dumps(obj, default=_scalar, allow_nan=False)


def _append(path, data):
    line = _json(data) + "\n"
    with path.open("a", encoding="utf-8") as f:
        f.write(line)


def _int(x, minimum=0):
    if not isinstance(x, Integral) or isinstance(x, bool) or x < minimum:
        raise ValueError(f"Expected an integer >= {minimum}, got {x}")
    return int(x)


def _values(x, agents):
    if isinstance(x, dict):
        if set(x) != set(agents):
            raise ValueError("Reward keys must match agents")
        x = [x[a] for a in agents]
    elif len(agents) == 1 and not hasattr(x, "__iter__"):
        x = [x]
    v = [float(y) for y in x]
    if len(v) != len(agents) or not all(map(math.isfinite, v)):
        raise ValueError("Provide one finite, unscaled reward per agent")
    return v


class ExperimentLogger:
    """Record metrics and checkpoints for one configuration and training seed."""

    def __init__(self, folder, *, experiment, config, seed, agents=("A", "B"),
                 params=None, trainable_params=None, record_steps=False):
        self.path = Path(folder)
        self.agents = tuple(agents)
        if (not self.agents or len(set(self.agents)) != len(self.agents)
                or any(not isinstance(a, str) or not a or a == "mean" for a in self.agents)):
            raise ValueError("Use unique agent names other than 'mean'")
        if not experiment or not config:
            raise ValueError("Provide experiment and configuration names")
        self.meta = dict(experiment=str(experiment), config=str(config),
                         seed=_int(seed), agents=self.agents, params=params or {},
                         trainable_params=None if trainable_params is None
                         else _int(trainable_params), record_steps=bool(record_steps))
        raw = _json(self.meta)
        self.path.mkdir(parents=True, exist_ok=False)
        (self.path / "meta.json").write_text(raw, encoding="utf-8")
        self.n = 0
        self.env_steps = 0
        self._day = 0
        self._returns = [0.0] * len(self.agents)
        self._updates = defaultdict(int)
        self._evaluated = set()

    def step(self, rewards, **details):
        """Call after env.step. Daily details are persisted only if requested."""
        v = _values(rewards, self.agents)
        if self.meta["record_steps"]:
            _append(self.path / "steps.jsonl",
                    dict(episode=self.n+1, day=self._day+1,
                         rewards=dict(zip(self.agents, v)), details=details))
        self._day += 1
        self._returns = [s+r for s, r in zip(self._returns, v)]

    def end_episode(self, *, seconds=None, **details):
        """Commit one episode. seconds is training time for this episode only."""
        if not self._day:
            raise ValueError("No steps recorded. Use episode() for existing totals.")
        self._commit(self._returns, self._day, seconds, details)
        self._returns = [0.0] * len(self.agents)
        self._day = 0

    def episode(self, returns, *, length=None, seconds=None, **details):
        """Alternative to step/end_episode. For history imports, omit unknowns."""
        if self._day:
            raise ValueError("Use end_episode() after step()")
        self._commit(_values(returns, self.agents), length, seconds, details)

    def _commit(self, v, length, seconds, details):
        if length is not None:
            length = _int(length, 1)
        if seconds is not None:
            seconds = float(seconds)
            if not math.isfinite(seconds) or seconds < 0:
                raise ValueError("Invalid episode duration")
        steps = None if length is None or self.env_steps is None else self.env_steps+length
        _append(self.path / "episodes.jsonl",
                dict(episode=self.n+1, env_steps=steps, length=length, seconds=seconds,
                     returns=dict(zip(self.agents, v)), details=details))
        self.n += 1
        self.env_steps = steps

    def update(self, agent, **metrics):
        """Log arbitrary numeric diagnostics at an optimizer update or rollout."""
        if agent not in self.agents or not metrics:
            raise ValueError("Supply an agent name and one or more diagnostics")
        values = {k: float(v) for k, v in metrics.items()}
        _append(self.path / "updates.jsonl",
                dict(agent=agent, update=self._updates[agent]+1,
                     completed_episodes=self.n,
                     env_steps=None if self.env_steps is None else self.env_steps+self._day,
                     metrics=values))
        self._updates[agent] += 1

    def due(self, every=500, total=None):
        """True after each interval or the final episode."""
        return not self._day and self.n > 0 and (self.n % _int(every, 1) == 0 or self.n == total)

    def checkpoint(self, save):
        """Archive model files. Episode zero is valid for a partial vector rollout."""
        if self._day:
            raise ValueError("Checkpoint at an episode boundary")
        root = self.path / "checkpoints"
        root.mkdir(exist_ok=True)
        final = root / f"ep_{self.n:06d}"
        if final.exists():
            raise FileExistsError(final)
        tmp = Path(tempfile.mkdtemp(dir=root))
        try:
            save(tmp)
            if not any(f.is_file() and f.stat().st_size for f in tmp.rglob("*")):
                raise ValueError("The callback did not save any model data")
            info = dict(**self.meta, episode=self.n, env_steps=self.env_steps,
                        logged_updates=dict(self._updates))
            (tmp / "manifest.json").write_text(_json(info), encoding="utf-8")
            tmp.rename(final)
        except BaseException:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
        return final

    def evaluation(self, benchmark, seed, returns, *, split="validation", length=None,
                   checkpoint=None, **details):
        """Import a single evaluation episode. benchmark identifies opponent AND mode."""
        k = self.n if checkpoint is None else _int(checkpoint)
        if self._day or not 0 <= k <= self.n or not benchmark or split not in ("validation", "test"):
            raise ValueError("Check episode boundary, checkpoint, benchmark and split")
        key = (k, split, benchmark, _int(seed))
        if key in self._evaluated:
            raise ValueError(f"Duplicate evaluation {key}")
        v = _values(returns, self.agents)
        _append(self.path / "evaluation.jsonl",
                dict(episode=k, split=split, benchmark=benchmark, eval_seed=int(seed),
                     length=None if length is None else _int(length, 1),
                     returns=dict(zip(self.agents, v)), details=details))
        self._evaluated.add(key)

    def evaluate(self, make_env, make_policy, seeds, *, benchmark, split="validation",
                 max_steps=10000):
        """Run a frozen joint or single-agent policy. See README for RNG isolation.

        make_policy(seed) -> callable(obs) -> accepted action (tuple for AirlineEnv).
        For dict-style multi-agent termination or vector envs, use evaluation().
        """
        if self._day or not self.n:
            raise ValueError("Evaluate at an episode boundary")
        seeds = [_int(s) for s in seeds]
        if not seeds or len(seeds) != len(set(seeds)):
            raise ValueError("Use a nonempty set of distinct evaluation seeds")
        env = make_env()
        try:
            for seed in seeds:
                act = make_policy(seed)
                obs, _ = env.reset(seed=seed)
                total = [0.0] * len(self.agents)
                for t in range(1, _int(max_steps, 1)+1):
                    obs, r, done, truncated, _ = env.step(act(obs))
                    total = [s+x for s, x in zip(total, _values(r, self.agents))]
                    if done or truncated:
                        self.evaluation(benchmark, seed, total, split=split, length=t,
                                        terminated=bool(done), truncated=bool(truncated))
                        break
                else:
                    raise RuntimeError("Evaluation exceeded max_steps")
        finally:
            if hasattr(env, "close"):
                env.close()


def summarize_actions(actions_by_agent):
    """Summarize each agent's executed, discrete actions during one episode."""
    stats = {}
    for agent, actions in actions_by_agent.items():
        count = len(actions)
        mean = fmean(actions) if count else None
        stats[agent] = dict(count=count, mean=mean, sd=stdev(actions, mean) if count > 1 else None)
    return stats


def records(folder, table="episodes"):
    """Iterate raw JSON rows without pandas. Missing optional tables yield no rows."""
    if table not in ("steps", "updates", "episodes", "evaluation"):
        raise ValueError("Unknown table")
    p = Path(folder) / (table+".jsonl")
    if p.exists():
        with p.open(encoding="utf-8") as f:
            for line in f:
                yield json.loads(line)


def _series(rows, agent):
    import pandas as pd
    return pd.Series([sum(r["returns"].values()) / len(r["returns"])
                      if agent == "mean" else r["returns"][agent] for r in rows],
                     dtype=float)


def _episode_actions(folder, rows, agents):
    stats = {r["episode"]: r.get("details", {}).get("action_stats", {}) for r in rows}
    if all(stats.values()):
        return stats
    # Older step traces can supply exact actions and flag inactive airlines via null prices.
    lengths = {r["episode"]: r["length"] for r in rows}
    for episode, days in groupby(records(folder, "steps"), key=lambda r: r["episode"]):
        if episode not in stats or stats[episode]:
            continue
        days = [day["details"] for day in days]
        if lengths[episode] is not None and len(days) != lengths[episode]:
            continue
        if all(isinstance(d.get(key), list) and len(d[key]) == len(agents)
               for d in days for key in ("actions", "prices")):
            stats[episode] = summarize_actions({
                agent: [d["actions"][i] for d in days if d["prices"][i] is not None]
                for i, agent in enumerate(agents)
            })
    return stats


_DEFAULT_WINDOW = 200


def _default_rolling_window(episodes):
    """Keep the standard window for long histories and show local trends in short ones."""
    return _DEFAULT_WINDOW if episodes >= _DEFAULT_WINDOW else max(2, episodes // 5)


def training_metrics(returns, *, window=None, tail=1000, trend=2000):
    """Return scalar summary and aligned learning curves for one raw return vector."""
    import numpy as np
    import pandas as pd
    r = pd.Series(returns, dtype=float).reset_index(drop=True)
    if r.empty or not np.isfinite(r).all():
        raise ValueError("Expected finite episode returns")
    window = _default_rolling_window(len(r)) if window is None else _int(window, 2)
    w = r.rolling(window)
    history = r.expanding()
    avg = w.mean()
    late = r.tail(_int(tail, 1))
    fit = r.tail(_int(trend, 2))
    slope = np.polyfit(np.arange(len(fit)), fit, 1)[0]*100 if len(fit)>1 else np.nan
    summary = dict(episodes=len(r), rolling_window=window, tail_n=len(late), trend_n=len(fit),
                   last_mean=late.mean(), last_sd=late.std(),
                   last_cv_pct=100*late.std()/abs(late.mean()) if late.mean() else np.nan,
                   slope_per_100=slope, normalized_auc=r.mean(),
                   max_drawdown=(avg.cummax()-avg).max())
    curves = pd.DataFrame(dict(episode=np.arange(1,len(r)+1), revenue=r, revenue_auc=r.cumsum(),
                               rolling_mean=avg, rolling_sd=w.std(),
                               cumulative_mean=history.mean(), cumulative_sd=history.std()))
    return summary, curves


def _aggregate(frame, keys, measures):
    import numpy as np
    import pandas as pd
    rng = np.random.default_rng(1508)
    output = []
    for group, subset in frame.groupby(keys, sort=True):
        row = dict(zip(keys, group))
        row["n_training_seeds"] = subset.seed.nunique()
        for m in measures:
            x = subset[m].dropna().to_numpy(dtype=float)
            row[m+"_mean"] = x.mean() if len(x) else np.nan
            row[m+"_seed_sd"] = x.std(ddof=1) if len(x)>1 else np.nan
            # Resample whole training runs, never individual training episodes.
            limits = [np.nan, np.nan]
            if len(x) >= 3:
                means = rng.choice(x, (3000,len(x)), replace=True).mean(axis=1)
                limits = np.percentile(means, [2.5,97.5])
            row[m+"_lo95"], row[m+"_hi95"] = limits
        output.append(row)
    return pd.DataFrame(output)


def _collusion_curve(meta, rows, benchmarks, benchmark_episodes):
    """Benchmark a market once, then score each joint episode on its logged dollar returns."""
    import pandas as pd

    params = meta.get("params") or {}
    experiment = meta["experiment"]
    if experiment not in ("E1", "E2", "E3", "E4") or set(meta["agents"]) != {"A", "B"}:
        return None
    if not (isinstance(params.get("market"), dict) and "capacity" in params["market"]
            and "horizon" in params and "fares" in params):
        warn(f"{meta['config']} seed {meta['seed']}: collusion index unavailable "
             "without logged market settings, horizon and fares.", stacklevel=2)
        return None

    from airline_rl_env.airline_env import Market
    from .collusion import episode_collusion_indices, estimate_constant_fare_benchmarks

    market, horizon, fares = params["market"], params["horizon"], params["fares"]
    market_json = json.dumps(market, sort_keys=True)
    key = (experiment, market_json, horizon, tuple(fares))
    seed_start = 1_000_000
    if key not in benchmarks:
        seed_count = 1 if experiment == "E1" else benchmark_episodes
        print(f"Estimating {experiment} constant-fare benchmarks for {market['capacity']} seats, "
              f"{horizon} days and {seed_count} demand seed(s).", flush=True)
        benchmarks[key] = estimate_constant_fare_benchmarks(
            experiment, range(seed_start, seed_start + seed_count), Market(**market), horizon=horizon, fares=fares)
    benchmark = benchmarks[key]
    revenues = [[r["returns"]["A"], r["returns"]["B"]] for r in rows]
    indices, gains = episode_collusion_indices(revenues, benchmark["nash_revenue"], benchmark["monopoly_revenue"])
    labels = dict(experiment=experiment, config=meta["config"], seed=meta["seed"], capacity=market["capacity"])
    curve = pd.DataFrame(dict(**labels, episode=[r["episode"] for r in rows],
                              gain_A=gains[:, 0], gain_B=gains[:, 1], collusion_index=indices))
    reference = dict(**labels, horizon=horizon, fares=json.dumps(fares), market=market_json,
                     benchmark_seed_start=seed_start, benchmark_episodes=benchmark["benchmark_episodes"],
                     nash_fare=benchmark["nash_fare"], monopoly_fare=benchmark["monopoly_fare"],
                     nash_revenue=benchmark["nash_revenue"][0], monopoly_revenue=benchmark["monopoly_revenue"][0],
                     nash_regret=benchmark["nash_regret"],
                     status="coincident benchmarks" if curve.collusion_index.isna().all() else "ok")
    return curve, reference


def report(folders, output, *, window=None, tail=1000, trend=2000, plots=True, benchmark_episodes=100,
           plot_bin_size=1, plot_progress_points=None):
    """Compare one experiment at a time. Writes CSVs and optional PNGs to a new folder."""
    import pandas as pd
    benchmark_episodes = _int(benchmark_episodes, 1)
    plot_bin_size = _int(plot_bin_size, 1)
    if plot_progress_points is not None:
        plot_progress_points = _int(plot_progress_points, 1)
        if plot_bin_size != 1:
            raise ValueError("Choose either plot_bin_size or plot_progress_points")
    if window is None:
        folders = list(folders)
        # Read at most 200 records per run to choose one comparable window for all curves.
        counts = (sum(1 for _ in islice(records(path), _DEFAULT_WINDOW)) for path in folders)
        window = _default_rolling_window(min(counts, default=0))
    else:
        window = _int(window, 2)
    summaries, curves, evaluation = [], [], []
    benchmarks, collusion_curves, references = {}, [], []
    capacities_by_config = {}
    seen, experiments = set(), set()
    roles = None
    for path in folders:
        meta = json.loads((Path(path)/"meta.json").read_text(encoding="utf-8"))
        experiments.add(meta["experiment"])
        key = (meta["config"], meta["seed"])
        market = (meta.get("params") or {}).get("market")
        capacity = market.get("capacity") if isinstance(market, dict) else None
        capacities_by_config.setdefault(key[0], set()).add(capacity)
        if key in seen or len(experiments)>1:
            raise ValueError("Compare one experiment and use distinct config/seed pairs")
        seen.add(key)
        if roles is None:
            roles = meta["agents"]
        if roles != meta["agents"]:
            raise ValueError("Use consistent agent roles across runs")
        rows = list(records(path))
        if not rows:
            raise ValueError(f"No episodes in {path}")
        collusion = _collusion_curve(meta, rows, benchmarks, benchmark_episodes)
        if collusion is not None:
            curve, reference = collusion
            collusion_curves.append(curve)
            references.append(reference)
        if plots and len(rows) < window:
            warn(f"{path}: only {len(rows)} completed episode(s) for a {window}-episode window. "
                 "This run has no full window for rolling mean or sample SD.", stacklevel=2)
        ev = list(records(path, "evaluation"))
        actions = _episode_actions(path, rows, roles)
        for a in roles + (["mean"] if len(roles)>1 else []):
            labels = dict(experiment=meta["experiment"], config=key[0], seed=key[1], agent=a)
            stats, df = training_metrics(_series(rows,a), window=window, tail=tail, trend=trend)
            if a in roles:
                action_stats = [actions[r["episode"]].get(a, {}) for r in rows]
                for field in ("count", "mean", "sd"):
                    df["action_" + field] = [s.get(field) for s in action_stats]
            stats["train_seconds"] = (sum(x["seconds"] for x in rows)
                                      if all(x["seconds"] is not None for x in rows) else None)
            summaries.append(dict(**labels, **stats, env_steps=rows[-1]["env_steps"],
                                  trainable_params=meta["trainable_params"]))
            curves.append(df.assign(**labels, env_steps=[x["env_steps"] for x in rows]))
            for row, value in zip(ev, _series(ev,a)):
                evaluation.append(dict(**labels, episode=row["episode"], benchmark=row["benchmark"],
                                       split=row["split"], eval_seed=row["eval_seed"], revenue=value))
    if not summaries:
        raise ValueError("Supply at least one run")
    dest = Path(output)
    dest.mkdir(parents=True, exist_ok=False)
    def write(frame, name):
        frame.to_csv(dest / (name+".csv"), index=False)
    s = pd.DataFrame(summaries)
    c = pd.concat(curves, ignore_index=True)
    write(s, "training_by_seed")
    write(c, "learning_curves")
    joint = pd.concat(collusion_curves, ignore_index=True) if collusion_curves else pd.DataFrame()
    if not joint.empty:
        write(joint, "collusion_index")
        write(pd.DataFrame(references), "collusion_benchmarks")
    base = ["experiment","config","agent"]
    write(_aggregate(s, base+["episodes"], ["last_mean","last_cv_pct","normalized_auc",
                                            "slope_per_100","max_drawdown"]), "training_summary")
    v = pd.DataFrame()
    if evaluation:
        raw = pd.DataFrame(evaluation)
        write(raw, "evaluation_episodes")
        evkeys = base+["split","benchmark","episode"]
        v = (raw.groupby(evkeys+["seed"]).revenue
             .agg(score="mean", evaluation_sd="std", n_eval="size").reset_index())
        write(v, "evaluation_by_seed")
        write(_aggregate(v, evkeys, ["score"]), "evaluation_summary")
    if plots:
        _plots(dest, c, s, v, window, tail, joint, capacities_by_config,
               plot_bin_size, plot_progress_points)
    return s, v


def _plots(dest, c, s, v, window, tail, joint, capacities_by_config, plot_bin_size,
           plot_progress_points):
    from matplotlib.figure import Figure
    import re
    def fig_ax():
        fig = Figure(figsize=(8.5,4.7), layout="constrained")
        ax = fig.subplots()
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y", alpha=.19)
        return fig, ax

    all_capacities = set().union(*capacities_by_config.values())
    training_x = "Training episode"
    if plot_progress_points is not None:
        training_x = f"Training progress (1–{plot_progress_points:,})"
    elif plot_bin_size > 1:
        training_x += f" (averaged in {plot_bin_size}-episode blocks)"

    def average_blocks(data, keys, columns):
        if plot_progress_points is not None:
            totals = data.groupby(["experiment", "config", "seed"]).episode.transform("max")
            ends = ((data.episode * plot_progress_points - 1) // totals) + 1
        elif plot_bin_size > 1:
            ends = ((data.episode - 1) // plot_bin_size + 1) * plot_bin_size
            ends = ends.clip(upper=data.episode.max())
        else:
            return data
        return data.assign(episode=ends).groupby([*keys, "episode"], as_index=False)[columns].mean()

    training = average_blocks(c, ["experiment", "config", "seed", "agent"], [
        "rolling_mean", "rolling_sd", "cumulative_mean", "cumulative_sd",
        "revenue_auc", "action_mean", "action_sd",
    ])

    def save(fig, ax, name, title, x, y, legend=True, legend_title=None, capacities=None):
        capacities = all_capacities if capacities is None else capacities
        known = sorted(capacity for capacity in capacities if capacity is not None)
        if known:
            seats = ", ".join(str(capacity) for capacity in known)
            title += f"\nCapacity: {seats} seats per airline"
            if None in capacities:
                title += " (some runs missing capacity)"
        ax.set_title(title, loc="left", pad=12, weight="bold")
        ax.set_xlabel(x)
        ax.set_ylabel(y)
        if legend:
            ax.legend(frameon=False, fontsize=9, title=legend_title, title_fontsize=9)
        fig.savefig(dest / (name+".png"), dpi=150)
        fig.clear()

    def lines(ax, data, col, group_by="config", spread=None):
        stats = {"mean": (col, "mean")}
        if spread is not None:
            stats["std"] = spread
        for i, (group, d) in enumerate(data.groupby(group_by)):
            g = d.groupby("episode").agg(**stats).dropna(subset=["mean"])
            if len(g)==0:
                continue
            label = f"Agent {group}" if group_by == "agent" else group
            style = ("-", "--", "-.", ":")[i % 4] if group_by == "agent" else "-"
            line, = ax.plot(g.index, g["mean"], marker="o" if col=="score" or len(g)==1 else None,
                            markersize=4, label=label, linestyle=style, lw=1.9)
            if spread is not None and g["std"].notna().any():
                ax.fill_between(g.index.to_numpy(), (g["mean"]-g["std"]).to_numpy(),
                                (g["mean"]+g["std"]).to_numpy(), alpha=.13, color=line.get_color())

    def learning_curves(data, name, label, group_by, capacities=None):
        for col, title, spread in (
            ("rolling_mean", f"{window}-episode rolling mean revenue", None),
            ("rolling_sd", f"{window}-episode rolling revenue SD", ("rolling_sd", "std")),
            ("cumulative_mean", "Cumulative mean revenue", ("cumulative_sd", "mean")),
        ):
            if not data[col].notna().any():
                continue
            fig, ax = fig_ax()
            lines(ax, data, col, group_by, spread)
            legend_title = "Shading shows ±1 episode SD" if col == "cumulative_mean" and ax.collections else None
            save(fig, ax, name+"_"+col, label+"  •  "+title, training_x, "Revenue ($)",
                 legend_title=legend_title, capacities=capacities)

    if not joint.empty:
        fig, ax = fig_ax()
        defined = joint.collusion_index.notna().any()
        run_keys = ["config", "seed", "capacity"]
        joint_plot = average_blocks(joint, run_keys, ["collusion_index"])
        for (config, seed, capacity), data in joint_plot.groupby(run_keys):
            label = f"{config} (seed {seed}, {capacity} seats)"
            if data.collusion_index.notna().any():
                ax.plot(data.episode, data.collusion_index, lw=1.2, label=label,
                        marker="o" if len(data) == 1 else None)
            elif defined:
                ax.plot([], [], linestyle="none", label=f"{label} — coincident benchmarks")
        if defined:
            ax.axhline(0, color="0.35", linestyle=":", label="Competitive (0)")
            ax.axhline(1, color="0.35", linestyle="--", label="Joint-profit maximum (1)")
        else:
            ax.set_xlim(0.5, joint_plot.episode.max() + 0.5)
            ax.set_yticks([])
            ax.text(0.5, 0.5, "Index undefined because competitive and joint-profit benchmarks coincide",
                    transform=ax.transAxes, ha="center", va="center")
        save(fig, ax, "collusion_index", f"{joint.experiment.iat[0]}  /  Constant-fare collusion index",
             training_x, "Collusion index (episode totals)", legend=defined,
             capacities=set(joint.capacity))

    agents = training[training.agent != "mean"]
    for i, (config, data) in enumerate(agents.groupby("config"), start=1):
        name = f"agents_{i}_" + re.sub(r"[^a-zA-Z0-9_-]", "_", config)[:80]
        label = f"{data.experiment.iloc[0]}  /  {config}"
        capacities = capacities_by_config[config]
        if data.agent.nunique() > 1:
            learning_curves(data, name, label, "agent", capacities)
        fig, ax = fig_ax()
        lines(ax, data, "revenue_auc", "agent")
        save(fig, ax, name+"_revenue_auc", label+"  •  Cumulative revenue AUC",
             training_x, "Revenue AUC ($ × episodes)", capacities=capacities)
        if data["action_mean"].notna().any():
            fig, ax = fig_ax()
            lines(ax, data, "action_mean", "agent", spread=("action_sd", "mean"))
            save(fig, ax, name+"_action_mean", label+"  •  Mean pricing action per episode",
                 training_x, "Fare action index",
                 legend_title="Shading shows ±1 SD across active days" if ax.collections else None,
                 capacities=capacities)

    for i,(agent, data) in enumerate(c.groupby("agent")):
        name = f"{i+1}_" + re.sub(r"[^a-zA-Z0-9_-]","_",agent)
        label = f"{data.experiment.iloc[0]}  /  {agent}"
        learning_curves(training[training.agent == agent], name, label, "config")
        fig, ax = fig_ax()
        late = data.groupby(["config","seed"]).tail(tail)
        pairs = list(late.groupby("config"))
        ax.boxplot([part.revenue for _,part in pairs], showfliers=False)
        ax.set_xticks(range(1,len(pairs)+1), [k for k,_ in pairs], rotation=15)
        save(fig,ax,name+"_tail",label+f"  •  Last {tail} episodes per run",
             "Configuration (episodes pooled, outliers hidden)", "Revenue ($)",False)
        if v.empty:
            continue
        val = v[(v.agent==agent) & (v.split=="validation")]
        for j,(benchmark,d) in enumerate(val.groupby("benchmark")):
            fig, ax = fig_ax()
            lines(ax, d, "score", spread=("score", "std"))
            prefix = name + f"_val{j+1}"
            save(fig,ax,prefix,label+"  •  Validation against "+benchmark,
                 "Training episode at checkpoint","Mean evaluation revenue ($)")
            last = d.merge(s, left_on=["config","seed","agent","episode"],
                           right_on=["config","seed","agent","episodes"])
            last = last.dropna(subset=["trainable_params"])
            if last.empty:
                continue
            fig, ax = fig_ax()
            for cfg,g in last.groupby("config"):
                ax.scatter(g.trainable_params, g.score, label=cfg, s=48, alpha=.8)
            save(fig,ax,prefix+"_size",label+"  •  Final validation against "+benchmark,
                 "Trainable parameters per run","Mean evaluation revenue ($)")


def diagnostics(folder):
    """Return wide pandas table, one row per logged optimizer update."""
    import pandas as pd
    return pd.json_normalize(list(records(folder, "updates")), sep=".")
