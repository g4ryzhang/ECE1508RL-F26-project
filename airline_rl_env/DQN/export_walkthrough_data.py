"""Export E1-E3 DQN artifacts into the static walkthrough site's data file."""
import argparse
import json
from pathlib import Path

import numpy as np


MARKETS = {
    "E1": {
        "title": "Deterministic expected demand",
        "description": "Ten arrivals are allocated fractionally from a homogeneous logit model. There is no arrival or customer-choice noise, so policy interaction is the only source of non-stationarity.",
        "tags": ["constant arrivals", "homogeneous customers", "fluid sales"],
    },
    "E2": {
        "title": "Stochastic homogeneous demand",
        "description": "Daily arrivals are Poisson and each homogeneous traveller makes an individual random choice. Prices face both opponent learning and market noise.",
        "tags": ["Poisson arrivals", "homogeneous customers", "integer sales"],
    },
    "E3": {
        "title": "Stochastic segmented demand",
        "description": "Poisson arrivals mix leisure and business travellers, with the leisure share falling as departure approaches. The policy must learn both competition and a changing willingness to pay.",
        "tags": ["Poisson arrivals", "leisure + business", "time-varying mix"],
    },
}


def block_mean(array, width=500):
    array = np.asarray(array, dtype=float)
    usable = len(array) // width * width
    blocks = array[:usable].reshape(-1, width, *array.shape[1:])
    counts = np.sum(np.isfinite(blocks), axis=1)
    totals = np.nansum(blocks, axis=1)
    return np.divide(totals, counts, out=np.full_like(totals, np.nan), where=counts > 0)


def number_or_none(value):
    value = float(value)
    return value if np.isfinite(value) else None


def prices(run):
    return [[step["prices"][0], step["prices"][1]] for step in run["trajectory"]]


def export_experiment(directory, code):
    revenue = np.load(directory / "revenue_history.npy")
    actions = np.load(directory / "action_history.npy")
    greedy = np.load(directory / "greedy_action_history.npy")
    collusion = np.load(directory / "collusion_history.npy")
    evaluation_path = directory / "evaluation.json"
    if not evaluation_path.exists():  # Backward compatibility with earlier runs.
        evaluation_path = directory / "paper_evaluation.json"
    evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))

    revenue_blocks = block_mean(revenue)
    action_blocks = block_mean(actions)
    greedy_blocks = block_mean(greedy)
    collusion_blocks = block_mean(collusion[:, None])[:, 0]
    benchmark = evaluation["benchmarks"]
    baseline = evaluation["baseline"]
    start_total = revenue_blocks[0].mean()
    final_total = revenue_blocks[-1].mean()
    trend = 100 * (final_total / start_total - 1)
    final_actions = action_blocks[-1]
    final_greedy = greedy_blocks[-1]
    baseline_prices = np.asarray(prices(baseline), dtype=float)
    mean_fares = np.nanmean(baseline_prices, axis=0)

    if np.isfinite(collusion_blocks).any():
        collusion_insight = (f"The final 10% mean collusion index is "
                             f"{evaluation['last_10_percent_mean_collusion_index']:.3f}. "
                             "Values outside [0, 1] mean realized profit fell below the Nash reference "
                             "or exceeded the estimated monopoly reference.")
    else:
        collusion_insight = ("The index is unavailable because the estimated Nash and monopoly profits "
                             "coincide; dividing by their profit gap would be undefined.")

    return {
        **MARKETS[code],
        "training": {
            "episodes": list(range(500, len(revenue_blocks) * 500 + 1, 500)),
            "revenue": revenue_blocks.round(3).tolist(),
            "actions": np.column_stack((action_blocks, greedy_blocks)).round(4).tolist(),
            "collusion": [number_or_none(v) for v in collusion_blocks],
            "finalRevenue": revenue_blocks[-1].round(2).tolist(),
        },
        "benchmarks": {
            "nashFare": benchmark["nash_fare"],
            "monopolyFare": benchmark["monopoly_fare"],
            "nashRevenue": round(float(benchmark["nash_revenue"][0]), 4),
            "monopolyRevenue": round(float(benchmark["monopoly_revenue"][0]), 4),
            "nashRegret": round(float(benchmark["nash_regret"]), 4),
        },
        "evaluation": {
            "seed": evaluation["protocol"]["evaluation_seed"],
            "baseline": {
                "revenue": baseline["revenue"],
                "collusionIndex": baseline["collusion_index"],
                "prices": prices(baseline),
            },
            "deviation1": {
                "revenue": evaluation["forced_deviations"]["1"]["revenue"],
                "collusionIndex": evaluation["forced_deviations"]["1"]["collusion_index"],
                "prices": prices(evaluation["forced_deviations"]["1"]),
            },
            "deviation9": {
                "revenue": evaluation["forced_deviations"]["9"]["revenue"],
                "collusionIndex": evaluation["forced_deviations"]["9"]["collusion_index"],
                "prices": prices(evaluation["forced_deviations"]["9"]),
            },
        },
        "insights": {
            "revenue": (f"Average per-agent revenue changed {trend:+.1f}% from the first to the final "
                        f"500-episode window. The final window ended at ${revenue_blocks[-1,0]:,.0f} "
                        f"for A and ${revenue_blocks[-1,1]:,.0f} for B."),
            "actions": (f"In the final window, behavior actions averaged {final_actions[0]:.2f} / "
                        f"{final_actions[1]:.2f}; counterfactual greedy actions averaged "
                        f"{final_greedy[0]:.2f} / {final_greedy[1]:.2f} for A / B."),
            "collusion": collusion_insight,
            "evaluation": (f"The frozen agents posted mean fares of ${mean_fares[0]:.0f} and "
                           f"${mean_fares[1]:.0f}, earning ${baseline['revenue'][0]:,.0f} and "
                           f"${baseline['revenue'][1]:,.0f} in the held-out episode."),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=Path("output/dqn-comparison"))
    parser.add_argument("--output", type=Path,
                        default=Path("sites/airline-dqn-walkthrough/dist/results.js"))
    args = parser.parse_args()
    result = {code: export_experiment(args.results_root / code, code) for code in MARKETS}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("window.EXPERIMENT_RESULTS = " + json.dumps(result, separators=(",", ":")) + ";\n",
                           encoding="utf-8")
    print(f"Wrote {args.output} with {len(result)} experiments")


if __name__ == "__main__":
    main()
