"""Environment facts + sanity checks, run once before trusting anything
downstream. Run from the project root:

    python -m airline_rl_env.collusion_analysis.preflight

Writes results/env_facts.json and results/sanity_checks.json, and appends to
results/run_log.md. Does not touch airline_env.py.
"""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "airline_rl_env"))
RESULTS = ROOT / "output" / "collusion_analysis" / "results_cap200"

from airline_env import AirlineEnv, Market  # noqa: E402


def env_facts():
    m = Market(capacity=200)
    facts = {
        "horizon_days": AirlineEnv.horizon,
        "fares": list(AirlineEnv.fares),
        "n_fares": len(AirlineEnv.fares),
        "capacity_per_airline_default_in_code": 200,
        "capacity_per_airline_market_dataclass_default": Market().capacity,
        "capacity_note": "docx project resources: '200 seats per airline, (140)' -- "
                         "200 is the main setting (matches the training scripts' --capacity "
                         "default), 140 is the secondary value for the capacity-sweep extension.",
        "observation_fields_per_agent": [
            "day / horizon", "own_remaining_seats / capacity", "rival_remaining_seats / capacity",
            "own_last_posted_fare / max_fare", "rival_last_posted_fare / max_fare",
        ],
        "observation_shape_per_agent": [5],
        "action_space_per_agent": "Discrete(15) -- index into the fare grid",
        "reward_definition": "prices[i] * sales[i] for agent i that day -- each agent's own "
                              "revenue only, no cost term (unlike the paper's profit = (p-c)*q)",
        "variants": {
            "E1": {
                "demand": "deterministic fluid demand (_expected_sales): closed-form expected "
                          "share of arrivals via a logit-weighted water-filling loop, recomputing "
                          "shares whenever a carrier hits capacity. No RNG calls at all.",
                "customer_types": 1,
                "arrivals": f"constant {m.arrivals} per day (the mean, used directly -- no sampling)",
            },
            "E2": {
                "demand": "stochastic (_sample_sales): Poisson(arrivals) draws the day's customer "
                          "count, then one Gumbel-shock MNL draw per customer over {A, B, no-purchase}.",
                "customer_types": 1,
                "arrivals": f"Poisson(mean={m.arrivals}) per day",
                "valuation_scale_used": "homogeneous = (v=%.0f, scale=%.0f)" % m.homogeneous,
            },
            "E3": {
                "demand": "stochastic (_sample_sales), same Poisson/Gumbel mechanism as E2, plus a "
                          "per-customer leisure/business type draw before the MNL choice.",
                "customer_types": 2,
                "arrivals": f"Poisson(mean={m.arrivals}) per day",
                "leisure_share_by_phase": {
                    "days_0_9": m.leisure_shares[0], "days_10_19": m.leisure_shares[1],
                    "days_20_29": m.leisure_shares[2],
                },
                "leisure_valuation_scale": "v=%.0f, scale=%.0f" % m.leisure,
                "business_valuation_scale": "v=%.0f, scale=%.0f" % m.business,
            },
        },
    }
    return facts


def _play(experiment, actions_a, actions_b, capacity=200, seed=0):
    """Play one full episode with a fixed per-day action SEQUENCE (not a policy),
    returning the day-by-day info dicts. Pads/truncates to the episode's actual length."""
    env = AirlineEnv(experiment, Market(capacity=capacity))
    obs, info = env.reset(seed=seed)
    trace = []
    day = 0
    while True:
        a, b = actions_a[day % len(actions_a)], actions_b[day % len(actions_b)]
        obs, rewards, terminated, truncated, info = env.step(a, b)
        trace.append(dict(day=info["day"], remaining=info["remaining"], revenue=info["revenue"],
                           rewards=rewards, sales=info["sales"], prices=info["prices"]))
        day += 1
        if terminated or truncated:
            break
    env.close()
    return trace


def sanity_checks():
    out = {}

    # 1. E1 is deterministic: two episodes, same actions, different "seeds" -> identical revenue.
    t1 = _play("E1", [5], [9], seed=0)
    t2 = _play("E1", [5], [9], seed=12345)
    same = t1[-1]["revenue"] == t2[-1]["revenue"]
    out["E1_deterministic"] = {
        "pass": bool(same),
        "revenue_seed0": t1[-1]["revenue"], "revenue_seed12345": t2[-1]["revenue"],
    }

    # 2. Each agent receives its own revenue, not the rival's or the sum.
    # Asymmetric fares (A cheap, B expensive) on E1 must give A more sales *and*
    # a reward stream that is clearly A's own price x A's own sales, not shared.
    trace = _play("E1", [2], [12], seed=0)  # A=$150, B=$400
    day1 = trace[0]
    expected_a = day1["prices"][0] * day1["sales"][0]
    expected_b = day1["prices"][1] * day1["sales"][1]
    out["per_agent_reward"] = {
        "pass": bool(np.isclose(day1["rewards"][0], expected_a) and
                     np.isclose(day1["rewards"][1], expected_b) and
                     day1["rewards"][0] != day1["rewards"][1]),
        "day1_prices": day1["prices"], "day1_sales": day1["sales"], "day1_rewards": day1["rewards"],
    }

    # 3. Inventory never negative; a sold-out airline sells nothing afterward.
    # Force a sellout with the two cheapest fares and a tiny capacity.
    env = AirlineEnv("E1", Market(capacity=5))
    env.reset(seed=0)
    remaining_trace, sales_trace = [], []
    sold_out_day = {0: None, 1: None}
    for day in range(AirlineEnv.horizon):
        obs, rewards, terminated, truncated, info = env.step(0, 0)
        remaining_trace.append(info["remaining"])
        sales_trace.append(info["sales"])
        for i in (0, 1):
            if sold_out_day[i] is None and info["remaining"][i] <= 0:
                sold_out_day[i] = info["day"]
        if terminated or truncated:
            break
    env.close()
    never_negative = all(r[0] >= -1e-9 and r[1] >= -1e-9 for r in remaining_trace)
    # A day's sale for agent i is "post-sellout" if agent i was already at 0 remaining
    # at the END of the PREVIOUS day (remaining_trace[d-1]); day 0 can never be post-sellout.
    no_sales_after_sellout = all(
        sales_trace[d][i] == 0
        for i in (0, 1) for d in range(1, len(sales_trace))
        if remaining_trace[d - 1][i] <= 1e-9
    )
    out["inventory_floor_and_post_sellout"] = {
        "pass": bool(never_negative and no_sales_after_sellout),
        "capacity": 5, "sold_out_day": sold_out_day, "final_remaining": remaining_trace[-1],
    }

    # 4. Does demand shift to the rival when one airline sells out? (E1, water-filling demand.)
    # Give A a tiny capacity and a cheap fare so it sells out fast; B expensive but should
    # still pick up *more* than it would if A never sold out, once A is gone.
    env_a = AirlineEnv("E1", Market(capacity=20))
    env_a.reset(seed=0)
    b_sales_while_a_active, b_sales_after_a_out = [], []
    a_out_day = None
    for day in range(AirlineEnv.horizon):
        obs, rewards, terminated, truncated, info = env_a.step(0, 7)  # A=$100, B=$275
        if a_out_day is None and info["remaining"][0] <= 0:
            a_out_day = info["day"]
        (b_sales_after_a_out if a_out_day is not None else b_sales_while_a_active).append(info["sales"][1])
        if terminated or truncated:
            break
    env_a.close()
    mean_b_before = float(np.mean(b_sales_while_a_active)) if b_sales_while_a_active else float("nan")
    mean_b_after = float(np.mean(b_sales_after_a_out)) if b_sales_after_a_out else float("nan")
    out["demand_shifts_to_rival_on_sellout"] = {
        "pass": bool(a_out_day is not None and mean_b_before > 0 and mean_b_after > mean_b_before),
        "capacity": 20,
        "a_sold_out_on_day": a_out_day,
        "mean_B_sales_per_day_while_A_active": mean_b_before,
        "mean_B_sales_per_day_after_A_sold_out": mean_b_after,
        "note": "E1 only (deterministic fluid demand, exact water-filling). E2/E3 use a "
                "per-customer Gumbel/MNL draw with a 'no purchase' outside option, so a sold-out "
                "rival's demand only shifts probabilistically, not entirely -- checked separately below.",
    }

    # 4b. Same question for E2 (stochastic): does the *rate* of B's sales increase once A is out?
    # Average over many seeds since E2 is noisy.
    before, after = [], []
    for seed in range(200):
        env_b = AirlineEnv("E2", Market(capacity=20))
        env_b.reset(seed=seed)
        a_out = None
        for day in range(AirlineEnv.horizon):
            obs, rewards, terminated, truncated, info = env_b.step(0, 7)
            if a_out is None and info["remaining"][0] <= 0:
                a_out = info["day"]
            (after if a_out is not None else before).append(info["sales"][1])
            if terminated or truncated:
                break
        env_b.close()
    out["demand_shifts_to_rival_on_sellout_E2_stochastic"] = {
        "mean_B_sales_per_day_while_A_active": float(np.mean(before)) if before else float("nan"),
        "mean_B_sales_per_day_after_A_sold_out": float(np.mean(after)) if after else float("nan"),
        "n_seeds": 200,
        "note": "Expect an increase, but not to 100% capture, since each customer independently "
                "may still choose 'no purchase' over B even with A unavailable.",
    }

    return out


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    facts = env_facts()
    (RESULTS / "env_facts.json").write_text(json.dumps(facts, indent=2))
    checks = sanity_checks()
    (RESULTS / "sanity_checks.json").write_text(json.dumps(checks, indent=2, default=float))

    all_pass = all(v.get("pass", True) for v in checks.values() if isinstance(v, dict))
    with open(RESULTS / "run_log.md", "a") as f:
        f.write(f"\n## Preflight -- {datetime.now(timezone.utc).isoformat()}\n")
        f.write(f"- env_facts.json and sanity_checks.json written.\n")
        f.write(f"- All sanity checks with a pass/fail flag: {'PASS' if all_pass else 'SOME FAILED -- see sanity_checks.json'}\n")
        for name, v in checks.items():
            if isinstance(v, dict) and "pass" in v:
                f.write(f"  - {name}: {'PASS' if v['pass'] else 'FAIL'}\n")

    print(json.dumps(checks, indent=2, default=float))
    print("\nAll checks passed." if all_pass else "\nSOME CHECKS FAILED -- see output above.")


if __name__ == "__main__":
    main()
