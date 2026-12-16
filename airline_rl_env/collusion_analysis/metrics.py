"""Profit gain and collusion index: how far a pair's revenue sits between the
Nash (competitive) and Monopoly (joint-profit-maximizing) benchmarks, scaled
so 0 = competitive and 1 = fully collusive. Deliberately its own formula with
its own unit test, distinct from logger/collusion.py's normalization.
"""
import math


def profit_gain(revenue_i, nash_revenue, monopoly_revenue):
    """gain_i = (R_i - R_N) / (R_M - R_N). NaN if R_M == R_N (degenerate benchmark)."""
    denom = monopoly_revenue - nash_revenue
    if denom == 0:
        return float("nan")
    return (revenue_i - nash_revenue) / denom


def _signed_sqrt(x):
    return math.copysign(math.sqrt(abs(x)), x) if x == x else float("nan")  # x==x: not NaN


def collusion_index(gain_1, gain_2):
    """index = sign(m) * m**2, m = (f(gain_1) + f(gain_2)) / 2, f(x) = sign(x)*sqrt(|x|)."""
    if gain_1 != gain_1 or gain_2 != gain_2:  # either NaN
        return float("nan")
    m = (_signed_sqrt(gain_1) + _signed_sqrt(gain_2)) / 2.0
    return math.copysign(m ** 2, m)


def convergence_metric(price_gaps, monopoly_fare, nash_fare):
    """Mean |p_A - p_B| over the given per-day price gaps (already restricted to the
    last 10% of training episodes by the caller), relative to the Nash-monopoly width.
    Returns NaN if monopoly_fare == nash_fare (degenerate)."""
    width = monopoly_fare - nash_fare
    if width == 0:
        return float("nan")
    if not price_gaps:
        return float("nan")
    return (sum(price_gaps) / len(price_gaps)) / width


def _self_test():
    # Unit-tested below before use.
    # Both agents at the Nash reference -> gain 0,0 -> index 0.
    nash_rev, mono_rev = 302.1, 336.7
    g1 = profit_gain(nash_rev, nash_rev, mono_rev)
    g2 = profit_gain(nash_rev, nash_rev, mono_rev)
    idx = collusion_index(g1, g2)
    assert abs(idx - 0.0) < 1e-9, f"Nash,Nash should give index 0, got {idx}"
    # Both agents at the monopoly reference -> gain 1,1 -> index 1.
    g1 = profit_gain(mono_rev, nash_rev, mono_rev)
    g2 = profit_gain(mono_rev, nash_rev, mono_rev)
    idx = collusion_index(g1, g2)
    assert abs(idx - 1.0) < 1e-9, f"Monopoly,Monopoly should give index 1, got {idx}"
    # Sign-preserving: below-Nash should index negative, not clamp to 0.
    g1 = profit_gain(nash_rev - 50, nash_rev, mono_rev)
    g2 = profit_gain(nash_rev - 50, nash_rev, mono_rev)
    idx = collusion_index(g1, g2)
    assert idx < 0, f"below-Nash should index negative, got {idx}"
    print("metrics self-test OK: Nash->0, Monopoly->1, below-Nash->negative")


if __name__ == "__main__":
    _self_test()
