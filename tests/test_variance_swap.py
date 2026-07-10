"""Unit tests for src/variance_swap.py."""

import numpy as np
import pandas as pd
import pytest

from variance_swap import compute_cvs_benchmarks, compute_variance_swap, compute_vsv


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _make_option_strips(
    F: float = 1000.0,
    D: float = 0.99,
    tau: float = 0.25,
    sigma: float = 0.20,
    n: int = 40,
) -> tuple:
    """Return (put_strikes, put_prices, call_strikes, call_prices) via Black-76."""
    from scipy.stats import norm

    put_strikes = np.linspace(0.70 * F, F, n + 1)
    call_strikes = np.linspace(F, 1.30 * F, n + 1)

    def black76(K: float, cp: str) -> float:
        d1 = (np.log(F / K) + 0.5 * sigma ** 2 * tau) / (sigma * np.sqrt(tau))
        d2 = d1 - sigma * np.sqrt(tau)
        if cp == 'C':
            return float(D * (F * norm.cdf(d1) - K * norm.cdf(d2)))
        else:
            return float(D * (K * norm.cdf(-d2) - F * norm.cdf(-d1)))

    put_prices = np.array([black76(K, 'P') for K in put_strikes])
    call_prices = np.array([black76(K, 'C') for K in call_strikes])
    return put_strikes, put_prices, call_strikes, call_prices


# ─────────────────────────────────────────────────────────────────────────────
# Tests
# ─────────────────────────────────────────────────────────────────────────────

def test_variance_swap_positive() -> None:
    """Model-free variance-swap rate V_{tT} must be non-negative."""
    put_strikes, put_prices, call_strikes, call_prices = _make_option_strips()
    V = compute_variance_swap(
        put_strikes, put_prices, call_strikes, call_prices,
        F=1000.0, D=0.99, tau=0.25,
    )
    assert np.isfinite(V), "V_{tT} is NaN/Inf"
    assert V >= 0.0, f"V_{{tT}} = {V:.6f} is negative"


def test_cvs_benchmark_no_lookahead() -> None:
    """CVS benchmarks must only use data up to the 2009-12-18 cutoff."""
    np.random.seed(0)
    # Build vsv_df spanning 2007–2011
    dates_pre = pd.date_range('2007-01-31', '2009-12-18', freq='ME')
    dates_post = pd.date_range('2010-01-31', '2011-12-31', freq='ME')
    all_dates = dates_pre.append(dates_post)

    # Pre-cutoff vsv ~ 0.20; post-cutoff vsv ~ 0.40
    n_pre = len(dates_pre)
    n_post = len(dates_post)
    vsv_pre = np.full(n_pre, 0.20) + np.random.normal(0, 0.005, n_pre)
    vsv_post = np.full(n_post, 0.40) + np.random.normal(0, 0.005, n_post)
    vsv_all = np.concatenate([vsv_pre, vsv_post])

    vsv_df = pd.DataFrame({
        'date': all_dates,
        'tau': 30 / 365.0,
        'vsv_tT': vsv_all,
    })

    benchmarks = compute_cvs_benchmarks(vsv_df, target_days=[30])
    benchmark_30 = benchmarks[30]

    # Benchmark should be near 0.20 (pre-cutoff mean), not near the post average
    post_mean = 0.40
    pre_mean = 0.20
    assert abs(benchmark_30 - pre_mean) < abs(benchmark_30 - post_mean), (
        f"CVS benchmark {benchmark_30:.4f} is closer to post-cutoff mean "
        f"{post_mean} than pre-cutoff mean {pre_mean}: look-ahead suspected"
    )


def test_vsv_equals_sqrt_variance() -> None:
    """compute_vsv(V) should equal sqrt(V) for positive V."""
    test_values = [0.01, 0.04, 0.09, 0.16, 0.25]
    for V in test_values:
        vsv = compute_vsv(V)
        expected = np.sqrt(V)
        assert abs(vsv - expected) < 1e-12, (
            f"compute_vsv({V}) = {vsv}, expected sqrt = {expected}"
        )

    # Edge case: V=0 should return 0
    assert compute_vsv(0.0) == 0.0

    # Edge case: V slightly negative (floating-point noise) should clamp to 0
    assert compute_vsv(-1e-15) == 0.0
