"""Unit tests for src/regression_eval.py."""

import numpy as np
import pandas as pd
import pytest

from regression_eval import (
    clark_west_test,
    compute_r2os,
    regression_test,
)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _make_series(n: int = 60, seed: int = 0) -> tuple:
    """Return (realized, forecast, benchmark) with realistic noise."""
    rng = np.random.default_rng(seed)
    realized = rng.standard_normal(n) * 0.05
    forecast = realized + rng.standard_normal(n) * 0.01   # near-perfect forecast
    benchmark = rng.standard_normal(n) * 0.05              # random noise benchmark
    return realized, forecast, benchmark


# ─────────────────────────────────────────────────────────────────────────────
# Tests
# ─────────────────────────────────────────────────────────────────────────────

def test_r2os_perfect_forecast() -> None:
    """R²_OS must equal 1 when forecast == realized."""
    rng = np.random.default_rng(42)
    realized = rng.standard_normal(50) * 0.05
    forecast = realized.copy()
    benchmark = rng.standard_normal(50) * 0.05
    r2 = compute_r2os(forecast, realized, benchmark)
    assert abs(r2 - 1.0) < 1e-10, f"R²_OS={r2}, expected 1.0 for perfect forecast"


def test_r2os_ha_benchmark() -> None:
    """R²_OS must equal 0 when the model forecast equals the benchmark."""
    rng = np.random.default_rng(7)
    realized = rng.standard_normal(80) * 0.05
    benchmark = rng.standard_normal(80) * 0.03
    # forecast == benchmark → MSFE_model == MSFE_bench → R²=0
    r2 = compute_r2os(benchmark, realized, benchmark)
    assert abs(r2 - 0.0) < 1e-10, f"R²_OS={r2}, expected 0.0 when forecast=benchmark"


def test_regression_intercept_beta() -> None:
    """regression_test must return a dict containing 'alpha' and 'beta' keys."""
    rng = np.random.default_rng(1)
    realized = rng.standard_normal(60) * 0.05
    forecast = realized * 0.8 + rng.standard_normal(60) * 0.01
    result = regression_test(forecast, realized, use_hac=False)
    assert isinstance(result, dict), "regression_test must return a dict"
    for key in ('alpha', 'beta'):
        assert key in result, f"Key '{key}' missing from regression result"
    assert np.isfinite(result['alpha']), "alpha is NaN/Inf"
    assert np.isfinite(result['beta']), "beta is NaN/Inf"


def test_clark_west_structure() -> None:
    """clark_west_test must return a dict with keys 'cw_stat' and 'p_value'."""
    rng = np.random.default_rng(2)
    n = 60
    realized = rng.standard_normal(n) * 0.05
    forecast1 = realized * 0.9 + rng.standard_normal(n) * 0.01
    forecast2 = rng.standard_normal(n) * 0.05
    result = clark_west_test(realized, forecast1, forecast2, maturity_days=30)
    assert isinstance(result, dict), "clark_west_test must return a dict"
    for key in ('cw_stat', 'p_value'):
        assert key in result, f"Key '{key}' missing from CW test result"
    assert np.isfinite(result['cw_stat']), "cw_stat is NaN/Inf"
    assert 0.0 <= result['p_value'] <= 1.0, f"p_value={result['p_value']} outside [0,1]"


def test_regression_hac_applied() -> None:
    """HAC standard errors should differ from OLS SE on autocorrelated residuals."""
    rng = np.random.default_rng(3)
    n = 80
    # AR(1) residuals with strong autocorrelation (rho=0.7)
    eps = np.zeros(n)
    eps[0] = rng.standard_normal()
    for t in range(1, n):
        eps[t] = 0.7 * eps[t - 1] + rng.standard_normal() * 0.3
    forecast = rng.standard_normal(n) * 0.03
    realized = 0.5 * forecast + eps * 0.02

    result_hac = regression_test(forecast, realized, use_hac=True, n_lags=4)
    result_ols = regression_test(forecast, realized, use_hac=False)

    se_hac = result_hac['beta_se']
    se_ols = result_ols['beta_se']
    # With strong autocorrelation, HAC SE should differ from OLS SE
    assert abs(se_hac - se_ols) > 1e-6, (
        f"HAC SE ({se_hac:.6f}) too similar to OLS SE ({se_ols:.6f}); "
        "HAC correction may not be applied"
    )
