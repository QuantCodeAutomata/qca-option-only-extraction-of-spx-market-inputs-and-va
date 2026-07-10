"""Unit tests for src/iv_surface.py."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from iv_surface import interpolate_iv_surface, iv_to_price, price_to_iv


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _bs_call(S: float, K: float, r: float, q: float, tau: float, sigma: float) -> float:
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma ** 2) * tau) / (sigma * np.sqrt(tau))
    d2 = d1 - sigma * np.sqrt(tau)
    return float(S * np.exp(-q * tau) * norm.cdf(d1) - K * np.exp(-r * tau) * norm.cdf(d2))


def _bs_put(S: float, K: float, r: float, q: float, tau: float, sigma: float) -> float:
    F = S * np.exp((r - q) * tau)
    D = np.exp(-r * tau)
    return float(_bs_call(S, K, r, q, tau, sigma) - D * (F - K))


def _iv_surface_df(
    date: pd.Timestamp,
    exdate: pd.Timestamp,
    S: float = 1000.0,
    sigma: float = 0.20,
    n: int = 20,
) -> pd.DataFrame:
    """Build a flat-smile IV surface DataFrame."""
    r, q = 0.03, 0.01
    F = S * np.exp((r - q) * (exdate - date).days / 365.0)
    strikes = np.linspace(0.80 * F, 1.20 * F, n)
    # Slight smile: IV varies modestly around sigma
    ivs = sigma * (1 + 0.10 * ((strikes / F - 1.0) ** 2))
    return pd.DataFrame({
        'date': date,
        'exdate': exdate,
        'strike_price': strikes,
        'iv': ivs,
    })


# ─────────────────────────────────────────────────────────────────────────────
# Tests
# ─────────────────────────────────────────────────────────────────────────────

def test_price_to_iv_roundtrip() -> None:
    """BS price → IV → BS price should recover the original price."""
    S, K, r, q, tau, sigma = 1000.0, 980.0, 0.03, 0.01, 0.25, 0.20
    call_price = _bs_call(S, K, r, q, tau, sigma)
    iv_hat = price_to_iv(call_price, S, K, r, q, tau, 'C')
    # Back-compute price from recovered IV
    call_recovered = _bs_call(S, K, r, q, tau, iv_hat)
    assert abs(call_recovered - call_price) < 1e-6, (
        f"Roundtrip error: {abs(call_recovered - call_price):.2e}"
    )


def test_iv_to_price_put_call_parity() -> None:
    """Put-call parity C - P = D*(F - K) must hold for Black-76 prices."""
    F, K, D, tau = 1000.0, 1020.0, 0.99, 0.25
    iv = 0.20
    C = iv_to_price(iv, F, K, D, tau, 'C')
    P = iv_to_price(iv, F, K, D, tau, 'P')
    parity_lhs = C - P
    parity_rhs = D * (F - K)
    assert abs(parity_lhs - parity_rhs) < 1e-8, (
        f"Put-call parity violation: LHS={parity_lhs:.6f}, RHS={parity_rhs:.6f}"
    )


def test_extrapolation_constant() -> None:
    """IV at strikes beyond the observed range should equal the endpoint IV (flat)."""
    date = pd.Timestamp('2005-01-03')
    exdate = pd.Timestamp('2005-04-15')
    iv_df = _iv_surface_df(date, exdate)
    obs_min = iv_df['strike_price'].min()
    obs_max = iv_df['strike_price'].max()
    iv_at_min = iv_df.loc[iv_df['strike_price'].idxmin(), 'iv']
    iv_at_max = iv_df.loc[iv_df['strike_price'].idxmax(), 'iv']

    # Query far below and far above observed range
    low_grid = np.array([obs_min * 0.50, obs_min * 0.70])
    high_grid = np.array([obs_max * 1.30, obs_max * 1.50])

    ivs_low = interpolate_iv_surface(iv_df, low_grid, date, exdate)
    ivs_high = interpolate_iv_surface(iv_df, high_grid, date, exdate)

    np.testing.assert_allclose(ivs_low, iv_at_min, rtol=1e-10,
                               err_msg="Low-side extrapolation not flat")
    np.testing.assert_allclose(ivs_high, iv_at_max, rtol=1e-10,
                               err_msg="High-side extrapolation not flat")


def test_interpolation_monotone() -> None:
    """Interpolated IV should not exhibit wild spikes (max/min ratio < 3)."""
    date = pd.Timestamp('2005-01-03')
    exdate = pd.Timestamp('2005-04-15')
    iv_df = _iv_surface_df(date, exdate, sigma=0.20)
    obs_min = iv_df['strike_price'].min()
    obs_max = iv_df['strike_price'].max()
    fine_grid = np.linspace(obs_min, obs_max, 200)
    ivs = interpolate_iv_surface(iv_df, fine_grid, date, exdate)
    assert np.all(np.isfinite(ivs)), "Interpolated IVs contain NaN/Inf"
    assert ivs.max() / ivs.min() < 3.0, (
        f"IV ratio {ivs.max() / ivs.min():.2f} exceeds 3 — suspected spike"
    )
