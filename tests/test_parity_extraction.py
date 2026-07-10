"""Unit tests for src/parity_extraction.py scalar wrapper functions."""

import numpy as np
import pytest
from scipy.stats import norm

from parity_extraction import (
    extract_discount_factor,
    extract_dividend_yield,
    extract_forward,
    extract_spot,
)


# ─────────────────────────────────────────────────────────────────────────────
# Synthetic option data generator
# ─────────────────────────────────────────────────────────────────────────────

def _bs_call(S: float, K: float, r: float, q: float, tau: float, sigma: float) -> float:
    """Black-Scholes call price."""
    if tau <= 0:
        return max(S * np.exp(-q * tau) - K, 0.0)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma ** 2) * tau) / (sigma * np.sqrt(tau))
    d2 = d1 - sigma * np.sqrt(tau)
    return float(S * np.exp(-q * tau) * norm.cdf(d1) - K * np.exp(-r * tau) * norm.cdf(d2))


def _bs_put(S: float, K: float, r: float, q: float, tau: float, sigma: float) -> float:
    """Black-Scholes put price."""
    call = _bs_call(S, K, r, q, tau, sigma)
    F = S * np.exp((r - q) * tau)
    D = np.exp(-r * tau)
    return float(call - D * (F - K))


def _make_parity_data(
    S: float = 1000.0,
    r: float = 0.03,
    q: float = 0.015,
    tau: float = 0.25,
    sigma: float = 0.20,
    n_strikes: int = 15,
) -> tuple:
    """Return (strikes, put_prices, call_prices) obeying exact put-call parity."""
    F = S * np.exp((r - q) * tau)
    strikes = np.linspace(0.85 * F, 1.15 * F, n_strikes)
    put_prices = np.array([_bs_put(S, K, r, q, tau, sigma) for K in strikes])
    call_prices = np.array([_bs_call(S, K, r, q, tau, sigma) for K in strikes])
    return strikes, put_prices, call_prices


# ─────────────────────────────────────────────────────────────────────────────
# Tests
# ─────────────────────────────────────────────────────────────────────────────

def test_discount_factor_positive() -> None:
    """Estimated discount factor D must lie in (0, 1]."""
    S, r, q, tau = 1000.0, 0.04, 0.01, 0.5
    strikes, puts, calls = _make_parity_data(S=S, r=r, q=q, tau=tau)
    D = extract_discount_factor(puts, calls, strikes, tau)
    assert 0 < D <= 1.0, f"D={D} outside (0,1]"


def test_rate_positive() -> None:
    """Implied rate r = -log(D)/tau should be positive when D < 1."""
    S, r_true, q, tau = 1000.0, 0.03, 0.01, 0.25
    strikes, puts, calls = _make_parity_data(S=S, r=r_true, q=q, tau=tau)
    D = extract_discount_factor(puts, calls, strikes, tau)
    assert D < 1.0
    r_hat = -np.log(D) / tau
    assert r_hat > 0, f"Implied rate r_hat={r_hat} not positive"


def test_forward_consistency() -> None:
    """F = S * exp((r-q)*tau) should hold exactly."""
    S, r, q, tau = 1200.0, 0.05, 0.02, 0.25
    F = extract_forward(S, r, q, tau)
    F_expected = S * np.exp((r - q) * tau)
    assert abs(F - F_expected) < 1e-10, f"F={F}, expected {F_expected}"


def test_spot_plausible() -> None:
    """Implied spot S̃ from regression should be within 20% of true S."""
    S_true = 1000.0
    r, q, tau = 0.03, 0.015, 0.5
    sigma = 0.20
    strikes, puts, calls = _make_parity_data(S=S_true, r=r, q=q, tau=tau, sigma=sigma)
    D = np.exp(-r * tau)
    S_hat = extract_spot(puts, calls, strikes, D, tau, r=r)
    assert np.isfinite(S_hat), "S_hat is NaN/inf"
    assert abs(S_hat - S_true) / S_true < 0.20, (
        f"S_hat={S_hat:.2f} deviates >20% from true S={S_true}"
    )


def test_dividend_yield_range() -> None:
    """Implied dividend yield should lie in [-0.05, 0.15] for reasonable data."""
    S, r, q_true, tau = 1000.0, 0.03, 0.015, 0.25
    F = extract_forward(S, r, q_true, tau)
    q_hat = extract_dividend_yield(S, F, r, tau)
    assert -0.05 <= q_hat <= 0.15, f"q_hat={q_hat} outside [-0.05, 0.15]"
