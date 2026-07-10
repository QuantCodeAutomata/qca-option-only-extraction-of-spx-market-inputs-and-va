"""
Implied volatility surface construction.

Provides utilities to invert Black-Scholes prices to implied volatilities,
build a full IV surface across strikes and maturities, and convert IVs back
to prices using the Black-76 formula.
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd
from scipy.stats import norm

logger = logging.getLogger(__name__)

_IV_LB = 1e-6       # lower bound for IV search
_IV_UB = 10.0       # upper bound for IV search (1 000%)
_NR_ITERS = 25      # Newton-Raphson iterations for vectorized inversion


def _vectorized_iv(
    target: np.ndarray,
    F: np.ndarray,
    K: np.ndarray,
    tau: np.ndarray,
    is_put: np.ndarray,
    n_iter: int = _NR_ITERS,
) -> np.ndarray:
    """Vectorized Newton-Raphson Black-76 implied-volatility inversion.

    Converts put targets to equivalent call targets via put-call parity
    (undiscounted: C - P = F - K), then iterates Newton-Raphson on the call
    price equation.

    Parameters
    ----------
    target : np.ndarray  Shape (N,)
        Undiscounted option prices (already divided by D_hat).
    F : np.ndarray  Shape (N,)
        Forward prices.
    K : np.ndarray  Shape (N,)
        Strike prices.
    tau : np.ndarray  Shape (N,)
        Times to maturity in years.
    is_put : np.ndarray  Shape (N,), bool
        True for put options.
    n_iter : int
        Number of Newton-Raphson iterations.

    Returns
    -------
    np.ndarray  Shape (N,)
        Implied volatilities; NaN where inversion failed or input is invalid.
    """
    # ── validity mask ────────────────────────────────────────────────────────
    valid = (target > 0) & (F > 0) & (K > 0) & (tau > 0)

    # Convert puts → calls via undiscounted put-call parity: C = P + F - K
    call_target = np.where(is_put, target + F - K, target)

    # Clip call target to at least intrinsic (F - K)+ to avoid NaN-inversion
    intrinsic = np.maximum(F - K, 0.0)
    call_target = np.maximum(call_target, intrinsic + 1e-10)

    # Initial guess: Brenner-Subrahmanyam approximation
    # σ ≈ sqrt(2π / τ) * (C / F)
    sqrt_tau = np.sqrt(np.where(tau > 0, tau, 1.0))
    sigma = np.where(
        valid,
        np.clip(np.sqrt(2.0 * np.pi / np.where(tau > 0, tau, 1.0)) * call_target / F, 0.05, 2.0),
        0.2,
    )

    for _ in range(n_iter):
        sig_safe = np.maximum(sigma, 1e-8)
        log_fk = np.log(np.where(F / K > 0, F / K, 1.0))
        d1 = (log_fk + 0.5 * sig_safe ** 2 * tau) / (sig_safe * sqrt_tau)
        d2 = d1 - sig_safe * sqrt_tau
        price = F * norm.cdf(d1) - K * norm.cdf(d2)
        vega = F * norm.pdf(d1) * sqrt_tau

        step = np.where(vega > 1e-12, (price - call_target) / vega, 0.0)
        sigma = np.clip(sigma - step, _IV_LB, _IV_UB)

    # Final residual check — mark failed convergence as NaN
    sig_safe = np.maximum(sigma, 1e-8)
    log_fk = np.log(np.where(F / K > 0, F / K, 1.0))
    d1 = (log_fk + 0.5 * sig_safe ** 2 * tau) / (sig_safe * sqrt_tau)
    d2 = d1 - sig_safe * sqrt_tau
    final_price = F * norm.cdf(d1) - K * norm.cdf(d2)
    bad = (~valid) | (np.abs(final_price - call_target) > 1e-3 * np.maximum(call_target, 1.0))
    sigma = np.where(bad, np.nan, sigma)
    return sigma


# ─────────────────────────────────────────────────────────────────────────────
# Black-Scholes and Black-76 primitives
# ─────────────────────────────────────────────────────────────────────────────

def _bs_price_std(
    S: float, K: float, r: float, q: float, tau: float,
    sigma: float, cp_flag: str,
) -> float:
    """Standard Black-Scholes price with continuous dividends."""
    sqrt_tau = np.sqrt(tau)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma ** 2) * tau) / (sigma * sqrt_tau)
    d2 = d1 - sigma * sqrt_tau
    if cp_flag == "C":
        return S * np.exp(-q * tau) * norm.cdf(d1) - K * np.exp(-r * tau) * norm.cdf(d2)
    else:
        return K * np.exp(-r * tau) * norm.cdf(-d2) - S * np.exp(-q * tau) * norm.cdf(-d1)


def _intrinsic(S: float, K: float, q: float, tau: float, cp_flag: str) -> float:
    """Intrinsic (lower bound) price."""
    fwd = S * np.exp(-q * tau)
    if cp_flag == "C":
        return max(fwd - K * np.exp(0.0), 0.0)
    else:
        return max(K - fwd, 0.0)


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def price_to_iv(
    price: float,
    S: float,
    K: float,
    r: float,
    q: float,
    tau: float,
    cp_flag: str,
) -> float:
    """Invert a Black-Scholes option price to its implied volatility.

    Uses Newton-Raphson iteration on the Black-Scholes vega to find σ such
    that BS(σ) = *price*.  Consistent with Black-76 when r=q=0 and S=F.

    Parameters
    ----------
    price : float
        Observed option mid-price.
    S : float
        Current underlying spot price (or forward F when r=q=0).
    K : float
        Strike price.
    r : float
        Continuously-compounded risk-free rate.
    q : float
        Continuously-compounded dividend yield.
    tau : float
        Time to expiry in years.
    cp_flag : str
        ``'C'`` for call, ``'P'`` for put.

    Returns
    -------
    float
        Implied volatility, or ``np.nan`` if inversion fails.
    """
    if tau <= 0 or price <= 0:
        return np.nan

    intr = _intrinsic(S, K, q, tau, cp_flag)
    if price <= intr * (1 - 1e-6):
        return np.nan

    # Forward-based: Black-76 with F = S*exp((r-q)*tau)
    F = S * np.exp((r - q) * tau)
    D = np.exp(-r * tau)
    undiscounted_target = price / D
    if undiscounted_target <= 0:
        return np.nan

    is_put = cp_flag == "P"
    result = _vectorized_iv(
        np.array([undiscounted_target]),
        np.array([F]),
        np.array([K]),
        np.array([tau]),
        np.array([is_put]),
    )
    return float(result[0])


def build_iv_surface(
    df: pd.DataFrame,
    forward_df: pd.DataFrame,
    discount_df: pd.DataFrame,
) -> pd.DataFrame:
    """Build the implied volatility surface from market option prices.

    For each (date, exdate, strike, cp_flag) row the option mid-price is
    inverted to an implied volatility using the Black-76 equivalence:

        price / D = Black-76 undiscounted price(F, K, σ, τ)

    which is equivalent to calling :func:`price_to_iv` with S=F, r=0, q=0
    and price/D as the target price.

    Log-moneyness is defined as m = log(K / F).

    Parameters
    ----------
    df : pd.DataFrame
        Filtered options DataFrame.
    forward_df : pd.DataFrame
        Output of :func:`~parity_extraction.estimate_forward_prices`.
    discount_df : pd.DataFrame
        Output of :func:`~parity_extraction.estimate_discount_factors`.

    Returns
    -------
    pd.DataFrame
        Columns: ``date``, ``exdate``, ``strike_price``, ``cp_flag``,
        ``iv``, ``moneyness_log``.  Rows with NaN IV are dropped.
    """
    aux = forward_df[["date", "exdate", "F_tT"]].merge(
        discount_df[["date", "exdate", "D_hat"]],
        on=["date", "exdate"],
        how="inner",
    )
    df_m = df.merge(aux, on=["date", "exdate"], how="inner")

    # Filter out degenerate rows before the loop
    valid = (df_m["D_hat"] > 0) & (df_m["F_tT"] > 0) & (df_m["tau"] > 0)
    df_m = df_m[valid].copy()

    F_arr = df_m["F_tT"].values
    D_arr = df_m["D_hat"].values
    tau_arr = df_m["tau"].values
    K_arr = df_m["strike_price"].values
    price_arr = df_m["mid"].values
    cp_arr = df_m["cp_flag"].values

    # Vectorized Newton-Raphson — replaces the per-row brentq loop
    undiscounted = price_arr / D_arr
    is_put = cp_arr == "P"
    iv_arr = _vectorized_iv(undiscounted, F_arr, K_arr, tau_arr, is_put)

    valid_iv = ~np.isnan(iv_arr)
    result = pd.DataFrame({
        "date": df_m["date"].values[valid_iv],
        "exdate": df_m["exdate"].values[valid_iv],
        "strike_price": K_arr[valid_iv],
        "cp_flag": cp_arr[valid_iv],
        "iv": iv_arr[valid_iv],
        "moneyness_log": np.log(K_arr[valid_iv] / F_arr[valid_iv]),
    })
    logger.info("build_iv_surface: computed %d IVs.", len(result))
    return result


def interpolate_iv_surface(
    iv_df: pd.DataFrame,
    strike_grid: np.ndarray,
    date: pd.Timestamp,
    exdate: pd.Timestamp,
) -> np.ndarray:
    """Interpolate the IV surface onto a regular strike grid.

    Linear interpolation in strike space; IVs are held constant (flat
    extrapolation) beyond the observed range.

    Parameters
    ----------
    iv_df : pd.DataFrame
        IV surface DataFrame (output of :func:`build_iv_surface`).
    strike_grid : np.ndarray
        Target strike values.
    date : pd.Timestamp
        Observation date.
    exdate : pd.Timestamp
        Option expiry date.

    Returns
    -------
    np.ndarray
        Interpolated (and extrapolated) IV values on *strike_grid*.
    """
    slice_df = iv_df[
        (iv_df["date"] == date) & (iv_df["exdate"] == exdate)
    ].sort_values("strike_price")

    if slice_df.empty:
        return np.full(len(strike_grid), np.nan)

    obs_strikes = slice_df["strike_price"].values
    obs_ivs = slice_df["iv"].values

    # np.interp handles flat extrapolation at endpoints automatically
    return np.interp(strike_grid, obs_strikes, obs_ivs)


def iv_to_price(
    iv: float,
    F: float,
    K: float,
    D: float,
    tau: float,
    cp_flag: str,
) -> float:
    """Convert an implied volatility to an option price using Black-76.

    Black-76 formulae:

        d1 = [log(F/K) + 0.5·σ²·τ] / (σ·√τ)
        d2 = d1 − σ·√τ

        Call = D · [F·N(d1) − K·N(d2)]
        Put  = D · [K·N(−d2) − F·N(−d1)]

    Parameters
    ----------
    iv : float
        Implied volatility (annualised).
    F : float
        Forward price.
    K : float
        Strike price.
    D : float
        Discount factor.
    tau : float
        Time to expiry in years.
    cp_flag : str
        ``'C'`` for call, ``'P'`` for put.

    Returns
    -------
    float
        Black-76 option price.
    """
    if tau <= 0 or iv <= 0 or F <= 0 or K <= 0:
        intrinsic = max(F - K, 0.0) if cp_flag == "C" else max(K - F, 0.0)
        return D * intrinsic

    sqrt_tau = np.sqrt(tau)
    d1 = (np.log(F / K) + 0.5 * iv ** 2 * tau) / (iv * sqrt_tau)
    d2 = d1 - iv * sqrt_tau

    if cp_flag == "C":
        return D * (F * norm.cdf(d1) - K * norm.cdf(d2))
    else:
        return D * (K * norm.cdf(-d2) - F * norm.cdf(-d1))
