"""
Variance-swap rate computation via model-free integration.

Implements the Britten-Jones & Neuberger (2000) / Carr & Madan (1998)
replication formula:

    V_{tT} = (2 / (D_{tT} · τ)) · [∫₀^F P(K)/K² dK  +  ∫_F^∞ C(K)/K² dK]

Prices are computed from the IV surface via Black-76 to maintain internal
consistency with the extracted discount factors and forward prices.
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd
from scipy.stats import norm

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Vectorised Black-76 pricer (avoids Python-level loops in the integrand)
# ─────────────────────────────────────────────────────────────────────────────

def _b76_put_vec(F: float, K_arr: np.ndarray, D: float,
                 iv_arr: np.ndarray, tau: float) -> np.ndarray:
    """Vectorised Black-76 put prices for an array of (K, IV) pairs."""
    safe = (iv_arr > 0) & (K_arr > 0)
    out = np.zeros(len(K_arr))
    if not safe.any():
        return out
    sqrt_tau = np.sqrt(tau)
    d1 = (np.log(F / K_arr[safe]) + 0.5 * iv_arr[safe] ** 2 * tau) / (
        iv_arr[safe] * sqrt_tau
    )
    d2 = d1 - iv_arr[safe] * sqrt_tau
    out[safe] = D * (K_arr[safe] * norm.cdf(-d2) - F * norm.cdf(-d1))
    out[~safe] = D * np.maximum(K_arr[~safe] - F, 0.0)
    return out


def _b76_call_vec(F: float, K_arr: np.ndarray, D: float,
                  iv_arr: np.ndarray, tau: float) -> np.ndarray:
    """Vectorised Black-76 call prices for an array of (K, IV) pairs."""
    safe = (iv_arr > 0) & (K_arr > 0)
    out = np.zeros(len(K_arr))
    if not safe.any():
        return out
    sqrt_tau = np.sqrt(tau)
    d1 = (np.log(F / K_arr[safe]) + 0.5 * iv_arr[safe] ** 2 * tau) / (
        iv_arr[safe] * sqrt_tau
    )
    d2 = d1 - iv_arr[safe] * sqrt_tau
    out[safe] = D * (F * norm.cdf(d1) - K_arr[safe] * norm.cdf(d2))
    out[~safe] = D * np.maximum(F - K_arr[~safe], 0.0)
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Per-(date, exdate) variance-swap rate
# ─────────────────────────────────────────────────────────────────────────────

def compute_variance_swap_rate(
    date: pd.Timestamp,
    exdate: pd.Timestamp,
    iv_surface_df: pd.DataFrame,
    forward_df: pd.DataFrame,
    discount_df: pd.DataFrame,
    n_points: int = 1000,
) -> float:
    """Compute the model-free variance-swap rate V_{tT}.

    Integration grid
    ~~~~~~~~~~~~~~~~
    Lower limit : K_low  = F · exp(−4 · σ_p · √τ)
    Upper limit : K_high = F · exp(+4 · σ_c · √τ)

    where σ_p is the IV at the lowest observed strike and σ_c is the IV at
    the highest observed strike.  Constant-IV extrapolation is applied beyond
    observed strikes.  Trapezoidal quadrature with *n_points* subdivisions
    per side (puts below F, calls above F).

    Parameters
    ----------
    date : pd.Timestamp
        Observation date.
    exdate : pd.Timestamp
        Option expiry date.
    iv_surface_df : pd.DataFrame
        Output of :func:`~iv_surface.build_iv_surface`.
    forward_df : pd.DataFrame
        Output of :func:`~parity_extraction.estimate_forward_prices`.
    discount_df : pd.DataFrame
        Output of :func:`~parity_extraction.estimate_discount_factors`.
    n_points : int, optional
        Number of integration nodes per side (default 1 000).

    Returns
    -------
    float
        Variance-swap rate V_{tT}, or ``np.nan`` if data are insufficient.
    """
    fwd_row = forward_df[
        (forward_df["date"] == date) & (forward_df["exdate"] == exdate)
    ]
    dis_row = discount_df[
        (discount_df["date"] == date) & (discount_df["exdate"] == exdate)
    ]
    if fwd_row.empty or dis_row.empty:
        return np.nan

    F = float(fwd_row["F_tT"].iloc[0])
    D = float(dis_row["D_hat"].iloc[0])
    tau = float(fwd_row["tau"].iloc[0])

    if F <= 0 or D <= 0 or tau <= 0:
        return np.nan

    # Pull the IV slice for this (date, exdate)
    slice_df = iv_surface_df[
        (iv_surface_df["date"] == date) & (iv_surface_df["exdate"] == exdate)
    ].sort_values("strike_price")

    if len(slice_df) < 2:
        return np.nan

    obs_strikes = slice_df["strike_price"].values
    obs_ivs = slice_df["iv"].values

    # Endpoint IVs for integration range
    sigma_p = float(obs_ivs[0])    # IV at lowest observed strike (put side)
    sigma_c = float(obs_ivs[-1])   # IV at highest observed strike (call side)

    K_low = F * np.exp(-4.0 * sigma_p * np.sqrt(tau))
    K_high = F * np.exp(4.0 * sigma_c * np.sqrt(tau))
    K_low = max(K_low, 1.0)   # avoid zero/negative strikes

    # Build grids
    put_grid = np.linspace(K_low, F, n_points + 1)
    call_grid = np.linspace(F, K_high, n_points + 1)

    put_ivs = np.interp(put_grid, obs_strikes, obs_ivs)
    call_ivs = np.interp(call_grid, obs_strikes, obs_ivs)

    put_prices = _b76_put_vec(F, put_grid, D, put_ivs, tau)
    call_prices = _b76_call_vec(F, call_grid, D, call_ivs, tau)

    put_integrand = np.where(put_grid > 0, put_prices / put_grid ** 2, 0.0)
    call_integrand = np.where(call_grid > 0, call_prices / call_grid ** 2, 0.0)

    put_integral = float(np.trapz(put_integrand, put_grid))
    call_integral = float(np.trapz(call_integrand, call_grid))

    V_tT = (2.0 / (D * tau)) * (put_integral + call_integral)
    return V_tT


# ─────────────────────────────────────────────────────────────────────────────
# Batch computation
# ─────────────────────────────────────────────────────────────────────────────

def compute_all_variance_swaps(
    iv_surface_df: pd.DataFrame,
    forward_df: pd.DataFrame,
    discount_df: pd.DataFrame,
) -> pd.DataFrame:
    """Compute variance-swap rates for all (date, exdate) pairs.

    Parameters
    ----------
    iv_surface_df : pd.DataFrame
        Output of :func:`~iv_surface.build_iv_surface`.
    forward_df : pd.DataFrame
        Output of :func:`~parity_extraction.estimate_forward_prices`.
    discount_df : pd.DataFrame
        Output of :func:`~parity_extraction.estimate_discount_factors`.

    Returns
    -------
    pd.DataFrame
        Columns: ``date``, ``exdate``, ``tau``, ``V_tT``, ``vsv_tT``
        where ``vsv_tT = sqrt(V_tT)`` (the variance-swap volatility).
    """
    pairs = forward_df[["date", "exdate", "tau"]].drop_duplicates()
    records = []
    total = len(pairs)
    for i, (_, row) in enumerate(pairs.iterrows()):
        date = row["date"]
        exdate = row["exdate"]
        tau = row["tau"]
        V = compute_variance_swap_rate(
            date, exdate, iv_surface_df, forward_df, discount_df
        )
        vsv = np.sqrt(V) if (not np.isnan(V) and V >= 0) else np.nan
        records.append({"date": date, "exdate": exdate, "tau": tau,
                         "V_tT": V, "vsv_tT": vsv})
        if (i + 1) % 200 == 0:
            logger.info("  compute_all_variance_swaps: %d/%d done.", i + 1, total)

    return pd.DataFrame(records)


# ─────────────────────────────────────────────────────────────────────────────
# CVS benchmarks
# ─────────────────────────────────────────────────────────────────────────────

def compute_cvs_benchmarks(
    vsv_df: pd.DataFrame,
    target_days: list = None,
    cutoff_date: str = "2009-12-18",
) -> dict:
    """Compute constant-variance-swap (CVS) benchmarks for each target maturity.

    For each target maturity the benchmark σ̃*_τ is the time-series average of
    vsv_{tT} interpolated to that maturity, using only data up to and
    including *cutoff_date* (no look-ahead bias).

    Parameters
    ----------
    vsv_df : pd.DataFrame
        Output of :func:`compute_all_variance_swaps` (must have ``date``,
        ``tau``, ``vsv_tT``).
    target_days : list of int, optional
        Target maturities in calendar days.  Defaults to
        [30, 60, 90, 120, 180, 270, 360].
    cutoff_date : str, optional
        Upper bound for the averaging window (inclusive).

    Returns
    -------
    dict
        Mapping target_days (int) → average vsv_tT (float),
        i.e. σ̃*_τ for each maturity τ.
    """
    if target_days is None:
        target_days = [30, 60, 90, 120, 180, 270, 360]

    cutoff = pd.Timestamp(cutoff_date)
    pre_df = vsv_df[vsv_df["date"] <= cutoff].dropna(subset=["vsv_tT"])

    target_taus = np.array(target_days) / 365.0
    accum = {td: [] for td in target_days}

    for date, grp in pre_df.groupby("date"):
        grp_s = grp.sort_values("tau").dropna(subset=["vsv_tT"])
        if grp_s.empty:
            continue
        obs_tau = grp_s["tau"].values
        obs_vsv = grp_s["vsv_tT"].values
        interp_vals = np.interp(target_taus, obs_tau, obs_vsv)
        for td, iv in zip(target_days, interp_vals):
            accum[td].append(iv)

    benchmarks = {}
    for td in target_days:
        vals = accum[td]
        benchmarks[td] = float(np.mean(vals)) if vals else np.nan
        logger.info(
            "CVS benchmark τ=%d days: σ̃* = %.4f (n=%d dates).",
            td, benchmarks[td], len(vals),
        )

    return benchmarks


# ─────────────────────────────────────────────────────────────────────────────
# Simple array-level wrappers (used by tests and forecast_engine)
# ─────────────────────────────────────────────────────────────────────────────

def compute_variance_swap(
    put_strikes: np.ndarray,
    put_prices: np.ndarray,
    call_strikes: np.ndarray,
    call_prices: np.ndarray,
    F: float,
    D: float,
    tau: float,
    n_points: int = 500,
) -> float:
    """Compute the model-free variance-swap rate V_{tT}.

    V_{tT} = (2 / (D · τ)) · [∫₀^F P(K)/K² dK  +  ∫_F^∞ C(K)/K² dK]

    Parameters
    ----------
    put_strikes, call_strikes : np.ndarray
        Strike arrays for puts and calls.
    put_prices, call_prices : np.ndarray
        Corresponding mid prices.
    F : float
        Forward price.
    D : float
        Discount factor.
    tau : float
        Time to expiry in years.
    n_points : int
        Number of quadrature points per side.

    Returns
    -------
    float
        Annualised variance-swap rate V_{tT} ≥ 0.
    """
    put_strikes = np.asarray(put_strikes, float)
    put_prices = np.asarray(put_prices, float)
    call_strikes = np.asarray(call_strikes, float)
    call_prices = np.asarray(call_prices, float)

    # Put side: strikes <= F
    pm = put_strikes <= F
    ks_p = put_strikes[pm]
    ps_p = put_prices[pm]

    # Call side: strikes >= F
    cm = call_strikes >= F
    ks_c = call_strikes[cm]
    ps_c = call_prices[cm]

    if len(ks_p) < 2 and len(ks_c) < 2:
        return 0.0

    integral = 0.0
    if len(ks_p) >= 2:
        K_grid = np.linspace(ks_p[0], F, n_points)
        P_grid = np.interp(K_grid, ks_p, ps_p, left=ps_p[0], right=ps_p[-1])
        integral += float(np.trapz(P_grid / K_grid ** 2, K_grid))

    if len(ks_c) >= 2:
        K_grid = np.linspace(F, ks_c[-1], n_points)
        C_grid = np.interp(K_grid, ks_c, ps_c, left=ps_c[0], right=ps_c[-1])
        integral += float(np.trapz(C_grid / K_grid ** 2, K_grid))

    V = (2.0 / (D * tau)) * integral
    return max(float(V), 0.0)


def compute_vsv(V: float) -> float:
    """Variance-swap volatility: vsv = sqrt(V_{tT})."""
    return float(np.sqrt(max(V, 0.0)))


def compute_cvs_benchmark(
    vsv_series: "pd.Series",
    cutoff_date: str = "2009-12-18",
) -> float:
    """Compute the CVS benchmark as the mean vsv up to *cutoff_date*.

    Parameters
    ----------
    vsv_series : pd.Series
        Time-indexed series of variance-swap volatilities.
    cutoff_date : str
        Upper bound (inclusive) for the pre-OOS averaging window.

    Returns
    -------
    float
        Mean vsv over the pre-cutoff sample, or NaN if no data.
    """
    import pandas as _pd

    cutoff = _pd.Timestamp(cutoff_date)
    pre = vsv_series[vsv_series.index <= cutoff].dropna()
    return float(pre.mean()) if len(pre) > 0 else float('nan')
