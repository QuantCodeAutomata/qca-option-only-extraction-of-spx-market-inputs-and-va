"""
Market-input extraction via put-call parity.

All estimators follow the replication approach of Carr & Wu (2009) and related
literature.  For each (date, expiry) pair the module estimates:

* discount factors  D̂_{tT}   and implied risk-free rates r̃
* implied spot      S̃_t      and implied dividend growth
* dividend yields   q̃_{tT}
* forward prices    F_{tT}

Mathematical background
-----------------------
Put-call parity (no-arbitrage):

    C(K) − P(K) = D_{tT} · (F_{tT} − K)

where D_{tT} = exp(−r·τ) is the discount factor and F_{tT} is the forward
price.  All estimation is equation-based on matched call–put pairs.
"""

import logging

import numpy as np
import pandas as pd
import statsmodels.api as sm

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _get_matched_pairs(group: pd.DataFrame) -> pd.DataFrame:
    """Pivot a (date, exdate) group to wide format with both C and P columns.

    Parameters
    ----------
    group : pd.DataFrame
        Rows for a single (date, exdate) slice.

    Returns
    -------
    pd.DataFrame
        Columns: ``strike_price``, ``mid_C``, ``mid_P``.
        Only strikes with *both* a call and a put are retained.
    """
    calls = group[group["cp_flag"] == "C"][["strike_price", "mid"]].rename(
        columns={"mid": "mid_C"}
    )
    puts = group[group["cp_flag"] == "P"][["strike_price", "mid"]].rename(
        columns={"mid": "mid_P"}
    )
    matched = calls.merge(puts, on="strike_price", how="inner").sort_values(
        "strike_price"
    )
    return matched


# ─────────────────────────────────────────────────────────────────────────────
# 1. Discount factors
# ─────────────────────────────────────────────────────────────────────────────

def estimate_discount_factors(df: pd.DataFrame) -> pd.DataFrame:
    """Estimate risk-neutral discount factors from put-call parity.

    For each (date, exdate) pair and every admissible strike pair (Kᵢ < Kⱼ):

        D̂ᵢⱼ = [(P(Kⱼ) − C(Kⱼ)) − (P(Kᵢ) − C(Kᵢ))] / (Kⱼ − Kᵢ)

    The per-expiry estimate D̂_{tT} is the cross-pair median.  The
    continuously-compounded rate follows from D̂_{tT} = exp(−r̃·τ).

    Parameters
    ----------
    df : pd.DataFrame
        Filtered options DataFrame (output of :mod:`filters.apply_all_filters`).
        Must contain: ``date``, ``exdate``, ``strike_price``, ``cp_flag``,
        ``mid``, ``tau``.

    Returns
    -------
    pd.DataFrame
        Columns: ``date``, ``exdate``, ``tau``, ``D_hat``, ``r_tilde``.
    """
    records = []
    for (date, exdate), group in df.groupby(["date", "exdate"]):
        tau = group["tau"].iloc[0]
        matched = _get_matched_pairs(group)
        if len(matched) < 2:
            continue

        strikes = matched["strike_price"].values
        mid_c = matched["mid_C"].values
        mid_p = matched["mid_P"].values
        parity = mid_p - mid_c   # P − C for each strike

        d_vals = []
        n = len(strikes)
        for i in range(n):
            for j in range(i + 1, n):
                dK = strikes[j] - strikes[i]
                if dK <= 0:
                    continue
                d_ij = (parity[j] - parity[i]) / dK
                d_vals.append(d_ij)

        if not d_vals:
            continue

        d_hat = float(np.median(d_vals))
        if tau <= 0 or d_hat <= 0:
            r_tilde = np.nan
        else:
            r_tilde = -np.log(d_hat) / tau

        records.append({
            "date": date,
            "exdate": exdate,
            "tau": tau,
            "D_hat": d_hat,
            "r_tilde": r_tilde,
        })

    result = pd.DataFrame(records)
    if result.empty:
        return result

    # Diagnostic flag
    bad = (result["D_hat"] <= 0) | (result["D_hat"] > 1)
    if bad.any():
        logger.warning(
            "%d (date, exdate) pairs have D_hat outside (0, 1].", bad.sum()
        )
    return result


# ─────────────────────────────────────────────────────────────────────────────
# 2. Implied spot
# ─────────────────────────────────────────────────────────────────────────────

def estimate_implied_spot(
    df: pd.DataFrame,
    discount_df: pd.DataFrame,
) -> pd.Series:
    """Estimate the implied spot price S̃_t by cross-sectional regression.

    For each date t, matched call–put pairs across maturities (10 days to
    1.25 years) define the observable:

        Y_{tTK} = log(C(K) − P(K) + K · D̂_{tT})

    Under no-arbitrage:  Y = log(S̃_t) − q̃·τ + ε

    An OLS regression of Y on τ yields

        S̃_t = exp(intercept),   q_spot = −slope

    Parameters
    ----------
    df : pd.DataFrame
        Filtered options DataFrame.
    discount_df : pd.DataFrame
        Output of :func:`estimate_discount_factors`.

    Returns
    -------
    pd.Series
        Implied spot prices S̃_t indexed by date.
    """
    df = df.merge(
        discount_df[["date", "exdate", "D_hat"]],
        on=["date", "exdate"],
        how="inner",
    )

    TAU_MIN = 10.0 / 365.0
    TAU_MAX = 1.25

    results = {}
    for date, date_group in df.groupby("date"):
        taus, Ys = [], []
        for (_, exdate), grp in date_group.groupby(["date", "exdate"]):
            tau = grp["tau"].iloc[0]
            if tau < TAU_MIN or tau > TAU_MAX:
                continue
            d_hat = grp["D_hat"].iloc[0]
            matched = _get_matched_pairs(grp)
            if matched.empty:
                continue
            for _, row in matched.iterrows():
                K = row["strike_price"]
                C = row["mid_C"]
                P = row["mid_P"]
                val = C - P + K * d_hat
                if val <= 0:
                    continue
                Ys.append(np.log(val))
                taus.append(tau)

        if len(Ys) < 4:
            continue

        taus_arr = np.array(taus)
        Ys_arr = np.array(Ys)
        X = sm.add_constant(taus_arr)
        try:
            ols = sm.OLS(Ys_arr, X).fit()
            intercept = ols.params[0]
            results[date] = np.exp(intercept)
        except Exception:
            pass

    return pd.Series(results, name="S_tilde")


# ─────────────────────────────────────────────────────────────────────────────
# 3. Dividend yields
# ─────────────────────────────────────────────────────────────────────────────

def estimate_dividend_yields(
    df: pd.DataFrame,
    discount_df: pd.DataFrame,
    spot_series: pd.Series,
) -> pd.DataFrame:
    """Estimate implied dividend yields from put-call parity.

    For each (date, exdate) pair and every admissible strike pair (Kᵢ < Kⱼ):

        Dq̂ᵢⱼ = [(P(Kᵢ) − C(Kᵢ))/Kᵢ − (P(Kⱼ) − C(Kⱼ))/Kⱼ] / [1/Kᵢ − 1/Kⱼ]

    Analytically, Dq̂ᵢⱼ ≈ −S · exp(−q·τ) < 0.  The per-expiry estimate
    D̃q_{tT} = |median(Dq̂ᵢⱼ)| (taken as a positive number), and

        q̃_{tT} = −(1/τ) · log(D̃q_{tT} / S̃_t)

    Parameters
    ----------
    df : pd.DataFrame
        Filtered options DataFrame.
    discount_df : pd.DataFrame
        Output of :func:`estimate_discount_factors`.
    spot_series : pd.Series
        Implied spot indexed by date (output of :func:`estimate_implied_spot`).

    Returns
    -------
    pd.DataFrame
        Columns: ``date``, ``exdate``, ``tau``, ``Dq_tilde``, ``q_tilde``.
    """
    records = []
    for (date, exdate), group in df.groupby(["date", "exdate"]):
        tau = group["tau"].iloc[0]
        if date not in spot_series.index:
            continue
        S_tilde = spot_series[date]
        if np.isnan(S_tilde) or S_tilde <= 0:
            continue

        matched = _get_matched_pairs(group)
        if len(matched) < 2:
            continue

        strikes = matched["strike_price"].values
        mid_c = matched["mid_C"].values
        mid_p = matched["mid_P"].values
        parity_norm = (mid_p - mid_c) / strikes   # (P − C) / K

        dq_vals = []
        n = len(strikes)
        for i in range(n):
            for j in range(i + 1, n):
                denom = 1.0 / strikes[i] - 1.0 / strikes[j]
                if abs(denom) < 1e-12:
                    continue
                dq_ij = (parity_norm[i] - parity_norm[j]) / denom
                dq_vals.append(dq_ij)

        if not dq_vals:
            continue

        # Analytically Dq_ij ≈ -S·exp(-q·τ); take absolute value for
        # positive Dq_tilde so that q = -(1/τ)·log(Dq_tilde / S_tilde)
        dq_tilde = abs(float(np.median(dq_vals)))
        if dq_tilde <= 0 or tau <= 0:
            q_tilde = np.nan
        else:
            ratio = dq_tilde / S_tilde
            if ratio <= 0:
                q_tilde = np.nan
            else:
                q_tilde = -np.log(ratio) / tau

        records.append({
            "date": date,
            "exdate": exdate,
            "tau": tau,
            "Dq_tilde": dq_tilde,
            "q_tilde": q_tilde,
        })

    result = pd.DataFrame(records)
    if result.empty:
        return result

    bad = result["q_tilde"] < 0
    if bad.any():
        logger.warning(
            "%d (date, exdate) pairs have negative q_tilde.", bad.sum()
        )
    return result


# ─────────────────────────────────────────────────────────────────────────────
# 4. Forward prices
# ─────────────────────────────────────────────────────────────────────────────

def estimate_forward_prices(
    discount_df: pd.DataFrame,
    spot_series: pd.Series,
    div_yield_df: pd.DataFrame,
) -> pd.DataFrame:
    """Compute implied forward prices F_{tT} = S̃_t · exp((r̃ − q̃) · τ).

    Parameters
    ----------
    discount_df : pd.DataFrame
        Output of :func:`estimate_discount_factors`.
    spot_series : pd.Series
        Implied spot indexed by date.
    div_yield_df : pd.DataFrame
        Output of :func:`estimate_dividend_yields`.

    Returns
    -------
    pd.DataFrame
        Columns: ``date``, ``exdate``, ``tau``, ``F_tT``.
    """
    merged = discount_df.merge(
        div_yield_df[["date", "exdate", "q_tilde"]],
        on=["date", "exdate"],
        how="inner",
    )
    merged["S_tilde"] = merged["date"].map(spot_series)

    merged["F_tT"] = merged["S_tilde"] * np.exp(
        (merged["r_tilde"] - merged["q_tilde"]) * merged["tau"]
    )

    result = merged[["date", "exdate", "tau", "F_tT"]].copy()
    return result


# ─────────────────────────────────────────────────────────────────────────────
# Scalar / array wrappers (used by tests and forecast_engine)
# ─────────────────────────────────────────────────────────────────────────────

def extract_discount_factor(
    put_prices: np.ndarray,
    call_prices: np.ndarray,
    strikes: np.ndarray,
    tau: float,
    r_fallback: float = 0.03,
) -> float:
    """Estimate D_{tT} from put-call parity via OLS on (C-P) ~ K.

    Parameters
    ----------
    put_prices, call_prices : array-like
        Matched mid prices.
    strikes : array-like
        Corresponding strike prices.
    tau : float
        Time to expiry in years.
    r_fallback : float
        Fallback rate if regression is degenerate.

    Returns
    -------
    float
        Discount factor in (0, 1].
    """
    from scipy.stats import linregress as _linreg

    cp_diff = np.asarray(call_prices, float) - np.asarray(put_prices, float)
    K = np.asarray(strikes, float)
    if len(K) < 2:
        return float(np.exp(-r_fallback * tau))
    slope, _, *_ = _linreg(K, cp_diff)
    D = float(-slope)
    if not (0 < D <= 1.0):
        D = float(np.exp(-r_fallback * tau))
    return D


def extract_forward(S: float, r: float, q: float, tau: float) -> float:
    """Forward price F = S × exp((r − q) × τ)."""
    return float(S * np.exp((r - q) * tau))


def extract_spot(
    put_prices: np.ndarray,
    call_prices: np.ndarray,
    strikes: np.ndarray,
    D: float,
    tau: float,
    r: float = 0.03,
) -> float:
    """Estimate implied spot S̃ from put-call parity regression."""
    from scipy.stats import linregress as _linreg

    cp_diff = np.asarray(call_prices, float) - np.asarray(put_prices, float)
    K = np.asarray(strikes, float)
    if len(K) < 2:
        return float('nan')
    slope, intercept, *_ = _linreg(K, cp_diff)
    if abs(slope) < 1e-12:
        return float('nan')
    F_est = float(-intercept / slope)
    return float(F_est * np.exp(-r * tau))


def extract_dividend_yield(S: float, F: float, r: float, tau: float) -> float:
    """Dividend yield q = r − log(F/S) / τ."""
    if S <= 0 or F <= 0 or tau <= 0:
        return float('nan')
    return float(r - np.log(F / S) / tau)


# ─────────────────────────────────────────────────────────────────────────────
# 5. Interpolation to target maturities
# ─────────────────────────────────────────────────────────────────────────────

def interpolate_to_target_maturities(
    result_df: pd.DataFrame,
    target_days: list,
    value_col: str,
) -> pd.DataFrame:
    """Linearly interpolate a column to fixed target maturities.

    For each date, the values at observed maturities (τ in years) are
    interpolated (or flat-extrapolated at the endpoints) to each entry of
    *target_days* converted to years.

    Parameters
    ----------
    result_df : pd.DataFrame
        Must contain ``date``, ``tau``, and *value_col*.
    target_days : list of int
        Target maturities in calendar days (e.g. [30, 60, 90, …]).
    value_col : str
        Name of the column to interpolate.

    Returns
    -------
    pd.DataFrame
        Tidy DataFrame with columns ``date``, ``target_days``, *value_col*.
    """
    target_taus = np.array(target_days) / 365.0
    records = []
    for date, grp in result_df.groupby("date"):
        grp_sorted = grp.sort_values("tau").dropna(subset=[value_col])
        if grp_sorted.empty:
            continue
        obs_tau = grp_sorted["tau"].values
        obs_val = grp_sorted[value_col].values
        interp_vals = np.interp(target_taus, obs_tau, obs_val)
        for td, iv in zip(target_days, interp_vals):
            records.append({"date": date, "target_days": td, value_col: iv})

    return pd.DataFrame(records)
