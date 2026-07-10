"""
Out-of-sample forecast evaluation utilities.

Implements:
- Campbell–Thompson (2008) R²_OS
- Clark–West (2007) approximately-normal test for nested models
- Mincer–Zarnowitz regression with HAC standard errors
- Rational-expectations (Mincer–Zarnowitz) regression with maturity-aware HAC
- Pooled regression across maturities with maturity fixed effects
- Publication-style table formatter
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from scipy.stats import norm as scipy_norm


# ─────────────────────────────────────────────────────────────────────────────
# Campbell–Thompson R²_OS
# ─────────────────────────────────────────────────────────────────────────────

def compute_r2os(
    forecasts: np.ndarray,
    realized: np.ndarray,
    benchmark: np.ndarray,
) -> float:
    """
    Campbell–Thompson (2008) out-of-sample R².

    R²_OS = 1 − MSFE_model / MSFE_benchmark

    Parameters
    ----------
    forecasts : np.ndarray
        Model forecasts (EP predictions).
    realized : np.ndarray
        Realised excess returns.
    benchmark : np.ndarray
        Benchmark forecasts (e.g. historical average).

    Returns
    -------
    float
        R²_OS ∈ (−∞, 1].  Positive values indicate model beats benchmark.
    """
    forecasts = np.asarray(forecasts, float)
    realized = np.asarray(realized, float)
    benchmark = np.asarray(benchmark, float)

    mask = np.isfinite(forecasts) & np.isfinite(realized) & np.isfinite(benchmark)
    if mask.sum() < 2:
        return float('nan')

    e_model = realized[mask] - forecasts[mask]
    e_bench = realized[mask] - benchmark[mask]

    msfe_model = float(np.mean(e_model ** 2))
    msfe_bench = float(np.mean(e_bench ** 2))

    if msfe_bench == 0:
        return float('nan')
    return float(1.0 - msfe_model / msfe_bench)


def compute_campbell_thompson_r2(
    realized: np.ndarray,
    forecast: np.ndarray,
    benchmark: np.ndarray,
) -> float:
    """
    Campbell–Thompson (2008) out-of-sample R².

    R²_OS = 1 - sum((realized - forecast)^2) / sum((realized - benchmark)^2)

    A positive value indicates that the forecast beats the benchmark; 1
    indicates perfect forecast.

    Parameters
    ----------
    realized : np.ndarray
        Realised equity premium series.
    forecast : np.ndarray
        Model forecast to evaluate.
    benchmark : np.ndarray
        Benchmark forecast (typically the historical average).

    Returns
    -------
    float
        Out-of-sample R² statistic.
    """
    return compute_r2os(forecast, realized, benchmark)


# ─────────────────────────────────────────────────────────────────────────────
# Mincer–Zarnowitz regression
# ─────────────────────────────────────────────────────────────────────────────

def regression_test(
    forecasts: np.ndarray,
    realized: np.ndarray,
    use_hac: bool = True,
    n_lags: int = 3,
) -> dict:
    """
    Mincer–Zarnowitz efficiency regression: realized = α + β × forecast + ε.

    Unbiasedness: H₀: α = 0, β = 1.

    Parameters
    ----------
    forecasts : np.ndarray
        Model forecast series.
    realized : np.ndarray
        Realised outcome series.
    use_hac : bool
        Use Newey–West HAC covariance if True, else OLS.
    n_lags : int
        Number of lags for the HAC estimator.

    Returns
    -------
    dict
        Keys: alpha, beta, alpha_se, beta_se, p_value_alpha, p_value_beta,
              r_squared, use_hac, n_obs.
    """
    forecasts = np.asarray(forecasts, float)
    realized = np.asarray(realized, float)

    mask = np.isfinite(forecasts) & np.isfinite(realized)
    f = forecasts[mask]
    r = realized[mask]

    if len(f) < 3:
        return {'alpha': float('nan'), 'beta': float('nan'),
                'alpha_se': float('nan'), 'beta_se': float('nan'),
                'p_value_alpha': float('nan'), 'p_value_beta': float('nan'),
                'r_squared': float('nan'), 'use_hac': use_hac, 'n_obs': int(mask.sum())}

    X = sm.add_constant(f, prepend=True)
    model = sm.OLS(r, X)

    if use_hac:
        res = model.fit(cov_type='HAC', cov_kwds={'maxlags': n_lags})
    else:
        res = model.fit()

    return {
        'alpha': float(res.params[0]),
        'beta': float(res.params[1]),
        'alpha_se': float(res.bse[0]),
        'beta_se': float(res.bse[1]),
        'p_value_alpha': float(res.pvalues[0]),
        'p_value_beta': float(res.pvalues[1]),
        'r_squared': float(res.rsquared),
        'use_hac': use_hac,
        'n_obs': int(mask.sum()),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Clark–West test
# ─────────────────────────────────────────────────────────────────────────────

def _clark_west_legacy(
    forecasts_unrestricted: np.ndarray,
    forecasts_restricted: np.ndarray,
    realized: np.ndarray,
    n_lags: int = 3,
) -> dict:
    """
    Clark–West (2007) test — legacy internal API.

    Used by :func:`evaluate_forecast_panel`.  External callers should use
    :func:`clark_west_test` instead.
    """
    y1 = np.asarray(forecasts_unrestricted, float)
    y2 = np.asarray(forecasts_restricted, float)
    r = np.asarray(realized, float)

    mask = np.isfinite(y1) & np.isfinite(y2) & np.isfinite(r)
    y1, y2, r = y1[mask], y2[mask], r[mask]
    n = len(r)

    if n < 3:
        return {'statistic': float('nan'), 'p_value': float('nan'),
                'mean_adj': float('nan'), 'se': float('nan'), 'n_obs': n}

    e1 = r - y1
    e2 = r - y2
    f_adj = e2 ** 2 - e1 ** 2 + (y1 - y2) ** 2
    f_bar = float(np.mean(f_adj))

    f_demeaned = f_adj - f_bar
    var_f = float(np.mean(f_demeaned ** 2))
    for lag in range(1, n_lags + 1):
        cov_lag = float(np.mean(f_demeaned[lag:] * f_demeaned[:-lag]))
        weight = 1.0 - lag / (n_lags + 1)
        var_f += 2 * weight * cov_lag
    var_f = max(var_f, 1e-20)
    se = float(np.sqrt(var_f / n))

    stat = float(f_bar / se) if se > 0 else float('nan')
    p_val = float(1.0 - scipy_norm.cdf(stat)) if np.isfinite(stat) else float('nan')

    return {'statistic': stat, 'p_value': p_val, 'mean_adj': f_bar, 'se': se, 'n_obs': n}


def clark_west_test(
    realized: np.ndarray,
    forecast1: np.ndarray,
    forecast2: np.ndarray,
    maturity_days: int,
) -> dict:
    """
    Clark–West (2007) test of equal predictive accuracy.

    H0: forecast2 is no worse than forecast1.  Rejection (positive CW
    statistic, small one-sided p-value) supports forecast1 outperforming
    forecast2.

    The CW adjustment series is::

        f_hat_t = (realized - forecast2)^2 - (realized - forecast1)^2
                  + (forecast1 - forecast2)^2

    The test statistic is the HAC t-statistic from regressing ``f_hat_t``
    on a constant, using Newey-West lags = ceil(1.5 * maturity_days / 30).

    Parameters
    ----------
    realized : np.ndarray
        Realised equity premium series.
    forecast1 : np.ndarray
        Proposed model forecast (the "better" candidate under H1).
    forecast2 : np.ndarray
        Benchmark forecast.
    maturity_days : int
        Option maturity in calendar days, used to set HAC lag length.

    Returns
    -------
    dict
        Keys:
          'cw_stat'  (float): CW HAC t-statistic.
          'p_value'  (float): one-sided p-value P(Z > cw_stat).
    """
    realized = np.asarray(realized, dtype=float)
    forecast1 = np.asarray(forecast1, dtype=float)
    forecast2 = np.asarray(forecast2, dtype=float)
    mask = np.isfinite(realized) & np.isfinite(forecast1) & np.isfinite(forecast2)
    r, f1, f2 = realized[mask], forecast1[mask], forecast2[mask]

    if len(r) < 3:
        return {"cw_stat": float("nan"), "p_value": float("nan")}

    f_hat = (r - f2) ** 2 - (r - f1) ** 2 + (f1 - f2) ** 2

    nlags = math.ceil(1.5 * maturity_days / 30)
    ones = np.ones(len(f_hat))
    res = sm.OLS(f_hat, ones).fit(cov_type="HAC", cov_kwds={"maxlags": nlags})

    cw_stat = float(np.asarray(res.tvalues)[0])
    p_value = float(stats.norm.sf(cw_stat))
    return {"cw_stat": cw_stat, "p_value": p_value}


# ─────────────────────────────────────────────────────────────────────────────
# Batch evaluation helper
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_forecast_panel(
    forecast_df: pd.DataFrame,
    realized_col: str = 'realized_epr',
    benchmark_cols: list | None = None,
    forecast_cols: list | None = None,
) -> pd.DataFrame:
    """
    Compute R²_OS and CW statistics for each model vs each benchmark.

    Parameters
    ----------
    forecast_df : pd.DataFrame
        Must contain *realized_col* and all columns in *benchmark_cols*
        and *forecast_cols*.
    realized_col : str
        Column name for realised excess returns.
    benchmark_cols : list of str
        Benchmark forecast columns (e.g. ['ha', 'm_bound', 'cyl_bound']).
    forecast_cols : list of str
        Model forecast columns to evaluate.

    Returns
    -------
    pd.DataFrame
        Index: (forecast, benchmark); Columns: r2os, cw_stat, cw_pval.
    """
    if benchmark_cols is None:
        benchmark_cols = [c for c in forecast_df.columns
                          if c in ('ha', 'm_bound', 'cyl_bound')]
    if forecast_cols is None:
        forecast_cols = [c for c in forecast_df.columns
                         if c not in [realized_col] + benchmark_cols]

    r = forecast_df[realized_col].values
    rows = []
    for fc in forecast_cols:
        f = forecast_df[fc].values
        for bc in benchmark_cols:
            b = forecast_df[bc].values
            r2 = compute_r2os(f, r, b)
            cw = _clark_west_legacy(f, b, r)
            rows.append({
                'forecast': fc,
                'benchmark': bc,
                'r2os': r2,
                'cw_stat': cw['statistic'],
                'cw_pval': cw['p_value'],
            })

    return pd.DataFrame(rows).set_index(['forecast', 'benchmark'])


# ─────────────────────────────────────────────────────────────────────────────
# Rational-expectations regression (experiment 5 API)
# ─────────────────────────────────────────────────────────────────────────────

def _nlags_from_maturity(maturity_days: int) -> int:
    """Return Newey-West lag count: ceil(1.5 * maturity_days / 30)."""
    return math.ceil(1.5 * maturity_days / 30)


def _assemble_reg_result(
    res: sm.regression.linear_model.RegressionResultsWrapper,
) -> dict:
    """
    Extract standardised regression statistics from a fitted HAC OLS result.

    Returns alpha (constant) and beta (first slope) with SEs, CIs, p-values,
    and composite hypothesis-test p-values.

    Parameters
    ----------
    res : RegressionResultsWrapper
        Fitted statsmodels OLS result with HAC covariance.

    Returns
    -------
    dict
        Keys: alpha, beta, se_alpha, se_beta,
              ci_alpha_lower, ci_alpha_upper, ci_beta_lower, ci_beta_upper,
              p_alpha, p_beta, r_squared, n_obs,
              p_alpha_zero, p_beta_one, p_beta_zero.
    """
    params = np.asarray(res.params)
    bse = np.asarray(res.bse)
    pvalues = np.asarray(res.pvalues)
    ci = np.asarray(res.conf_int(alpha=0.05))

    alpha = float(params[0])
    beta = float(params[1])
    se_alpha = float(bse[0])
    se_beta = float(bse[1])

    t_beta_one = (beta - 1.0) / se_beta if se_beta > 0 else float("nan")
    p_beta_one = float(2.0 * stats.norm.sf(abs(t_beta_one))) if np.isfinite(t_beta_one) else float("nan")

    return {
        "alpha": alpha,
        "beta": beta,
        "se_alpha": se_alpha,
        "se_beta": se_beta,
        "ci_alpha_lower": float(ci[0, 0]),
        "ci_alpha_upper": float(ci[0, 1]),
        "ci_beta_lower": float(ci[1, 0]),
        "ci_beta_upper": float(ci[1, 1]),
        "p_alpha": float(pvalues[0]),
        "p_beta": float(pvalues[1]),
        "r_squared": float(res.rsquared),
        "n_obs": int(res.nobs),
        "p_alpha_zero": float(pvalues[0]),
        "p_beta_one": p_beta_one,
        "p_beta_zero": float(pvalues[1]),
    }


def run_rational_expectations_regression(
    realized: np.ndarray,
    forecast: np.ndarray,
    maturity_days: int,
) -> dict:
    """
    Run a Mincer–Zarnowitz rational-expectations regression with HAC errors.

    Model: EPR_t = alpha + beta * Forecast_t + epsilon_t

    Newey-West lags are set to ceil(1.5 * maturity_days / 30).

    Tests included:

    * H0: alpha = 0  (Wald / t-test, key ``p_alpha_zero``)
    * H0: beta  = 0  (Wald / t-test, key ``p_beta_zero``)
    * H0: beta  = 1  (two-sided asymptotic normal, key ``p_beta_one``)

    Parameters
    ----------
    realized : np.ndarray
        Time series of realised equity-premium returns (EPR_t).
    forecast : np.ndarray
        Time series of forecast equity premiums, aligned with realised.
    maturity_days : int
        Option maturity in calendar days, used to determine HAC lag length.

    Returns
    -------
    dict
        Keys: alpha, beta, se_alpha, se_beta,
              ci_alpha_lower, ci_alpha_upper, ci_beta_lower, ci_beta_upper,
              p_alpha, p_beta, r_squared, n_obs,
              p_alpha_zero, p_beta_one, p_beta_zero.
    """
    realized = np.asarray(realized, dtype=float)
    forecast = np.asarray(forecast, dtype=float)
    mask = np.isfinite(realized) & np.isfinite(forecast)
    n_valid = int(mask.sum())

    # Need at least 4 observations to run a meaningful 2-parameter regression.
    if n_valid < 4:
        nan = float("nan")
        return {
            "alpha": nan, "beta": nan, "se_alpha": nan, "se_beta": nan,
            "ci_alpha_lower": nan, "ci_alpha_upper": nan,
            "ci_beta_lower": nan, "ci_beta_upper": nan,
            "p_alpha": nan, "p_beta": nan, "r_squared": nan,
            "n_obs": n_valid,
            "p_alpha_zero": nan, "p_beta_one": nan, "p_beta_zero": nan,
        }

    y = realized[mask]
    X = sm.add_constant(forecast[mask], has_constant="add")
    nlags = _nlags_from_maturity(maturity_days)
    res = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": nlags})
    return _assemble_reg_result(res)


def run_pooled_regression(
    realized_dict: dict,
    forecast_dict: dict,
) -> dict:
    """
    Run a pooled OLS regression across all maturities with maturity dummies.

    Each maturity's series is normalised by its own realised-return standard
    deviation before stacking, making slope estimates comparable across
    horizons.  Maturity fixed effects are included via indicator dummies
    (the shortest maturity is the omitted base category).

    Parameters
    ----------
    realized_dict : dict
        Mapping {maturity_days (int): realized array (np.ndarray)}.
    forecast_dict : dict
        Mapping {maturity_days (int): forecast array (np.ndarray)}, same keys.

    Returns
    -------
    dict
        Same keys as :func:`run_rational_expectations_regression` plus
        ``n_maturities`` (int).
    """
    maturities = sorted(realized_dict.keys())
    n_mat = len(maturities)

    realized_parts: list[np.ndarray] = []
    forecast_parts: list[np.ndarray] = []
    dummy_parts: list[np.ndarray] = []

    for i, mat in enumerate(maturities):
        r = np.asarray(realized_dict[mat], dtype=float)
        f = np.asarray(forecast_dict[mat], dtype=float)
        mask = np.isfinite(r) & np.isfinite(f)
        r, f = r[mask], f[mask]
        std_r = float(np.std(r, ddof=1))
        if std_r > 0:
            r = r / std_r
            f = f / std_r

        realized_parts.append(r)
        forecast_parts.append(f)

        # Indicator for each maturity except the first (base category)
        d = np.zeros((len(r), n_mat - 1))
        if i > 0:
            d[:, i - 1] = 1.0
        dummy_parts.append(d)

    y = np.concatenate(realized_parts)
    f_stack = np.concatenate(forecast_parts)
    D = np.vstack(dummy_parts)
    X = np.column_stack([np.ones(len(y)), f_stack, D])

    avg_mat = float(np.mean(maturities))
    nlags = _nlags_from_maturity(int(round(avg_mat)))
    res = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": nlags})

    result = _assemble_reg_result(res)
    result["n_maturities"] = n_mat
    return result


def format_regression_table(
    results_list: list,
    filename: str,
) -> pd.DataFrame:
    """
    Format regression result dicts into a publication-style table and save as CSV.

    Numeric regression statistics are rounded to standard publication
    precision.  Metadata keys (e.g. 'maturity', 'forecast_type', 'label')
    present in the input dicts are preserved as-is.

    Parameters
    ----------
    results_list : list
        List of dicts, each produced by :func:`run_rational_expectations_regression`
        or :func:`run_pooled_regression`, optionally augmented with metadata keys.
    filename : str
        Path at which to save the CSV file.

    Returns
    -------
    pd.DataFrame
        Formatted table (same data as saved CSV).
    """
    df = pd.DataFrame(results_list)

    round_4 = [
        "alpha", "beta", "se_alpha", "se_beta",
        "ci_alpha_lower", "ci_alpha_upper",
        "ci_beta_lower", "ci_beta_upper",
        "r_squared",
    ]
    round_3 = [
        "p_alpha", "p_beta",
        "p_alpha_zero", "p_beta_one", "p_beta_zero",
        "cw_stat", "r2_os",
    ]

    for col in round_4:
        if col in df.columns:
            df[col] = df[col].round(4)
    for col in round_3:
        if col in df.columns:
            df[col] = df[col].round(3)

    df.to_csv(filename, index=False)
    return df

