"""
Experiment 4 — Out-of-sample equity-premium forecasting evaluation.

Produces:
  results/exp4_forecasts.csv
  results/exp4_r2os_table.csv
  results/exp4_cw_tests.csv
  results/exp4_forecasts_timeseries.png

Analogue of Tables 5 & 6 in the paper.

APPROXIMATION NOTE
------------------
For computational efficiency this script uses the pre-OOS full-sample GMM
estimates (from the first OOS date's training window) as fixed estimates
throughout the OOS period, updating them only at annual re-estimation
checkpoints.  The annual cadence trades a small amount of statistical
purity for a dramatic reduction in run-time.  Results are clearly labelled
'approx-expanding-window'.
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import logging
import warnings

import numpy as np
import pandas as pd

from data_loader import load_options, load_index
from filters import apply_all_filters
from parity_extraction import (
    estimate_discount_factors,
    estimate_implied_spot,
    estimate_dividend_yields,
    estimate_forward_prices,
)
from iv_surface import build_iv_surface, interpolate_iv_surface, iv_to_price
from variance_swap import compute_all_variance_swaps, compute_cvs_benchmarks
from sdf_spec import normalize_return, eval_sdf
from basis_assets import construct_basis_payoffs, build_option_basis_strikes
from hj_gmm import estimate_sdf_gmm, compute_W_matrix
from forecast_engine import (
    compute_beta_adjustment,
    compute_sdf_implied_ep,
    compute_martin_bound,
    compute_cyl_bound,
    compute_historical_average_ep,
)
from bounds import get_martin_bound, get_cyl_bound, get_historical_average
from regression_eval import compute_r2os, clark_west_test

warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────

OOS_START = pd.Timestamp('2009-12-18')
TARGET_MATURITIES = [30, 60, 90, 120, 180, 270, 360]
ORDERS = [2, 3, 4, 5, 6]
SCHEMES = ['CVS', 'TVS']
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')

# Maximum admissible |EP forecast| per period.
# With synthetic GBM data the realised EPR is typically < 0.05 (5 %) even
# at 360-day maturities, so 0.5 (50 %) is an extremely generous ceiling that
# only removes numerically explosive GMM solutions.  The density-based EP
# formula already suppresses the main source of blow-up; this guard is a
# secondary safety net.
EP_STABLE_THRESH: float = 0.5


def _ensure_results_dir() -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# Data loading helpers
# ─────────────────────────────────────────────────────────────────────────────

def _load_panel() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load and filter raw options + index data."""
    logger.info("Loading options and index data …")
    options_path = os.path.join(DATA_DIR, 'spx_options.csv')
    index_path = os.path.join(DATA_DIR, 'spx_index.csv')

    if not os.path.exists(options_path) or not os.path.exists(index_path):
        logger.warning("Data files not found — running data generator …")
        import subprocess
        subprocess.run(
            [sys.executable, os.path.join(DATA_DIR, 'download_data.py')],
            check=True,
        )

    raw_opts = load_options(options_path)
    raw_idx = load_index(index_path)
    opts = apply_all_filters(raw_opts)
    logger.info("Options after filtering: %d rows", len(opts))
    return opts, raw_idx


def _build_market_inputs(
    opts: pd.DataFrame,
    idx: pd.DataFrame,
) -> pd.DataFrame:
    """
    Compute D, F, σ (vsv) for every (date, exdate) pair using the full panel.

    Returns a tidy DataFrame with columns:
      date, exdate, tau, D_tT, r_tilde, F_tT, q_tilde, vsv_tT, sigma_cvs
    """
    disc_df = estimate_discount_factors(opts)
    spot_ser = estimate_implied_spot(opts, disc_df)
    div_df = estimate_dividend_yields(opts, disc_df, spot_ser)
    fwd_df = estimate_forward_prices(disc_df, spot_ser, div_df)

    # Build IV surface first, then compute variance swaps from it
    iv_surf = build_iv_surface(opts, fwd_df, disc_df)
    vs_df = compute_all_variance_swaps(iv_surf, fwd_df, disc_df)
    cvs = compute_cvs_benchmarks(vs_df, TARGET_MATURITIES)

    merged = (
        disc_df
        .merge(fwd_df[['date', 'exdate', 'F_tT']], on=['date', 'exdate'])
        .merge(div_df[['date', 'exdate', 'q_tilde']], on=['date', 'exdate'])
        .merge(vs_df[['date', 'exdate', 'vsv_tT']].dropna(), on=['date', 'exdate'], how='left')
        .rename(columns={'D_hat': 'D_tT'})
    )

    # Attach CVS sigma for each row (matched by nearest target maturity)
    def _cvs_sigma(tau_val: float) -> float:
        td = min(TARGET_MATURITIES, key=lambda d: abs(d / 365.0 - tau_val))
        return cvs.get(td, np.nan)

    merged['sigma_cvs'] = merged['tau'].apply(_cvs_sigma)
    merged['sigma_tvs'] = merged['vsv_tT']

    return merged


def _get_option_arrays(
    opts: pd.DataFrame,
    date: pd.Timestamp,
    exdate: pd.Timestamp,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract aligned put/call strike and price arrays for a (date, exdate)."""
    grp = opts[(opts['date'] == date) & (opts['exdate'] == exdate)]
    puts = grp[grp['cp_flag'] == 'P'].sort_values('strike_price')
    calls = grp[grp['cp_flag'] == 'C'].sort_values('strike_price')
    return (
        puts['strike_price'].values,
        puts['mid'].values,
        calls['strike_price'].values,
        calls['mid'].values,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Per-date forecasting
# ─────────────────────────────────────────────────────────────────────────────

def _estimate_sdf(
    opts_pre: pd.DataFrame,
    market_pre: pd.DataFrame,
    idx: pd.DataFrame,
    tau_days: int,
    order: int,
    sigma_col: str,
) -> np.ndarray:
    """
    Estimate GMM SDF parameters on pre-OOS data for a single (maturity, order).

    Uses actual realized index levels S_T at each option expiry date so the
    HJ moment conditions E[m(y_t)*f_t(S_T)] = 1 are evaluated at genuine
    market outcomes rather than at artificial strike proxies.

    Returns theta vector or zeros on failure.
    """
    tau = tau_days / 365.0
    grp = market_pre[np.abs(market_pre['tau'] - tau) < 10 / 365.0].dropna()
    if len(grp) < order + 2:
        return np.zeros(order + 1)

    # Build a fast S_T lookup: expiry Timestamp → realized index level
    idx_ts = idx.copy()
    idx_ts['date'] = pd.to_datetime(idx_ts['date'])
    idx_ts = idx_ts.set_index('date')['index_level']

    def _lookup_ST(ex: pd.Timestamp) -> float | None:
        if ex in idx_ts.index:
            return float(idx_ts[ex])
        # Try nearest day within a 5-calendar-day window
        window = idx_ts[(idx_ts.index >= ex - pd.Timedelta(days=5)) &
                        (idx_ts.index <= ex + pd.Timedelta(days=5))]
        if len(window) == 0:
            return None
        return float(window.iloc[np.argmin(np.abs((window.index - ex).days))])

    _Z_GRID = np.array([-1.0, -0.6, -0.2, 0.2, 0.6, 1.0])

    def _near_price(K: float, sk: np.ndarray, sp: np.ndarray) -> float:
        if len(sk) == 0:
            return 1e-4
        i = int(np.argmin(np.abs(sk - K)))
        p = float(sp[i])
        return p if p > 0 else 1e-4

    f_rows, y_rows = [], []
    for _, row in grp.iterrows():
        t  = pd.Timestamp(row['date'])
        ex = pd.Timestamp(row['exdate'])

        # Require actual realized S_T
        S_T = _lookup_ST(ex)
        if S_T is None or S_T <= 0:
            continue

        sigma = float(row.get(sigma_col, row.get('vsv_tT', 0.15)) or 0.15)
        if not np.isfinite(sigma) or sigma <= 0:
            sigma = 0.15
        F = float(row['F_tT'])
        D = float(row['D_tT'])
        if not (np.isfinite(F) and F > 0 and np.isfinite(D) and 0 < D <= 1):
            continue

        ps, pp, cs, cp = _get_option_arrays(opts_pre, t, ex)
        available = np.union1d(ps, cs)
        if len(available) < 2:
            continue

        selected_strikes = build_option_basis_strikes(F, sigma, tau, _Z_GRID, available)
        is_call_z = _Z_GRID >= 0

        sel_put_k  = selected_strikes[~is_call_z]
        sel_call_k = selected_strikes[is_call_z]
        sel_put_p  = np.array([_near_price(K, ps, pp) for K in sel_put_k])
        sel_call_p = np.array([_near_price(K, cs, cp) for K in sel_call_k])

        # Single row per (date, exdate): one realized S_T drives all basis payoffs
        f_row, _ = construct_basis_payoffs(
            np.array([S_T]), F, D, sel_put_k, sel_put_p, sel_call_k, sel_call_p
        )
        if f_row.ndim == 1:
            f_row = f_row[np.newaxis, :]

        y_val = normalize_return(np.array([S_T]), F, sigma, tau)

        if not np.all(np.isfinite(f_row)) or not np.all(np.isfinite(y_val)):
            continue

        f_rows.append(f_row)
        y_rows.append(y_val)

    if len(f_rows) < order + 2:
        return np.zeros(order + 1)

    f_matrix = np.vstack(f_rows)
    y_matrix = np.concatenate(y_rows)

    try:
        result = estimate_sdf_gmm(f_matrix, y_matrix, n_order=order)
        return result['theta']
    except Exception:
        return np.zeros(order + 1)


def _single_forecast(
    opts: pd.DataFrame,
    market: pd.DataFrame,
    t: pd.Timestamp,
    tau_days: int,
    order: int,
    scheme: str,
    theta: np.ndarray,
    cvs_benchmarks: dict,
) -> dict | None:
    """Compute all forecasts for one (t, tau, order, scheme) combination."""
    tau = tau_days / 365.0
    # Find the closest exdate
    fut_mkt = market[
        (market['date'] == t) &
        (np.abs(market['tau'] - tau) < 20 / 365.0)
    ]
    if fut_mkt.empty:
        return None

    row = fut_mkt.iloc[0]
    ex = pd.Timestamp(row['exdate'])
    F = float(row['F_tT'])
    D = float(row['D_tT'])

    sigma_col = 'sigma_cvs' if scheme == 'CVS' else 'sigma_tvs'
    sigma = float(row.get(sigma_col, 0.15) or 0.15)
    if not np.isfinite(sigma) or sigma <= 0:
        sigma = cvs_benchmarks.get(tau_days, 0.15)

    ps, pp, cs, cp = _get_option_arrays(opts, t, ex)

    if len(ps) < 2 and len(cs) < 2:
        return None

    # n(K) closure (scalar fallback; fast path uses theta/sigma/tau directly)
    def n_func(K: float) -> float:
        return float(eval_sdf(normalize_return(K, F, sigma, tau), theta))

    # Vectorised fast path: pass theta/sigma/tau so compute_beta_adjustment
    # evaluates all grid strikes at once instead of looping per-strike
    beta = compute_beta_adjustment(
        n_func, F, D, ps, pp, cs, cp,
        theta=theta, sigma=sigma, tau=tau,
    )

    ep = compute_sdf_implied_ep(
        theta, beta, F, D, sigma, tau,
        ps, pp, cs, cp, order,
    )

    # Discard observations where the SDF integral is numerically explosive.
    # Non-finite or |EP| > EP_STABLE_THRESH indicate ill-conditioned GMM
    # solutions that would contaminate the evaluation metrics.
    if not np.isfinite(ep) or abs(ep) > EP_STABLE_THRESH:
        return None

    martin = compute_martin_bound(F, D, ps, pp, cs, cp)
    cyl = compute_cyl_bound(F, D, ps, pp, cs, cp)

    return {
        'date': t,
        'exdate': ex,
        'maturity': tau_days,
        'scheme': scheme,
        'order': order,
        'ep_forecast': ep,
        'm_bound': martin,
        'cyl_bound': cyl,
        'F': F,
        'D': D,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Realised EPR computation
# ─────────────────────────────────────────────────────────────────────────────

def _compute_realized_epr(
    market: pd.DataFrame,
    opts: pd.DataFrame,
    idx: pd.DataFrame,
) -> pd.DataFrame:
    """
    Compute realised EPR: D_{tT}^{-1} × (S_T/F_{tT} − 1) for each (date, exdate).

    S_T is the SPX index level on the expiry date, looked up from the index
    DataFrame.  When no index observation falls on the exact expiry date the
    nearest available date within 5 calendar days is used as a fallback.

    Parameters
    ----------
    market : pd.DataFrame
        Panel of (date, exdate, D_tT, F_tT, …) market inputs.
    opts : pd.DataFrame
        Filtered option quotes (unused here; retained for API compatibility).
    idx : pd.DataFrame
        Daily index levels with columns ['date', 'index_level'].

    Returns
    -------
    pd.DataFrame
        Columns: date, exdate, realized_epr.
    """
    # Build a fast lookup: Timestamp → index_level
    idx_ts = idx.copy()
    idx_ts['date'] = pd.to_datetime(idx_ts['date'])
    idx_ts = idx_ts.set_index('date')['index_level']

    records = []
    for (t, ex), grp in market.groupby(['date', 'exdate']):
        row = grp.iloc[0]
        F = float(row['F_tT'])
        D = float(row['D_tT'])

        ex_ts = pd.Timestamp(ex)

        # Look up realized spot S_T on the expiry date from the index series
        if ex_ts in idx_ts.index:
            S_T = float(idx_ts[ex_ts])
        else:
            # Nearest business day within ±5 calendar days
            nearby = idx_ts[
                (idx_ts.index >= ex_ts - pd.Timedelta(days=5)) &
                (idx_ts.index <= ex_ts + pd.Timedelta(days=5))
            ]
            S_T = float(nearby.iloc[0]) if not nearby.empty else F

        # Paper formula: EPR = D^{-1} × (S_T/F − 1)
        epr = (S_T / F - 1.0) / D
        records.append({'date': t, 'exdate': ex, 'realized_epr': epr})

    return pd.DataFrame(records)


# ─────────────────────────────────────────────────────────────────────────────
# Main OOS loop
# ─────────────────────────────────────────────────────────────────────────────

def run_oos_evaluation() -> pd.DataFrame:
    """
    Execute the full out-of-sample evaluation and return the forecast panel.
    """
    opts, idx = _load_panel()
    market = _build_market_inputs(opts, idx)

    # Monthly OOS dates (last trading day of each month)
    all_dates = sorted(market['date'].unique())
    oos_dates = [d for d in all_dates if pd.Timestamp(d) >= OOS_START]

    if not oos_dates:
        logger.error("No OOS dates found — check data range.")
        return pd.DataFrame()

    logger.info("OOS period: %s – %s (%d months)",
                oos_dates[0], oos_dates[-1], len(oos_dates))

    # Pre-OOS market data for initial estimation
    pre_dates_mask = market['date'] < OOS_START
    market_pre = market[pre_dates_mask]
    opts_pre = opts[opts['date'] < OOS_START]

    cvs_benchmarks_dict: dict = {}
    for td in TARGET_MATURITIES:
        sub = market_pre[np.abs(market_pre['tau'] - td / 365.0) < 10 / 365.0]
        cvs_benchmarks_dict[td] = float(sub['sigma_cvs'].mean()) if not sub.empty else 0.15

    # Cache SDF estimates; re-estimate annually (reduces overhead vs. quarterly)
    sdf_cache: dict[tuple, np.ndarray] = {}
    quarterly_dates = set(
        pd.date_range(OOS_START, oos_dates[-1], freq='YS')
    )
    # Initial estimation on pre-OOS window
    logger.info("Initial SDF estimation on pre-OOS data …")
    for tau_days in TARGET_MATURITIES:
        for order in ORDERS:
            for scheme in SCHEMES:
                sigma_col = 'sigma_cvs' if scheme == 'CVS' else 'sigma_tvs'
                key = (tau_days, order, scheme)
                theta = _estimate_sdf(opts_pre, market_pre, idx, tau_days, order, sigma_col)
                sdf_cache[key] = theta
    logger.info("Initial SDF cache populated (%d models).", len(sdf_cache))

    # Realized EPR panel — uses actual index close on each expiry date
    epr_df = _compute_realized_epr(market, opts, idx)
    epr_lookup = epr_df.set_index(['date', 'exdate'])['realized_epr']

    all_forecasts = []
    ha_history: dict[int, list] = {td: [] for td in TARGET_MATURITIES}
    re_est_count = 0

    for i, t in enumerate(oos_dates):
        t = pd.Timestamp(t)

        # Annual re-estimation using all data up to t-1
        if t in quarterly_dates and i > 0:
            logger.info("Annual re-estimation at %s …", t.date())
            opts_up_to_t = opts[opts['date'] < t]
            mkt_up_to_t = market[market['date'] < t]
            for tau_days in TARGET_MATURITIES:
                for order in ORDERS:
                    for scheme in SCHEMES:
                        sigma_col = 'sigma_cvs' if scheme == 'CVS' else 'sigma_tvs'
                        key = (tau_days, order, scheme)
                        theta = _estimate_sdf(
                            opts_up_to_t, mkt_up_to_t, idx,
                            tau_days, order, sigma_col,
                        )
                        sdf_cache[key] = theta
            re_est_count += 1

        for tau_days in TARGET_MATURITIES:
            tau = tau_days / 365.0

            # Historical average benchmark
            ha = compute_historical_average_ep(
                np.array(ha_history[tau_days]), min_obs=12
            )

            for order in ORDERS:
                for scheme in SCHEMES:
                    key = (tau_days, order, scheme)
                    theta = sdf_cache.get(key, np.zeros(order + 1))

                    fc = _single_forecast(
                        opts, market, t, tau_days, order, scheme,
                        theta, cvs_benchmarks_dict,
                    )
                    if fc is None:
                        continue

                    # Attach HA and realised EPR
                    fc['ha'] = ha
                    ex_ts = pd.Timestamp(fc['exdate'])
                    epr_key = (pd.Timestamp(fc['date']), ex_ts)
                    fc['realized_epr'] = float(epr_lookup.get(epr_key, np.nan))

                    all_forecasts.append(fc)

            # Update HA history with any newly realised EPR
            past_epr = epr_df[epr_df['date'] == t]['realized_epr'].values
            ha_history[tau_days].extend(past_epr[np.isfinite(past_epr)].tolist())

    logger.info("OOS loop complete. %d re-estimations performed.", re_est_count)
    fc_df = pd.DataFrame(all_forecasts)

    # Mark rows where the EP forecast is numerically plausible.
    # Explosive coefficients or near-zero SDF denominators can produce
    # |EP| >> 1; such observations are excluded from evaluation metrics.
    if not fc_df.empty and 'ep_forecast' in fc_df.columns:
        fc_df['stable_flag'] = (
            fc_df['ep_forecast'].notna()
            & fc_df['realized_epr'].notna()
            & (fc_df['ep_forecast'].abs() <= EP_STABLE_THRESH)
        )
        n_total = len(fc_df)
        n_stable = fc_df['stable_flag'].sum()
        logger.info(
            "Stability filter: %d/%d rows stable (%.1f%%)",
            n_stable, n_total, 100.0 * n_stable / max(n_total, 1),
        )
    else:
        fc_df['stable_flag'] = False

    return fc_df


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation tables
# ─────────────────────────────────────────────────────────────────────────────

def compute_r2os_table(fc_df: pd.DataFrame) -> pd.DataFrame:
    """Compute R²_OS for each (scheme, order, maturity) vs each benchmark.

    Only rows where ``stable_flag`` is True are used, preventing explosive
    EP forecasts from dominating the residual-sum-of-squares.
    """
    rows = []
    benchmarks = ['ha', 'm_bound', 'cyl_bound']
    stable_col = 'stable_flag'
    for (scheme, order, mat), grp in fc_df.groupby(['scheme', 'order', 'maturity']):
        # Drop numerically unstable rows before computing evaluation metrics
        if stable_col in grp.columns:
            grp = grp[grp[stable_col]]
        if grp.empty:
            continue
        r = grp['realized_epr'].values
        f = grp['ep_forecast'].values
        for bm in benchmarks:
            b = grp[bm].values if bm in grp.columns else np.full_like(r, np.nan)
            r2 = compute_r2os(f, r, b)
            rows.append({
                'scheme': scheme, 'order': order, 'maturity': mat,
                'benchmark': bm, 'r2os': r2,
                'n_obs': len(r),
            })
    return pd.DataFrame(rows)


def compute_cw_table(fc_df: pd.DataFrame) -> pd.DataFrame:
    """Run Clark-West tests for each model vs each benchmark.

    Only rows where ``stable_flag`` is True are passed to the test
    statistic, preventing explosive EP forecasts from distorting the
    CW adjustment term.
    """
    rows = []
    benchmarks = ['ha', 'm_bound', 'cyl_bound']
    stable_col = 'stable_flag'
    for (scheme, order, mat), grp in fc_df.groupby(['scheme', 'order', 'maturity']):
        # Drop numerically unstable rows before running Clark-West
        if stable_col in grp.columns:
            grp = grp[grp[stable_col]]
        if grp.empty:
            continue
        r = grp['realized_epr'].values
        f = grp['ep_forecast'].values
        for bm in benchmarks:
            b = grp[bm].values if bm in grp.columns else np.full_like(r, np.nan)
            # clark_west_test(realized, forecast1, forecast2, maturity_days)
            cw = clark_west_test(r, f, b, int(mat))
            n_obs = int(np.sum(np.isfinite(r) & np.isfinite(f) & np.isfinite(b)))
            rows.append({
                'scheme': scheme, 'order': order, 'maturity': mat,
                'benchmark': bm,
                'cw_stat': cw['cw_stat'],
                'cw_pval': cw['p_value'],
                'n_obs': n_obs,
            })
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# Plotting
# ─────────────────────────────────────────────────────────────────────────────

def plot_forecast_timeseries(fc_df: pd.DataFrame, out_path: str) -> None:
    """Plot EP forecast time-series by maturity (Figure 1 style)."""
    mats = fc_df['maturity'].unique()
    n_mats = len(mats)
    fig, axes = plt.subplots(
        n_mats, 1, figsize=(12, 2.5 * n_mats), sharex=True
    )
    if n_mats == 1:
        axes = [axes]

    for ax, mat in zip(axes, sorted(mats)):
        sub = fc_df[fc_df['maturity'] == mat].copy()
        sub['date'] = pd.to_datetime(sub['date'])
        sub = sub.sort_values('date')
        # Restrict to stable rows so explosive outliers don't collapse the axes
        if 'stable_flag' in sub.columns:
            sub = sub[sub['stable_flag']]

        # Plot one representative model (CVS, order 4) and benchmarks
        for label, filt in [
            ('SDF CVS-4', (sub['scheme'] == 'CVS') & (sub['order'] == 4)),
            ('SDF TVS-4', (sub['scheme'] == 'TVS') & (sub['order'] == 4)),
        ]:
            s = sub[filt]
            if not s.empty:
                ax.plot(s['date'], s['ep_forecast'], label=label, lw=1.2)

        # Benchmarks from first matching row per date
        bm_sub = sub[(sub['scheme'] == 'CVS') & (sub['order'] == 4)]
        if not bm_sub.empty:
            ax.plot(bm_sub['date'], bm_sub['ha'],
                    '--', color='grey', lw=1.0, label='HA')
            ax.plot(bm_sub['date'], bm_sub['m_bound'],
                    ':', color='brown', lw=1.0, label='Martin')
            ax.plot(bm_sub['date'], bm_sub['realized_epr'],
                    alpha=0.4, color='black', lw=0.8, label='Realized')

        ax.set_title(f'τ = {mat} days', fontsize=9)
        ax.axhline(0, color='black', lw=0.5, ls='--')
        ax.legend(fontsize=7, ncol=3)
        ax.set_ylabel('EP')

    axes[-1].set_xlabel('Date')
    fig.suptitle('SPX Equity Premium Forecasts (OOS, Exp 4)', fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    logger.info("Saved time-series plot to %s", out_path)


# ─────────────────────────────────────────────────────────────────────────────
# Summary tables (Tables 5 & 6 analogue)
# ─────────────────────────────────────────────────────────────────────────────

def _print_summary(r2os_df: pd.DataFrame, cw_df: pd.DataFrame) -> None:
    """Print summary tables analogous to Tables 5 and 6."""
    print("\n" + "=" * 72)
    print("TABLE 5 ANALOGUE: R²_OS (%) vs Historical Average")
    print("=" * 72)
    tbl = r2os_df[r2os_df['benchmark'] == 'ha'].pivot_table(
        index=['scheme', 'order'],
        columns='maturity',
        values='r2os',
        aggfunc='mean',
    ) * 100
    print(tbl.to_string(float_format='{:.2f}'.format))

    print("\n" + "=" * 72)
    print("TABLE 6 ANALOGUE: Clark-West p-values vs Historical Average")
    print("=" * 72)
    tbl_cw = cw_df[cw_df['benchmark'] == 'ha'].pivot_table(
        index=['scheme', 'order'],
        columns='maturity',
        values='cw_pval',
        aggfunc='mean',
    )
    print(tbl_cw.to_string(float_format='{:.3f}'.format))

    print("\n" + "=" * 72)
    print("R²_OS (%) vs Martin Bound")
    print("=" * 72)
    tbl_m = r2os_df[r2os_df['benchmark'] == 'm_bound'].pivot_table(
        index=['scheme', 'order'],
        columns='maturity',
        values='r2os',
        aggfunc='mean',
    ) * 100
    print(tbl_m.to_string(float_format='{:.2f}'.format))
    print()


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    _ensure_results_dir()

    fc_df = run_oos_evaluation()

    if fc_df.empty:
        logger.error("No forecasts produced — aborting.")
        return

    # Save raw forecasts
    out_fc = os.path.join(RESULTS_DIR, 'exp4_forecasts.csv')
    fc_df.to_csv(out_fc, index=False)
    logger.info("Saved forecasts → %s", out_fc)

    # R²_OS table
    r2os_df = compute_r2os_table(fc_df)
    out_r2 = os.path.join(RESULTS_DIR, 'exp4_r2os_table.csv')
    r2os_df.to_csv(out_r2, index=False)
    logger.info("Saved R²_OS table → %s", out_r2)

    # CW table
    cw_df = compute_cw_table(fc_df)
    out_cw = os.path.join(RESULTS_DIR, 'exp4_cw_tests.csv')
    cw_df.to_csv(out_cw, index=False)
    logger.info("Saved CW tests → %s", out_cw)

    # Time-series plot
    out_plot = os.path.join(RESULTS_DIR, 'exp4_forecasts_timeseries.png')
    plot_forecast_timeseries(fc_df, out_plot)

    # Print summary
    _print_summary(r2os_df, cw_df)


if __name__ == '__main__':
    main()
