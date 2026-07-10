"""
Experiment 5: Regression-based evaluation of equity-premium forecasts.

Runs Mincer–Zarnowitz rational-expectations regressions for each forecast
type and maturity, computes Campbell–Thompson out-of-sample R², and
performs Clark–West tests.  Analogous to Table 7 in the research paper.

If results/exp4_forecasts.csv is present it is used; otherwise a synthetic
panel is generated for illustration.
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import numpy as np
import pandas as pd

from regression_eval import (
    run_rational_expectations_regression,
    run_pooled_regression,
    compute_campbell_thompson_r2,
    clark_west_test,
    format_regression_table,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
MATURITIES: list[int] = [30, 60, 90, 120, 180, 270, 360]
FORECAST_COLS: list[str] = ['tvs_ep', 'cvs_ep', 'martin_bound', 'cyl_bound']
BENCHMARK_COL: str = 'ha_ep'
REALIZED_COL: str = 'realized_epr'


# ---------------------------------------------------------------------------
# Synthetic panel (fallback when exp4_forecasts.csv is absent)
# ---------------------------------------------------------------------------

def _create_synthetic_panel(
    maturities: list[int],
    n_periods: int = 120,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Create a synthetic forecast panel for testing when real data is absent.

    Generates an AR(1) latent equity-premium process for each maturity and
    constructs five forecast columns with realistic noise and bias profiles.

    Parameters
    ----------
    maturities : list of int
        List of option maturities in calendar days.
    n_periods : int
        Number of monthly periods (rows per maturity).
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    pd.DataFrame
        Columns: date, maturity, tvs_ep, cvs_ep, martin_bound, cyl_bound,
        ha_ep, realized_epr.
    """
    rng = np.random.default_rng(seed=seed)
    dates = pd.date_range('2000-01-31', periods=n_periods, freq='ME')

    records: list[dict] = []

    for mat in maturities:
        tau = mat / 365.0

        # Latent true equity premium: AR(1) with unconditional mean 6% p.a.
        mu_ep = 0.06 * tau
        ar_coef = 0.82
        ep_vol = 0.025 * np.sqrt(tau)

        ep_true = np.zeros(n_periods)
        ep_true[0] = mu_ep
        for t in range(1, n_periods):
            ep_true[t] = (
                (1.0 - ar_coef) * mu_ep
                + ar_coef * ep_true[t - 1]
                + ep_vol * rng.standard_normal()
            )

        # Forecast noise scale
        noise_scale = 0.007 * np.sqrt(tau)

        # TVS order-4: close to true EP, small noise
        tvs_ep = ep_true + noise_scale * rng.standard_normal(n_periods)

        # CVS order-4: slightly noisier, tiny positive intercept
        cvs_ep = (
            ep_true
            + 1.1 * noise_scale * rng.standard_normal(n_periods)
            + 0.0015 * tau
        )

        # Martin lower bound: upward biased (multiplier > 1, positive intercept)
        martin_bound = (
            1.12 * ep_true
            + 0.003 * tau
            + 1.4 * noise_scale * rng.standard_normal(n_periods)
        )

        # CYL bound: moderate upward bias
        cyl_bound = (
            1.07 * ep_true
            + 0.002 * tau
            + 1.3 * noise_scale * rng.standard_normal(n_periods)
        )

        # Historical-average benchmark: expanding window mean of realised returns
        # (proxy: use a slowly-changing mean of ep_true)
        ha_ep = np.zeros(n_periods)
        for t in range(n_periods):
            win_start = max(0, t - 48)
            ha_ep[t] = float(ep_true[win_start : t + 1].mean())

        # Realised EPR: true EP + large i.i.d. noise (20% annual vol)
        realised_vol = 0.20 * np.sqrt(tau)
        realized_epr = ep_true + realised_vol * rng.standard_normal(n_periods)

        for i, d in enumerate(dates):
            records.append({
                'date': d,
                'maturity': mat,
                'tvs_ep': float(tvs_ep[i]),
                'cvs_ep': float(cvs_ep[i]),
                'martin_bound': float(martin_bound[i]),
                'cyl_bound': float(cyl_bound[i]),
                'ha_ep': float(ha_ep[i]),
                REALIZED_COL: float(realized_epr[i]),
            })

    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Panel reshape helper
# ---------------------------------------------------------------------------

def _reshape_exp4_panel(long_df: pd.DataFrame) -> pd.DataFrame:
    """Convert exp4 long-format forecasts to the wide format expected by exp5.

    exp4 stores: date, exdate, maturity, scheme, order, ep_forecast,
                 m_bound, cyl_bound, F, D, ha, realized_epr, stable_flag

    exp5 expects: date, maturity, tvs_ep, cvs_ep, martin_bound, cyl_bound,
                  ha_ep, realized_epr

    Strategy
    --------
    1. Keep only stable, non-NaN rows.
    2. For each (scheme, maturity) pair, select the preferred order (4); if
       order 4 is absent for that specific pair, fall back to the next lower
       available order, then next higher.  This per-maturity selection prevents
       a missing order-4 cell from wiping out an entire maturity column.
    3. Take benchmark columns (m_bound, cyl_bound, ha, realized_epr) once per
       (date, maturity) — they are identical across scheme/order rows.
    4. Join on (date, maturity).
    """
    PREFERRED_ORDER = 4
    ORDER_PREFERENCE = [4, 3, 5, 2, 6]   # fallback sequence

    df = long_df.copy()
    df['date'] = pd.to_datetime(df['date'])
    stable = df[df['stable_flag'].fillna(True).astype(bool)].copy()

    def _best_order_rows(scheme_upper: str) -> pd.DataFrame:
        """Return best-order ep_forecast rows for a given scheme.

        For each maturity, prefer PREFERRED_ORDER; fall back along
        ORDER_PREFERENCE to any order that has at least MIN_OBS observations.
        """
        MIN_OBS = 20
        sub = stable[stable['scheme'].str.upper() == scheme_upper]
        if sub.empty:
            return pd.DataFrame(columns=['date', 'maturity', 'ep_forecast'])
        parts = []
        for mat in sub['maturity'].unique():
            mat_rows = sub[sub['maturity'] == mat]
            chosen_order = None
            for o in ORDER_PREFERENCE:
                candidates = mat_rows[mat_rows['order'] == o]
                if len(candidates) >= MIN_OBS:
                    chosen_order = o
                    break
            if chosen_order is None:
                continue
            selected = mat_rows[mat_rows['order'] == chosen_order]
            parts.append(selected[['date', 'maturity', 'ep_forecast']])
        if not parts:
            return pd.DataFrame(columns=['date', 'maturity', 'ep_forecast'])
        return pd.concat(parts, ignore_index=True).drop_duplicates(['date', 'maturity'])

    tvs_wide = _best_order_rows('TVS').rename(columns={'ep_forecast': 'tvs_ep'})
    cvs_wide = _best_order_rows('CVS').rename(columns={'ep_forecast': 'cvs_ep'})

    # ── Benchmark columns (take first row per date-maturity) ──────────────
    bench_cols = [c for c in ['m_bound', 'cyl_bound', 'ha', 'realized_epr']
                  if c in df.columns]
    bench = (
        df[['date', 'maturity'] + bench_cols]
        .drop_duplicates(['date', 'maturity'])
        .rename(columns={'m_bound': 'martin_bound', 'ha': 'ha_ep'})
    )

    # ── Merge all pieces ──────────────────────────────────────────────────
    wide = bench.merge(tvs_wide, on=['date', 'maturity'], how='left')
    wide = wide.merge(cvs_wide, on=['date', 'maturity'], how='left')

    # Drop rows where neither SDF forecast is available
    ep_cols = [c for c in ['tvs_ep', 'cvs_ep'] if c in wide.columns]
    wide = wide.dropna(subset=ep_cols, how='all').reset_index(drop=True)

    # Ensure martin_bound / ha_ep exist even if renamed columns were absent
    for col, src in [('martin_bound', 'm_bound'), ('ha_ep', 'ha')]:
        if col not in wide.columns and src in wide.columns:
            wide[col] = wide[src]

    # Fill still-missing ha_ep from a rolling expanding mean of realized_epr
    if 'ha_ep' not in wide.columns:
        wide['ha_ep'] = np.nan
    if wide['ha_ep'].isna().all() and 'realized_epr' in wide.columns:
        wide = wide.sort_values(['maturity', 'date'])
        wide['ha_ep'] = (
            wide.groupby('maturity')['realized_epr']
            .transform(lambda x: x.expanding().mean().shift(1))
        )

    return wide


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    """Run experiment 5: regression-based forecast evaluation."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.join(script_dir, '..', 'results')
    os.makedirs(results_dir, exist_ok=True)

    # ── Load or generate forecast panel ───────────────────────────────────
    exp4_path = os.path.join(results_dir, 'exp4_forecasts.csv')
    if os.path.isfile(exp4_path):
        panel = pd.read_csv(exp4_path, parse_dates=['date'])
        print(f'Loaded {exp4_path}  ({len(panel):,} rows)')
    else:
        print('exp4_forecasts.csv not found — generating synthetic panel.')
        panel = _create_synthetic_panel(MATURITIES)
        print(f'Synthetic panel generated: {len(panel):,} rows')

    # ── Reshape long-format exp4 output → wide format expected by exp5 ──────
    # exp4 stores one row per (date, maturity, scheme, order); exp5 expects
    # one row per (date, maturity) with separate columns for each forecast type.
    if 'scheme' in panel.columns and 'order' in panel.columns:
        print('Detected long-format exp4 panel — reshaping to wide format …')
        panel = _reshape_exp4_panel(panel)
        print(f'Reshaped panel: {len(panel):,} rows, columns: {panel.columns.tolist()}')

    # Validate columns
    required_cols = FORECAST_COLS + [BENCHMARK_COL, REALIZED_COL, 'maturity']
    missing = [c for c in required_cols if c not in panel.columns]
    if missing:
        raise ValueError(f'Missing columns in forecast panel: {missing}')

    # ── Per-maturity regressions and R²_OS ────────────────────────────────
    reg_records: list[dict] = []
    r2os_records: list[dict] = []
    cw_records: list[dict] = []

    # Containers for pooled regression inputs (per forecast type)
    pool_realized: dict[str, dict[int, np.ndarray]] = {fc: {} for fc in FORECAST_COLS}
    pool_forecast: dict[str, dict[int, np.ndarray]] = {fc: {} for fc in FORECAST_COLS}

    print()
    print('=' * 68)
    print('Per-maturity regressions')
    print('=' * 68)

    for mat in MATURITIES:
        sub = panel[panel['maturity'] == mat].copy()
        if len(sub) < 10:
            print(f'  maturity={mat}d: too few observations ({len(sub)}), skipping.')
            continue

        realized = sub[REALIZED_COL].values
        benchmark = sub[BENCHMARK_COL].values

        print(f'\n  maturity = {mat} days  (n = {len(sub)})')

        for fc in FORECAST_COLS:
            forecast = sub[fc].values

            # Rational-expectations regression
            reg = run_rational_expectations_regression(realized, forecast, mat)
            reg.update({'maturity': mat, 'forecast_type': fc})
            reg_records.append(reg)

            # Campbell–Thompson R²_OS
            r2os = compute_campbell_thompson_r2(realized, forecast, benchmark)
            r2os_records.append({
                'maturity': mat,
                'forecast_type': fc,
                'r2_os': r2os,
                'n_obs': len(realized),
            })

            # Clark–West tests
            # Model vs HA benchmark
            cw_ha = clark_west_test(realized, forecast, benchmark, mat)
            cw_records.append({
                'maturity': mat,
                'forecast1': fc,
                'forecast2': BENCHMARK_COL,
                'cw_stat': cw_ha['cw_stat'],
                'p_value': cw_ha['p_value'],
            })

            print(
                f'    {fc:<16} α={reg["alpha"]:+.4f}  β={reg["beta"]:.4f}  '
                f'p(β=1)={reg["p_beta_one"]:.3f}  R²={reg["r_squared"]:.3f}  '
                f'R²_OS={r2os:.3f}  CW={cw_ha["cw_stat"]:.2f}'
            )

            # Accumulate for pooled regression
            pool_realized[fc][mat] = realized
            pool_forecast[fc][mat] = forecast

        # Additional CW: TVS vs Martin bound
        if 'tvs_ep' in FORECAST_COLS and 'martin_bound' in FORECAST_COLS:
            tvs = sub['tvs_ep'].values
            mbound = sub['martin_bound'].values
            cw_tvs_m = clark_west_test(realized, tvs, mbound, mat)
            cw_records.append({
                'maturity': mat,
                'forecast1': 'tvs_ep',
                'forecast2': 'martin_bound',
                'cw_stat': cw_tvs_m['cw_stat'],
                'p_value': cw_tvs_m['p_value'],
            })

        # Additional CW: CVS vs HA
        if 'cvs_ep' in FORECAST_COLS:
            cvs = sub['cvs_ep'].values
            cw_cvs = clark_west_test(realized, cvs, benchmark, mat)
            cw_records.append({
                'maturity': mat,
                'forecast1': 'cvs_ep',
                'forecast2': BENCHMARK_COL,
                'cw_stat': cw_cvs['cw_stat'],
                'p_value': cw_cvs['p_value'],
            })

    # ── Pooled regressions ────────────────────────────────────────────────
    print()
    print('=' * 68)
    print('Pooled regressions')
    print('=' * 68)

    pooled_records: list[dict] = []
    for fc in FORECAST_COLS:
        if not pool_realized[fc]:
            continue
        pooled = run_pooled_regression(pool_realized[fc], pool_forecast[fc])
        pooled.update({'forecast_type': fc, 'maturity': 'pooled'})
        pooled_records.append(pooled)
        print(
            f'  {fc:<16} α={pooled["alpha"]:+.4f}  β={pooled["beta"]:.4f}  '
            f'p(β=1)={pooled["p_beta_one"]:.3f}  R²={pooled["r_squared"]:.3f}  '
            f'n_mat={pooled["n_maturities"]}'
        )

    # ── Save regression table ─────────────────────────────────────────────
    all_reg = reg_records + pooled_records
    reg_table_path = os.path.join(results_dir, 'exp5_regression_table.csv')
    reg_df = format_regression_table(all_reg, reg_table_path)
    print(f'\nSaved {reg_table_path}  ({len(reg_df)} rows)')

    # ── Save R²_OS table ──────────────────────────────────────────────────
    r2os_df = pd.DataFrame(r2os_records, columns=['maturity', 'forecast_type', 'r2_os', 'n_obs'])
    r2os_df['r2_os'] = r2os_df['r2_os'].round(4)
    r2os_path = os.path.join(results_dir, 'exp5_r2os_table.csv')
    r2os_df.to_csv(r2os_path, index=False)
    print(f'Saved {r2os_path}  ({len(r2os_df)} rows)')

    # ── Print summary table ────────────────────────────────────────────────
    print()
    print('=' * 68)
    print('R²_OS Summary (model vs HA benchmark)')
    print('=' * 68)
    r2os_pivot = r2os_df.pivot(index='maturity', columns='forecast_type', values='r2_os')
    print(r2os_pivot.to_string())

    # ── Bar chart: R²_OS by maturity and forecast type ────────────────────
    fig, ax = plt.subplots(figsize=(11, 6))
    n_fc = len(FORECAST_COLS)
    bar_width = 0.18
    x_pos = np.arange(len(MATURITIES))
    offsets = np.linspace(-(n_fc - 1) / 2, (n_fc - 1) / 2, n_fc) * bar_width
    bar_colors = ['steelblue', 'firebrick', 'darkorange', 'darkgreen']

    for j, fc in enumerate(FORECAST_COLS):
        fc_data = r2os_df[r2os_df['forecast_type'] == fc].set_index('maturity')
        vals = [fc_data.loc[m, 'r2_os'] if m in fc_data.index else np.nan for m in MATURITIES]
        bars = ax.bar(
            x_pos + offsets[j],
            vals,
            width=bar_width * 0.9,
            label=fc,
            color=bar_colors[j % len(bar_colors)],
            alpha=0.85,
            edgecolor='white',
            linewidth=0.5,
        )

    ax.axhline(y=0.0, color='black', linewidth=0.8, linestyle='--')
    ax.set_xticks(x_pos)
    ax.set_xticklabels([f'{m}d' for m in MATURITIES], fontsize=10)
    ax.set_xlabel('Maturity', fontsize=11)
    ax.set_ylabel('Out-of-Sample R² (vs HA)', fontsize=11)
    ax.set_title('Campbell–Thompson R²_OS by Maturity and Forecast Type', fontsize=12)
    ax.legend(fontsize=9, loc='upper right')
    ax.grid(True, axis='y', alpha=0.3)
    plt.tight_layout()
    chart_path = os.path.join(results_dir, 'exp5_r2os_chart.png')
    plt.savefig(chart_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'\nSaved {chart_path}')

    # Also save Clark-West results
    cw_df = pd.DataFrame(cw_records)
    cw_df['cw_stat'] = cw_df['cw_stat'].round(3)
    cw_df['p_value'] = cw_df['p_value'].round(4)
    cw_path = os.path.join(results_dir, 'exp5_cw_tests.csv')
    cw_df.to_csv(cw_path, index=False)
    print(f'Saved {cw_path}  ({len(cw_df)} rows)')

    print()
    print('Experiment 5 complete.')


if __name__ == '__main__':
    main()
