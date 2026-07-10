"""
Experiment 1: Full SPX options pipeline.

Steps
-----
1.  Load SPX options and index data.
2.  Apply all data-quality filters.
3.  Extract discount factors, risk-free rates, implied spot, dividend yields,
    and forward prices via put-call parity.
4.  Build the implied volatility surface.
5.  Compute model-free variance-swap rates V_{tT} and vsv = sqrt(V_{tT}).
6.  Compute CVS benchmarks (pre-2009-12-18 averages).
7.  Interpolate all outputs to target maturities [30, 60, 90, 120, 180, 270, 360].
8.  Save all results to results/.
9.  Run diagnostics and save plots to results/.
10. Print summary statistics.

Run from repository root:
    python exp/run_exp1.py
"""

import sys
import os

# Allow importing from src/
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import logging
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

from data_loader import load_spx_options, load_spx_index, merge_options_index
from filters import apply_all_filters
from parity_extraction import (
    estimate_discount_factors,
    estimate_implied_spot,
    estimate_dividend_yields,
    estimate_forward_prices,
    interpolate_to_target_maturities,
)
from iv_surface import build_iv_surface
from variance_swap import compute_all_variance_swaps, compute_cvs_benchmarks
from diagnostics import generate_diagnostics_report

# ─── logging ─────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("run_exp1")

# ─── paths ───────────────────────────────────────────────────────────────────
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

TARGET_DAYS = [30, 60, 90, 120, 180, 270, 360]


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _save(df, name: str) -> None:
    path = os.path.join(RESULTS_DIR, name)
    df.to_csv(path, index=False)
    logger.info("Saved %s  (%d rows)", name, len(df))


def _print_section(title: str) -> None:
    bar = "─" * 60
    print(f"\n{bar}\n  {title}\n{bar}")


# ─────────────────────────────────────────────────────────────────────────────
# Pipeline
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    # ── Step 1: Load data ──────────────────────────────────────────────────
    _print_section("Step 1: Load data")
    opts_path = os.path.join(DATA_DIR, "spx_options.csv")
    idx_path = os.path.join(DATA_DIR, "spx_index.csv")

    if not os.path.exists(opts_path):
        logger.error(
            "Options file not found: %s\n"
            "Run  python data/download_data.py  first.", opts_path
        )
        sys.exit(1)

    options_df = load_spx_options(opts_path)
    index_df = load_spx_index(idx_path)
    merged_df = merge_options_index(options_df, index_df)
    print(f"  Loaded {len(merged_df):,} option rows, "
          f"{merged_df['date'].nunique()} unique dates.")

    # ── Step 2: Apply filters ──────────────────────────────────────────────
    _print_section("Step 2: Apply data-quality filters")
    filtered_df = apply_all_filters(merged_df)
    print(f"  After filters: {len(filtered_df):,} rows, "
          f"{filtered_df['date'].nunique()} unique dates.")

    # ── Step 3: Parity extraction ──────────────────────────────────────────
    _print_section("Step 3: Put-call parity extraction")

    logger.info("Estimating discount factors …")
    discount_df = estimate_discount_factors(filtered_df)
    print(f"  Discount factors: {len(discount_df):,} (date, exdate) pairs.")

    logger.info("Estimating implied spot …")
    spot_series = estimate_implied_spot(filtered_df, discount_df)
    print(f"  Implied spot: {len(spot_series)} dates.")

    logger.info("Estimating dividend yields …")
    div_df = estimate_dividend_yields(filtered_df, discount_df, spot_series)
    print(f"  Dividend yields: {len(div_df):,} (date, exdate) pairs.")

    logger.info("Estimating forward prices …")
    forward_df = estimate_forward_prices(discount_df, spot_series, div_df)
    print(f"  Forward prices: {len(forward_df):,} (date, exdate) pairs.")

    # ── Step 4: IV surface ──────────────────────────────────────────────────
    _print_section("Step 4: Build IV surface")
    iv_surface_df = build_iv_surface(filtered_df, forward_df, discount_df)
    print(f"  IV surface: {len(iv_surface_df):,} (date, exdate, strike) rows.")

    # ── Step 5: Variance swaps ──────────────────────────────────────────────
    _print_section("Step 5: Compute variance-swap rates")
    vs_df = compute_all_variance_swaps(iv_surface_df, forward_df, discount_df)
    print(f"  Variance swaps: {len(vs_df):,} rows.")
    print(f"  vsv_tT  mean={vs_df['vsv_tT'].mean():.4f}  "
          f"std={vs_df['vsv_tT'].std():.4f}")

    # ── Step 6: CVS benchmarks ─────────────────────────────────────────────
    _print_section("Step 6: Compute CVS benchmarks")
    cvs = compute_cvs_benchmarks(vs_df, TARGET_DAYS, cutoff_date="2009-12-18")
    print("  CVS benchmarks σ̃*_τ:")
    for td, val in cvs.items():
        print(f"    τ={td:3d} days → σ̃* = {val:.4f}")

    # ── Step 7: Interpolate to target maturities ───────────────────────────
    _print_section("Step 7: Interpolate to target maturities")

    d_interp = interpolate_to_target_maturities(discount_df, TARGET_DAYS, "D_hat")
    r_interp = interpolate_to_target_maturities(discount_df, TARGET_DAYS, "r_tilde")
    q_interp = interpolate_to_target_maturities(div_df, TARGET_DAYS, "q_tilde")
    f_interp = interpolate_to_target_maturities(forward_df, TARGET_DAYS, "F_tT")
    v_interp = interpolate_to_target_maturities(vs_df, TARGET_DAYS, "vsv_tT")

    spot_df = spot_series.reset_index()
    spot_df.columns = ["date", "S_tilde"]

    print(f"  Interpolated shapes: "
          f"D={len(d_interp)}, r={len(r_interp)}, "
          f"q={len(q_interp)}, F={len(f_interp)}, vsv={len(v_interp)}")

    # ── Step 8: Save results ───────────────────────────────────────────────
    _print_section("Step 8: Save results")
    _save(discount_df.merge(d_interp, on="date", how="left", suffixes=("", "_interp")),
          "exp1_discount_factors.csv")
    _save(r_interp.rename(columns={"r_tilde": "r_tilde_interp"}).merge(
            discount_df[["date", "exdate", "tau", "r_tilde"]].drop_duplicates(),
            on="date", how="left"),
          "exp1_rates.csv")
    _save(spot_df, "exp1_spot.csv")
    _save(div_df, "exp1_dividends.csv")
    _save(forward_df, "exp1_forwards.csv")
    _save(vs_df, "exp1_variance_swaps.csv")

    # CVS benchmarks as CSV
    cvs_df = pd.DataFrame(
        [{"target_days": k, "sigma_tilde_star": v} for k, v in cvs.items()]
    )
    _save(cvs_df, "exp1_cvs_benchmarks.csv")

    # ── Step 9: Diagnostics ────────────────────────────────────────────────
    _print_section("Step 9: Run diagnostics")
    generate_diagnostics_report(
        discount_df=discount_df,
        div_df=div_df,
        forward_df=forward_df,
        vs_df=vs_df,
        spot_series=spot_series,
        output_dir=RESULTS_DIR,
    )

    # ── Step 10: Print summary statistics ─────────────────────────────────
    _print_section("Step 10: Summary statistics")
    print("\n  Discount factors (D_hat):")
    print(discount_df["D_hat"].describe().round(6).to_string())
    print("\n  Risk-free rates (r_tilde):")
    print(discount_df["r_tilde"].describe().round(6).to_string())
    print("\n  Implied spot (S_tilde):")
    print(spot_series.describe().round(2).to_string())
    print("\n  Dividend yields (q_tilde):")
    print(div_df["q_tilde"].describe().round(6).to_string())
    print("\n  Forward prices (F_tT):")
    print(forward_df["F_tT"].describe().round(2).to_string())
    print("\n  Variance-swap vol (vsv_tT):")
    print(vs_df["vsv_tT"].describe().round(4).to_string())
    print(f"\n  Results directory: {RESULTS_DIR}/")


if __name__ == "__main__":
    main()
