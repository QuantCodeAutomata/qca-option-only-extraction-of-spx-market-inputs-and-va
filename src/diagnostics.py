"""
Quality-control and diagnostic utilities for the SPX options pipeline.

Validates extracted market quantities, plots term structures, and generates
a comprehensive diagnostics report including summary statistics.
"""

import logging
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Validation helpers
# ─────────────────────────────────────────────────────────────────────────────

def validate_discount_factors(discount_df: pd.DataFrame) -> pd.DataFrame:
    """Flag discount-factor estimates outside the valid range (0, 1].

    Parameters
    ----------
    discount_df : pd.DataFrame
        Output of :func:`~parity_extraction.estimate_discount_factors`.

    Returns
    -------
    pd.DataFrame
        Copy of *discount_df* with an added boolean column ``flag_D``
        that is ``True`` when ``D_hat`` is outside (0, 1].
    """
    df = discount_df.copy()
    df["flag_D"] = ~df["D_hat"].between(0, 1, inclusive="right")
    n_bad = df["flag_D"].sum()
    if n_bad:
        logger.warning("validate_discount_factors: %d flagged rows.", n_bad)
    else:
        logger.info("validate_discount_factors: all D_hat values in (0, 1].")
    return df


def validate_dividend_yields(div_df: pd.DataFrame) -> pd.DataFrame:
    """Flag implied dividend yields that are negative.

    Parameters
    ----------
    div_df : pd.DataFrame
        Output of :func:`~parity_extraction.estimate_dividend_yields`.

    Returns
    -------
    pd.DataFrame
        Copy of *div_df* with an added boolean column ``flag_q``
        that is ``True`` when ``q_tilde`` < 0.
    """
    df = div_df.copy()
    df["flag_q"] = df["q_tilde"] < 0
    n_bad = df["flag_q"].sum()
    if n_bad:
        logger.warning("validate_dividend_yields: %d negative q_tilde rows.", n_bad)
    else:
        logger.info("validate_dividend_yields: all q_tilde >= 0.")
    return df


def validate_forward_consistency(
    forward_df: pd.DataFrame,
    discount_df: pd.DataFrame,
    div_df: pd.DataFrame,
    spot_series: pd.Series,
) -> pd.DataFrame:
    """Check that implied forward prices satisfy F = S̃ · exp((r̃ − q̃) · τ).

    Computes the percentage deviation of the computed F_{tT} from the
    replication-implied value and flags large discrepancies (> 1%).

    Parameters
    ----------
    forward_df : pd.DataFrame
        Output of :func:`~parity_extraction.estimate_forward_prices`.
    discount_df : pd.DataFrame
        Output of :func:`~parity_extraction.estimate_discount_factors`.
    div_df : pd.DataFrame
        Output of :func:`~parity_extraction.estimate_dividend_yields`.
    spot_series : pd.Series
        Implied spot indexed by date.

    Returns
    -------
    pd.DataFrame
        Columns: ``date``, ``exdate``, ``tau``, ``F_tT``, ``F_implied``,
        ``pct_diff``, ``flag_F``.
    """
    merged = forward_df.merge(
        discount_df[["date", "exdate", "r_tilde"]],
        on=["date", "exdate"],
        how="inner",
    ).merge(
        div_df[["date", "exdate", "q_tilde"]],
        on=["date", "exdate"],
        how="inner",
    )
    merged["S_tilde"] = merged["date"].map(spot_series)
    merged["F_implied"] = merged["S_tilde"] * np.exp(
        (merged["r_tilde"] - merged["q_tilde"]) * merged["tau"]
    )
    merged["pct_diff"] = (
        (merged["F_tT"] - merged["F_implied"]).abs() / merged["F_implied"] * 100
    )
    merged["flag_F"] = merged["pct_diff"] > 1.0

    n_bad = merged["flag_F"].sum()
    if n_bad:
        logger.warning(
            "validate_forward_consistency: %d rows with >1%% forward deviation.", n_bad
        )
    else:
        logger.info("validate_forward_consistency: all forward prices consistent.")
    return merged[["date", "exdate", "tau", "F_tT", "F_implied", "pct_diff", "flag_F"]]


def validate_variance_swaps(vs_df: pd.DataFrame) -> pd.DataFrame:
    """Flag variance-swap rates that are negative.

    Parameters
    ----------
    vs_df : pd.DataFrame
        Output of :func:`~variance_swap.compute_all_variance_swaps`.

    Returns
    -------
    pd.DataFrame
        Copy of *vs_df* with an added boolean column ``flag_V``
        that is ``True`` when ``V_tT`` < 0.
    """
    df = vs_df.copy()
    df["flag_V"] = df["V_tT"] < 0
    n_bad = df["flag_V"].sum()
    if n_bad:
        logger.warning("validate_variance_swaps: %d negative V_tT rows.", n_bad)
    else:
        logger.info("validate_variance_swaps: all V_tT >= 0.")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Plotting
# ─────────────────────────────────────────────────────────────────────────────

def plot_term_structure(
    df: pd.DataFrame,
    date: pd.Timestamp,
    value_col: str,
    title: str,
    save_path: str,
) -> None:
    """Plot the term structure of *value_col* for a specific date.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with at least ``date``, ``tau``, and *value_col* columns.
    date : pd.Timestamp
        The date for which to plot the term structure.
    value_col : str
        Column to plot on the y-axis.
    title : str
        Plot title.
    save_path : str
        Full path (including filename) at which to save the figure.
    """
    slice_df = df[df["date"] == date].sort_values("tau").dropna(subset=[value_col])
    if slice_df.empty:
        logger.warning("plot_term_structure: no data for date %s.", date)
        return

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(slice_df["tau"] * 365, slice_df[value_col], marker="o", linewidth=1.5)
    ax.set_xlabel("Days to expiry")
    ax.set_ylabel(value_col)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=120)
    plt.close(fig)
    logger.info("Saved plot: %s", save_path)


def _plot_time_series(
    series: pd.Series,
    ylabel: str,
    title: str,
    save_path: str,
) -> None:
    """Internal helper: plot a time series and save to file."""
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(series.index, series.values, linewidth=0.8)
    ax.set_xlabel("Date")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=120)
    plt.close(fig)
    logger.info("Saved plot: %s", save_path)


# ─────────────────────────────────────────────────────────────────────────────
# Full diagnostics report
# ─────────────────────────────────────────────────────────────────────────────

def generate_diagnostics_report(
    discount_df: pd.DataFrame,
    div_df: pd.DataFrame,
    forward_df: pd.DataFrame,
    vs_df: pd.DataFrame,
    spot_series: pd.Series,
    output_dir: str = "results",
) -> None:
    """Generate all diagnostic plots and print summary statistics.

    Validates all extracted quantities, generates term-structure plots for
    representative dates, and saves figures to *output_dir*.

    Parameters
    ----------
    discount_df : pd.DataFrame
        Output of :func:`~parity_extraction.estimate_discount_factors`.
    div_df : pd.DataFrame
        Output of :func:`~parity_extraction.estimate_dividend_yields`.
    forward_df : pd.DataFrame
        Output of :func:`~parity_extraction.estimate_forward_prices`.
    vs_df : pd.DataFrame
        Output of :func:`~variance_swap.compute_all_variance_swaps`.
    spot_series : pd.Series
        Implied spot indexed by date.
    output_dir : str, optional
        Directory for saving plots (default ``'results'``).
    """
    os.makedirs(output_dir, exist_ok=True)

    # ── validation ────────────────────────────────────────────────────────────
    d_val = validate_discount_factors(discount_df)
    q_val = validate_dividend_yields(div_df)
    v_val = validate_variance_swaps(vs_df)

    # ── summary statistics ────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("DIAGNOSTICS REPORT")
    print("=" * 60)

    print("\n── Discount factors ─────────────────────────────────────────")
    print(discount_df["D_hat"].describe().to_string())
    print(f"  Flagged (outside (0,1]): {d_val['flag_D'].sum()}")

    print("\n── Risk-free rates ──────────────────────────────────────────")
    print(discount_df["r_tilde"].describe().to_string())

    print("\n── Implied spot ─────────────────────────────────────────────")
    print(spot_series.describe().to_string())

    print("\n── Dividend yields ──────────────────────────────────────────")
    print(div_df["q_tilde"].describe().to_string())
    print(f"  Flagged (negative q): {q_val['flag_q'].sum()}")

    print("\n── Forward prices ───────────────────────────────────────────")
    print(forward_df["F_tT"].describe().to_string())

    print("\n── Variance-swap rates ──────────────────────────────────────")
    print(vs_df["V_tT"].describe().to_string())
    print(f"  Flagged (negative V): {v_val['flag_V'].sum()}")
    print(vs_df["vsv_tT"].describe().to_string())
    print("=" * 60 + "\n")

    # ── time-series plots ─────────────────────────────────────────────────────
    _plot_time_series(
        spot_series,
        "Implied Spot S̃_t",
        "Implied Spot Price over Time",
        os.path.join(output_dir, "diag_implied_spot.png"),
    )

    # Average D_hat by date
    avg_d = discount_df.groupby("date")["D_hat"].mean()
    _plot_time_series(
        avg_d,
        "Mean D̂ (across maturities)",
        "Average Discount Factor over Time",
        os.path.join(output_dir, "diag_discount_factors.png"),
    )

    avg_r = discount_df.groupby("date")["r_tilde"].mean()
    _plot_time_series(
        avg_r,
        "Mean r̃ (across maturities)",
        "Average Implied Risk-Free Rate over Time",
        os.path.join(output_dir, "diag_risk_free_rates.png"),
    )

    avg_q = div_df.groupby("date")["q_tilde"].mean()
    _plot_time_series(
        avg_q,
        "Mean q̃ (across maturities)",
        "Average Implied Dividend Yield over Time",
        os.path.join(output_dir, "diag_dividend_yields.png"),
    )

    avg_vsv = vs_df.groupby("date")["vsv_tT"].mean()
    _plot_time_series(
        avg_vsv,
        "Mean vsv_{tT} (across maturities)",
        "Average Variance-Swap Volatility over Time",
        os.path.join(output_dir, "diag_vsv.png"),
    )

    # ── term-structure plots for sample dates ─────────────────────────────────
    sample_dates = sorted(discount_df["date"].unique())
    n = len(sample_dates)
    if n > 0:
        for pick_date in [sample_dates[n // 4], sample_dates[n // 2],
                          sample_dates[3 * n // 4]]:
            ts_date = pd.Timestamp(pick_date)
            lbl = ts_date.strftime("%Y-%m-%d")
            plot_term_structure(
                discount_df, ts_date, "r_tilde",
                f"Risk-Free Rate Term Structure ({lbl})",
                os.path.join(output_dir, f"ts_r_{lbl}.png"),
            )
            plot_term_structure(
                div_df, ts_date, "q_tilde",
                f"Dividend Yield Term Structure ({lbl})",
                os.path.join(output_dir, f"ts_q_{lbl}.png"),
            )
            plot_term_structure(
                vs_df, ts_date, "vsv_tT",
                f"VSV Term Structure ({lbl})",
                os.path.join(output_dir, f"ts_vsv_{lbl}.png"),
            )

    print(f"All diagnostic plots saved to: {output_dir}/")
