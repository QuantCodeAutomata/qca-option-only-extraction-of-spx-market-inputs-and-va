"""
Data loading utilities for SPX options research.

Provides functions to load OptionMetrics-format option data and SPX index
levels, and to merge them into a single analysis-ready DataFrame.
"""

import logging
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)

REQUIRED_OPTION_COLS = [
    "date", "exdate", "strike_price", "cp_flag",
    "best_bid", "best_offer", "open_interest", "volume",
]
REQUIRED_INDEX_COLS = ["date", "index_level"]


def load_spx_options(filepath: str) -> pd.DataFrame:
    """Load SPX options data from a CSV file in OptionMetrics format.

    Parameters
    ----------
    filepath : str
        Path to the options CSV file.

    Returns
    -------
    pd.DataFrame
        Options DataFrame with additional computed columns:
        - ``mid``   : (best_bid + best_offer) / 2
        - ``tau``   : time to expiry in years (ACT/365), using calendar days
                      between ``date`` and ``exdate``.

    Raises
    ------
    FileNotFoundError
        If *filepath* does not exist.
    ValueError
        If required columns are missing from the file.
    """
    df = pd.read_csv(filepath, parse_dates=["date", "exdate"], low_memory=False)

    missing = [c for c in REQUIRED_OPTION_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in options file: {missing}")

    df["mid"] = (df["best_bid"] + df["best_offer"]) / 2.0
    df["tau"] = (df["exdate"] - df["date"]).dt.days / 365.0

    logger.info("Loaded %d option rows from %s", len(df), filepath)
    return df


def load_spx_index(filepath: str) -> pd.DataFrame:
    """Load SPX index-level data from a CSV file.

    Parameters
    ----------
    filepath : str
        Path to the index CSV file.

    Returns
    -------
    pd.DataFrame
        Index DataFrame with ``date`` parsed as ``datetime64``.

    Raises
    ------
    FileNotFoundError
        If *filepath* does not exist.
    ValueError
        If required columns are missing from the file.
    """
    df = pd.read_csv(filepath, parse_dates=["date"], low_memory=False)

    missing = [c for c in REQUIRED_INDEX_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in index file: {missing}")

    logger.info("Loaded %d index rows from %s", len(df), filepath)
    return df


def merge_options_index(
    options_df: pd.DataFrame,
    index_df: pd.DataFrame,
) -> pd.DataFrame:
    """Merge option data with index levels on the ``date`` column.

    If ``index_level`` is already present in *options_df* (e.g. embedded in
    the OptionMetrics export), the index DataFrame column is used to update
    any missing values but the existing column is preferred.

    Parameters
    ----------
    options_df : pd.DataFrame
        Options DataFrame as returned by :func:`load_spx_options`.
    index_df : pd.DataFrame
        Index DataFrame as returned by :func:`load_spx_index`.

    Returns
    -------
    pd.DataFrame
        Merged DataFrame. Rows in *options_df* with no matching index date
        are retained but their ``index_level`` will be NaN.

    Raises
    ------
    ValueError
        If neither DataFrame contains a ``date`` column.
    """
    index_slim = index_df[["date", "index_level"]].copy()

    if "index_level" in options_df.columns:
        # Drop from index to avoid collision; use the version already in options
        merged = options_df.merge(
            index_slim.rename(columns={"index_level": "_idx_level"}),
            on="date",
            how="left",
        )
        # Fill any gaps from the separate index file
        mask = merged["index_level"].isna()
        merged.loc[mask, "index_level"] = merged.loc[mask, "_idx_level"]
        merged.drop(columns=["_idx_level"], inplace=True)
    else:
        merged = options_df.merge(index_slim, on="date", how="left")

    missing = merged["index_level"].isna().sum()
    if missing:
        logger.warning("%d option rows have no matching index level.", missing)

    logger.info("Merged DataFrame: %d rows.", len(merged))
    return merged


# ── convenience aliases ────────────────────────────────────────────────────────
load_options = load_spx_options   # short-form alias
load_index   = load_spx_index     # short-form alias
