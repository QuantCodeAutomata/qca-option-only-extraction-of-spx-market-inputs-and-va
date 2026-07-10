"""
Data-quality filters for SPX options.

Each filter takes a DataFrame and returns a (potentially smaller) DataFrame
with invalid rows removed. All filters log the number of rows dropped.
"""

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def filter_maturity(df: pd.DataFrame, min_days: int = 10) -> pd.DataFrame:
    """Remove options with fewer than *min_days* calendar days to expiry.

    Parameters
    ----------
    df : pd.DataFrame
        Options DataFrame containing a ``tau`` column (years, ACT/365).
    min_days : int, optional
        Minimum required calendar days to expiry (default 10).

    Returns
    -------
    pd.DataFrame
        Filtered DataFrame.
    """
    min_tau = min_days / 365.0
    mask = df["tau"] >= min_tau
    n_dropped = (~mask).sum()
    logger.info("filter_maturity: dropped %d rows (tau < %d days).", n_dropped, min_days)
    return df.loc[mask].copy()


def filter_open_interest(df: pd.DataFrame) -> pd.DataFrame:
    """Remove options with zero open interest.

    Parameters
    ----------
    df : pd.DataFrame
        Options DataFrame containing an ``open_interest`` column.

    Returns
    -------
    pd.DataFrame
        Filtered DataFrame.
    """
    mask = df["open_interest"] > 0
    n_dropped = (~mask).sum()
    logger.info("filter_open_interest: dropped %d zero-OI rows.", n_dropped)
    return df.loc[mask].copy()


def filter_volume(df: pd.DataFrame) -> pd.DataFrame:
    """Remove options with zero trading volume.

    Parameters
    ----------
    df : pd.DataFrame
        Options DataFrame containing a ``volume`` column.

    Returns
    -------
    pd.DataFrame
        Filtered DataFrame.
    """
    mask = df["volume"] > 0
    n_dropped = (~mask).sum()
    logger.info("filter_volume: dropped %d zero-volume rows.", n_dropped)
    return df.loc[mask].copy()


def filter_bid_ask_quality(df: pd.DataFrame) -> pd.DataFrame:
    """Remove options where the ask price exceeds twice the bid price.

    Note
    ----
    The original paper's condition is written as ``ask < 2*bid`` (i.e. keep
    when ask < 2*bid), which is a documented typo—the intended meaning is to
    *remove* rows where ``ask > 2*bid`` as those indicate unreliable quotes.

    Parameters
    ----------
    df : pd.DataFrame
        Options DataFrame with ``best_bid`` and ``best_offer`` columns.

    Returns
    -------
    pd.DataFrame
        Filtered DataFrame.
    """
    mask = df["best_offer"] <= 2.0 * df["best_bid"]
    n_dropped = (~mask).sum()
    logger.info(
        "filter_bid_ask_quality: dropped %d rows (ask > 2*bid).", n_dropped
    )
    return df.loc[mask].copy()


def _filter_monotone_group(
    group: pd.DataFrame, cp: str
) -> pd.DataFrame:
    """Return the largest monotone-consistent subset for a single option type.

    Calls are required to be weakly decreasing in price as strike rises.
    Puts are required to be weakly increasing in price as strike rises.
    Points are removed greedily (left-to-right scan).

    Parameters
    ----------
    group : pd.DataFrame
        Sub-DataFrame for a single (date, exdate, cp_flag) combination,
        sorted by ``strike_price``.
    cp : str
        ``'C'`` for calls, ``'P'`` for puts.

    Returns
    -------
    pd.DataFrame
        Monotone-consistent subset (index preserved).
    """
    prices = group["mid"].values
    n = len(prices)
    keep = np.ones(n, dtype=bool)

    if cp == "P":
        # Puts must be weakly increasing in strike: scan left→right.
        # Anchor on the lowest-strike (cheapest) put and remove any element
        # below the running maximum of the kept series.
        ref = prices[0]
        for i in range(1, n):
            if prices[i] >= ref:
                ref = prices[i]
            else:
                keep[i] = False
    else:
        # Calls must be weakly decreasing in strike: scan right→left.
        # Anchor on the highest-strike (cheapest) call and remove any element
        # below the running maximum of the kept series (viewed from the right).
        ref = prices[-1]
        for i in range(n - 2, -1, -1):
            if prices[i] >= ref:
                ref = prices[i]
            else:
                keep[i] = False

    return group.loc[keep]


def filter_monotonicity(df: pd.DataFrame) -> pd.DataFrame:
    """Enforce monotonicity of option prices across strikes.

    For each (date, exdate) group:

    * **Calls** : mid price must be weakly *decreasing* in strike.
    * **Puts**  : mid price must be weakly *increasing* in strike.

    Violating points are removed iteratively (greedy left-to-right scan after
    sorting by strike).

    Parameters
    ----------
    df : pd.DataFrame
        Options DataFrame with ``date``, ``exdate``, ``strike_price``,
        ``cp_flag``, and ``mid`` columns.

    Returns
    -------
    pd.DataFrame
        Filtered DataFrame with monotonicity-violating rows removed.
    """
    before = len(df)
    parts = []
    for (date, exdate, cp), group in df.groupby(
        ["date", "exdate", "cp_flag"], sort=False
    ):
        g_sorted = group.sort_values("strike_price")
        parts.append(_filter_monotone_group(g_sorted, cp))

    result = pd.concat(parts, ignore_index=False)
    n_dropped = before - len(result)
    logger.info("filter_monotonicity: dropped %d monotonicity-violating rows.", n_dropped)
    return result


def filter_bid_ask(df: pd.DataFrame) -> pd.DataFrame:
    """Remove options where ask > 2 × bid.

    Accepts either ``(bid, ask)`` or ``(best_bid, best_offer)`` column names.
    """
    if "bid" in df.columns and "ask" in df.columns:
        mask = df["ask"] <= 2.0 * df["bid"]
    elif "best_bid" in df.columns and "best_offer" in df.columns:
        mask = df["best_offer"] <= 2.0 * df["best_bid"]
    else:
        raise KeyError("DataFrame must have (bid, ask) or (best_bid, best_offer) columns.")
    n_dropped = (~mask).sum()
    logger.info("filter_bid_ask: dropped %d rows (ask > 2*bid).", n_dropped)
    return df.loc[mask].copy()


def filter_monotonicity_puts(df: pd.DataFrame) -> pd.DataFrame:
    """Enforce weak monotonicity (weakly increasing) of put prices across strikes."""
    cp_col = _detect_cp_col(df)
    puts = df.loc[df[cp_col].isin(["put", "P"])].copy()
    others = df.loc[~df[cp_col].isin(["put", "P"])].copy()
    if puts.empty:
        return df.copy()
    result = filter_monotonicity(puts)
    return pd.concat([result, others]).sort_index()


def filter_monotonicity_calls(df: pd.DataFrame) -> pd.DataFrame:
    """Enforce weak monotonicity (weakly decreasing) of call prices across strikes."""
    cp_col = _detect_cp_col(df)
    calls = df.loc[df[cp_col].isin(["call", "C"])].copy()
    others = df.loc[~df[cp_col].isin(["call", "C"])].copy()
    if calls.empty:
        return df.copy()
    result = filter_monotonicity(calls)
    return pd.concat([result, others]).sort_index()


def _detect_cp_col(df: pd.DataFrame) -> str:
    for name in ("cp_flag", "option_type"):
        if name in df.columns:
            return name
    raise KeyError("DataFrame must have 'cp_flag' or 'option_type' column.")


def apply_all_filters(df: pd.DataFrame) -> pd.DataFrame:
    """Apply all data-quality filters in sequence.

    Filters applied in order:

    1. :func:`filter_maturity`        – remove near-expiry options
    2. :func:`filter_open_interest`   – remove zero-OI options
    3. :func:`filter_volume`          – remove zero-volume options
    4. :func:`filter_bid_ask_quality` – remove wide-spread quotes
    5. :func:`filter_monotonicity`    – enforce price monotonicity

    Parameters
    ----------
    df : pd.DataFrame
        Raw options DataFrame.

    Returns
    -------
    pd.DataFrame
        Fully filtered DataFrame.
    """
    n_before = len(df)
    df = filter_maturity(df)
    df = filter_open_interest(df)
    df = filter_volume(df)
    df = filter_bid_ask_quality(df)
    df = filter_monotonicity(df)
    logger.info(
        "apply_all_filters: %d → %d rows (dropped %d).",
        n_before, len(df), n_before - len(df),
    )
    return df
