"""Unit tests for src/filters.py."""

import numpy as np
import pandas as pd
import pytest

from filters import (
    apply_all_filters,
    filter_bid_ask,
    filter_maturity,
    filter_monotonicity_calls,
    filter_monotonicity_puts,
    filter_open_interest,
    filter_volume,
)

# ─────────────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────────────

def _base_df(n: int = 20) -> pd.DataFrame:
    """Minimal valid options DataFrame (n rows per cp_flag)."""
    np.random.seed(42)
    n2 = n * 2
    date = pd.Timestamp('2005-01-03')
    exdate = pd.Timestamp('2005-04-15')
    tau = (exdate - date).days / 365.0
    strikes = np.tile(np.linspace(950, 1050, n), 2)
    cp_flags = ['P'] * n + ['C'] * n
    mid = np.tile(np.linspace(30, 1, n), 2)          # decreasing → valid for calls
    bid = mid * 0.9
    ask = mid * 1.05                                   # ask < 2*bid → pass quality
    best_bid = bid.copy()
    best_offer = ask.copy()
    return pd.DataFrame({
        'date': date,
        'exdate': exdate,
        'tau': tau,
        'strike_price': strikes,
        'cp_flag': cp_flags,
        'mid': mid,
        'bid': bid,
        'ask': ask,
        'best_bid': best_bid,
        'best_offer': best_offer,
        'open_interest': np.ones(n2, dtype=int) * 100,
        'volume': np.ones(n2, dtype=int) * 50,
    })


# ─────────────────────────────────────────────────────────────────────────────
# Tests
# ─────────────────────────────────────────────────────────────────────────────

def test_filter_maturity_removes_short_dated() -> None:
    """Options with tau < 10/365 should be removed."""
    df = _base_df()
    # Add a short-dated row (tau = 5/365)
    short = df.iloc[[0]].copy()
    short['tau'] = 5 / 365.0
    df_with_short = pd.concat([df, short], ignore_index=True)
    assert len(df_with_short) == len(df) + 1

    filtered = filter_maturity(df_with_short, min_days=10)
    # Short-dated row should be gone
    assert (filtered['tau'] >= 10 / 365.0).all()
    assert len(filtered) == len(df)


def test_filter_open_interest() -> None:
    """Rows with zero open interest should be removed."""
    df = _base_df()
    df.loc[df.index[:3], 'open_interest'] = 0
    filtered = filter_open_interest(df)
    assert (filtered['open_interest'] > 0).all()
    assert len(filtered) == len(df) - 3


def test_filter_volume() -> None:
    """Rows with zero volume should be removed."""
    df = _base_df()
    df.loc[df.index[5:8], 'volume'] = 0
    filtered = filter_volume(df)
    assert (filtered['volume'] > 0).all()
    assert len(filtered) == len(df) - 3


def test_filter_bid_ask() -> None:
    """Rows where ask > 2*bid should be removed."""
    df = _base_df()
    # Make some rows fail: ask = 3 * bid
    df.loc[df.index[:4], 'ask'] = df.loc[df.index[:4], 'bid'] * 3.0
    filtered = filter_bid_ask(df)
    # Remaining rows: ask <= 2*bid
    assert (filtered['ask'] <= 2.0 * filtered['bid']).all()
    assert len(filtered) == len(df) - 4


def test_filter_monotonicity_puts() -> None:
    """Put prices should be weakly increasing in strike after filtering."""
    df = _base_df(n=10)
    # Inject a violation: a put at high strike with very low price
    puts = df[df['cp_flag'] == 'P'].copy()
    puts.iloc[-1, puts.columns.get_loc('mid')] = 0.01  # violates increasing
    others = df[df['cp_flag'] == 'C'].copy()
    df_bad = pd.concat([puts, others])
    filtered = filter_monotonicity_puts(df_bad)
    filt_puts = filtered[filtered['cp_flag'] == 'P'].sort_values('strike_price')
    prices = filt_puts['mid'].values
    assert np.all(np.diff(prices) >= -1e-9), "Put prices not weakly increasing"


def test_filter_monotonicity_calls() -> None:
    """Call prices should be weakly decreasing in strike after filtering."""
    df = _base_df(n=10)
    # Inject a violation: a call at low strike with very low price
    calls = df[df['cp_flag'] == 'C'].copy()
    calls.iloc[0, calls.columns.get_loc('mid')] = 0.01  # violates decreasing
    puts = df[df['cp_flag'] == 'P'].copy()
    df_bad = pd.concat([calls, puts])
    filtered = filter_monotonicity_calls(df_bad)
    filt_calls = filtered[filtered['cp_flag'] == 'C'].sort_values('strike_price')
    prices = filt_calls['mid'].values
    assert np.all(np.diff(prices) <= 1e-9), "Call prices not weakly decreasing"


def test_apply_all_filters() -> None:
    """Complete pipeline should run without error and return a non-empty DataFrame."""
    df = _base_df(n=15)
    # Inject a few bad rows
    df.loc[df.index[0], 'open_interest'] = 0
    df.loc[df.index[1], 'volume'] = 0
    df.loc[df.index[2], 'best_offer'] = df.loc[df.index[2], 'best_bid'] * 3.5

    result = apply_all_filters(df)
    assert isinstance(result, pd.DataFrame)
    assert len(result) > 0
    assert len(result) <= len(df) - 3  # at least 3 bad rows removed
    assert (result['tau'] >= 10 / 365.0).all()
    assert (result['open_interest'] > 0).all()
    assert (result['volume'] > 0).all()
