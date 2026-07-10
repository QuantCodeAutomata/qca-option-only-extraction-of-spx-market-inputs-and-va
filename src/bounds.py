"""
Forecast benchmark wrappers.

Thin convenience layer over :mod:`forecast_engine` for the three standard
forecast benchmarks used in the out-of-sample evaluation:

- Martin (2017) SVIX² lower bound
- Chabi-Yo & Loudis (CYL) extended bound
- Historical-average (HA) expanding-window benchmark
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from forecast_engine import (
    compute_martin_bound as _martin,
    compute_cyl_bound as _cyl,
    compute_historical_average_ep as _ha,
)


def get_martin_bound(
    F: float,
    D: float,
    put_strikes: np.ndarray,
    put_prices: np.ndarray,
    call_strikes: np.ndarray,
    call_prices: np.ndarray,
) -> float:
    """
    Martin (2017) SVIX² lower bound on the equity premium.

    Parameters
    ----------
    F : float
        Forward price.
    D : float
        Discount factor.
    put_strikes, put_prices : np.ndarray
        Put option strikes and mid prices.
    call_strikes, call_prices : np.ndarray
        Call option strikes and mid prices.

    Returns
    -------
    float
        SVIX² ≥ 0.
    """
    return _martin(F, D, put_strikes, put_prices, call_strikes, call_prices)


def get_cyl_bound(
    F: float,
    D: float,
    put_strikes: np.ndarray,
    put_prices: np.ndarray,
    call_strikes: np.ndarray,
    call_prices: np.ndarray,
) -> float:
    """
    Chabi-Yo & Loudis extended lower bound on the equity premium.

    Parameters
    ----------
    F : float
        Forward price.
    D : float
        Discount factor.
    put_strikes, put_prices : np.ndarray
        Put option strikes and mid prices.
    call_strikes, call_prices : np.ndarray
        Call option strikes and mid prices.

    Returns
    -------
    float
        CYL bound ≥ 0.
    """
    return _cyl(F, D, put_strikes, put_prices, call_strikes, call_prices)


def get_historical_average(
    realized_panel: pd.Series,
    current_date: pd.Timestamp,
    maturity_days: int,
    min_obs: int = 12,
) -> float:
    """
    Expanding-window historical-average EP benchmark.

    Uses all realised EPR observations up to (but not including)
    *current_date*, for the given target maturity.

    Parameters
    ----------
    realized_panel : pd.Series
        Time-indexed series of realised EPR values.
    current_date : pd.Timestamp
        The forecast origin date t (data strictly before t is used).
    maturity_days : int
        Target maturity in calendar days (for logging context only;
        the caller should supply the already-filtered *realized_panel*).
    min_obs : int
        Minimum required observations.

    Returns
    -------
    float
        Historical average, or NaN if fewer than *min_obs* observations.
    """
    past = realized_panel[realized_panel.index < current_date].dropna()
    return _ha(past.values, min_obs=min_obs)
