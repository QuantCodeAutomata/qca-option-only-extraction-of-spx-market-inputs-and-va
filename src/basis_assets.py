"""
Basis asset payoff construction for HJ-distance GMM estimation.

Each basis asset is normalised so that its current (time-t) price equals 1.
The SDF moment condition then becomes E_P[m_t * f_k] = 1 for every asset k.

Basis asset layout
------------------
Index 0        : Discount bond   (payoff = 1/D_tT)
Index 1        : Forward claim   (payoff = S_T / F_tT)
Indices 2..2+p-1 : Put options   (payoff = max(K_j - S_T, 0) / put_price_j)
Indices 2+p..end : Call options  (payoff = max(S_T - K_j, 0) / call_price_j)
"""

import numpy as np


def construct_basis_payoffs(
    S_T_realized: np.ndarray,
    F_tT: float,
    D_tT: float,
    strikes_puts: np.ndarray,
    put_prices: np.ndarray,
    strikes_calls: np.ndarray,
    call_prices: np.ndarray,
) -> tuple:
    """
    Construct normalised basis asset payoffs at maturity.

    Each raw payoff h_k is divided by its time-t price p_k so that the
    normalised payoff f_k = h_k / p_k has a current price of exactly 1.

    Assets
    ------
    1. Bond     : h = 1,              price = D_tT
    2. Forward  : h = S_T / F_tT,    price = 1  (forward price set at fair value)
    3..3+p-1 Puts  : h = max(K_j-S_T,0), price = put_prices[j]
    3+p..end Calls : h = max(S_T-K_j,0), price = call_prices[j]

    Parameters
    ----------
    S_T_realized : np.ndarray
        Realised index level(s) at maturity.  Shape () for scalar, (T,) for
        multiple observations.
    F_tT : float
        Forward price at the observation date.
    D_tT : float
        Discount factor for the period [t, T].
    strikes_puts : np.ndarray
        Strike prices for the put options.
    put_prices : np.ndarray
        Time-t prices of the put options (same length as strikes_puts).
    strikes_calls : np.ndarray
        Strike prices for the call options.
    call_prices : np.ndarray
        Time-t prices of the call options (same length as strikes_calls).

    Returns
    -------
    payoffs : np.ndarray
        Normalised payoffs.  Shape (n_assets,) when S_T_realized is scalar,
        (T, n_assets) when S_T_realized is a 1-D array of length T.
    prices : np.ndarray
        Time-t prices for each normalised asset, all equal to 1.0.
        Shape (n_assets,).
    """
    S_T = np.asarray(S_T_realized, dtype=float)
    scalar_input = S_T.ndim == 0
    S_T = np.atleast_1d(S_T)

    strikes_puts = np.asarray(strikes_puts, dtype=float)
    put_prices = np.asarray(put_prices, dtype=float)
    strikes_calls = np.asarray(strikes_calls, dtype=float)
    call_prices = np.asarray(call_prices, dtype=float)

    T = len(S_T)
    n_puts = len(strikes_puts)
    n_calls = len(strikes_calls)
    n_assets = 2 + n_puts + n_calls

    payoffs = np.empty((T, n_assets))

    # Bond: normalised payoff = 1 / D_tT
    payoffs[:, 0] = 1.0 / D_tT

    # Forward: normalised payoff = S_T / F_tT
    payoffs[:, 1] = S_T / F_tT

    # Puts: normalised payoff = max(K_j - S_T, 0) / put_price_j
    for j, (K, p) in enumerate(zip(strikes_puts, put_prices)):
        payoffs[:, 2 + j] = np.maximum(K - S_T, 0.0) / p

    # Calls: normalised payoff = max(S_T - K_j, 0) / call_price_j
    offset = 2 + n_puts
    for j, (K, p) in enumerate(zip(strikes_calls, call_prices)):
        payoffs[:, offset + j] = np.maximum(S_T - K, 0.0) / p

    # All normalised assets have price = 1 by construction
    prices = np.ones(n_assets)

    if scalar_input:
        return payoffs[0], prices
    return payoffs, prices


def build_option_basis_strikes(
    F_tT: float,
    sigma: float,
    tau: float,
    z_grid: np.ndarray,
    available_strikes: np.ndarray,
) -> np.ndarray:
    """
    Select option strikes from an available grid at standardised moneyness levels.

    For each z in z_grid, the target strike is

        K_target = F_tT * exp(z * sigma * sqrt(tau))

    and the nearest element of available_strikes is chosen.

    Parameters
    ----------
    F_tT : float
        Forward price at the observation date.
    sigma : float
        Annualised volatility used for standardisation.
    tau : float
        Time to maturity in years.
    z_grid : np.ndarray
        Standardised moneyness levels.  Negative entries (z < 0) correspond
        to put options; non-negative entries (z >= 0) to call options.
        Default grid: [-1.0, -0.6, -0.2, 0.2, 0.6, 1.0].
    available_strikes : np.ndarray
        Sorted array of available strike prices.

    Returns
    -------
    np.ndarray
        Selected strikes, one per entry in z_grid.  Length = len(z_grid).
    """
    z_grid = np.asarray(z_grid, dtype=float)
    available_strikes = np.asarray(available_strikes, dtype=float)

    atm_spread = sigma * np.sqrt(tau)
    target_strikes = F_tT * np.exp(z_grid * atm_spread)

    # Nearest available strike for each target
    indices = np.argmin(
        np.abs(available_strikes[:, np.newaxis] - target_strikes[np.newaxis, :]),
        axis=0,
    )
    return available_strikes[indices]
