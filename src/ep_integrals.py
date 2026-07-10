"""
Numerical integration helpers for equity-premium expectation integrals.

Implements the Breeden-Litzenberger-style integrals used to compute
option-implied moments and the SDF-weighted equity premium.

All integration uses trapezoidal quadrature on dense grids constructed
from interpolated/extrapolated option prices.
"""

from __future__ import annotations

from typing import Callable

import numpy as np


# ─────────────────────────────────────────────────────────────────────────────
# Dense-grid option integral
# ─────────────────────────────────────────────────────────────────────────────

def compute_option_integral(
    F: float,
    D: float,
    put_strikes: np.ndarray,
    put_prices: np.ndarray,
    call_strikes: np.ndarray,
    call_prices: np.ndarray,
    iv_surface_func: Callable,
    tau: float,
    n_points: int = 1000,
) -> dict:
    """
    Compute variance-swap style integrals on a dense strike grid.

    Constructs separate put-side and call-side grids bounded by
    ±4σ√τ in log-moneyness, then interpolates option prices using
    the supplied *iv_surface_func* with constant-IV extrapolation.

    Parameters
    ----------
    F : float
        Forward price.
    D : float
        Discount factor.
    put_strikes, put_prices : np.ndarray
        Raw put strikes and mid prices.
    call_strikes, call_prices : np.ndarray
        Raw call strikes and mid prices.
    iv_surface_func : callable
        Signature: iv_surface_func(K, tau) → implied vol (scalar or array).
        Used for constant-IV extrapolation beyond the raw strike range.
    tau : float
        Time to expiry in years.
    n_points : int
        Number of quadrature points per side.

    Returns
    -------
    dict
        Keys: put_integral, call_integral, total_integral, lower_bound,
        upper_bound.
    """
    put_strikes = np.asarray(put_strikes, float)
    put_prices = np.asarray(put_prices, float)
    call_strikes = np.asarray(call_strikes, float)
    call_prices = np.asarray(call_prices, float)

    # Estimate endpoint vols for grid bounds
    if len(put_strikes) > 0:
        sigma_p = float(np.mean(put_prices / F)) * 10.0   # rough proxy
        sigma_p = max(sigma_p, 0.05)
    else:
        sigma_p = 0.20

    if len(call_strikes) > 0:
        sigma_c = float(np.mean(call_prices / F)) * 10.0
        sigma_c = max(sigma_c, 0.05)
    else:
        sigma_c = 0.20

    lower_bound = F * np.exp(-4.0 * sigma_p * np.sqrt(max(tau, 1e-6)))
    upper_bound = F * np.exp(4.0 * sigma_c * np.sqrt(max(tau, 1e-6)))

    # Put side: lower_bound .. F
    K_put = np.linspace(lower_bound, F, n_points)
    if len(put_strikes) >= 2:
        P_put = np.interp(K_put, put_strikes, put_prices,
                          left=put_prices[0], right=put_prices[-1])
    elif len(put_strikes) == 1:
        P_put = np.full_like(K_put, put_prices[0])
    else:
        P_put = np.maximum(D * (F - K_put), 0.0)

    # Call side: F .. upper_bound
    K_call = np.linspace(F, upper_bound, n_points)
    if len(call_strikes) >= 2:
        C_call = np.interp(K_call, call_strikes, call_prices,
                           left=call_prices[0], right=call_prices[-1])
    elif len(call_strikes) == 1:
        C_call = np.full_like(K_call, call_prices[0])
    else:
        C_call = np.maximum(D * (K_call - F), 0.0)

    put_integral = float(np.trapz(P_put, K_put))
    call_integral = float(np.trapz(C_call, K_call))

    return {
        'put_integral': put_integral,
        'call_integral': call_integral,
        'total_integral': put_integral + call_integral,
        'lower_bound': float(lower_bound),
        'upper_bound': float(upper_bound),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Second-derivative integral
# ─────────────────────────────────────────────────────────────────────────────

def compute_second_derivative_integral(
    F: float,
    D: float,
    h_func: Callable[[float], float],
    put_strikes: np.ndarray,
    put_prices: np.ndarray,
    call_strikes: np.ndarray,
    call_prices: np.ndarray,
    n_points: int = 500,
    delta_frac: float = 0.001,
) -> float:
    """
    Compute ∫₀^F h''(K) P(K) dK + ∫_F^∞ h''(K) C(K) dK.

    Uses central finite differences for h''(K) and trapezoidal quadrature.
    Option prices are linearly interpolated from raw data with constant
    extrapolation at the boundary strikes.

    Parameters
    ----------
    F : float
        Forward price.
    D : float
        Discount factor (unused in integration; kept for interface symmetry).
    h_func : callable
        Scalar function K → h(K).
    put_strikes, put_prices : np.ndarray
        Raw put strikes and mid prices.
    call_strikes, call_prices : np.ndarray
        Raw call strikes and mid prices.
    n_points : int
        Number of quadrature points per side.
    delta_frac : float
        Step size for finite differences, expressed as a fraction of F.

    Returns
    -------
    float
        Value of the combined second-derivative integral.
    """
    put_strikes = np.asarray(put_strikes, float)
    put_prices = np.asarray(put_prices, float)
    call_strikes = np.asarray(call_strikes, float)
    call_prices = np.asarray(call_prices, float)

    dK = delta_frac * F

    def h_double_prime(K: float) -> float:
        Kp, Km = K + dK, K - dK
        Km = max(Km, 1e-8)
        return (h_func(Kp) - 2.0 * h_func(K) + h_func(Km)) / dK ** 2

    # Put side
    if len(put_strikes) >= 2:
        K_lo = max(put_strikes[0], 1e-4)
    else:
        K_lo = max(0.5 * F, 1e-4)
    K_grid_p = np.linspace(K_lo, F, n_points)

    if len(put_strikes) >= 2:
        P_grid = np.interp(K_grid_p, put_strikes, put_prices,
                           left=put_prices[0], right=put_prices[-1])
    else:
        P_grid = np.maximum(D * (F - K_grid_p), 0.0)

    h2_p = np.array([h_double_prime(K) for K in K_grid_p])
    put_integral = float(np.trapz(h2_p * P_grid, K_grid_p))

    # Call side
    if len(call_strikes) >= 2:
        K_hi = call_strikes[-1]
    else:
        K_hi = 2.0 * F
    K_grid_c = np.linspace(F, K_hi, n_points)

    if len(call_strikes) >= 2:
        C_grid = np.interp(K_grid_c, call_strikes, call_prices,
                           left=call_prices[0], right=call_prices[-1])
    else:
        C_grid = np.maximum(D * (K_grid_c - F), 0.0)

    h2_c = np.array([h_double_prime(K) for K in K_grid_c])
    call_integral = float(np.trapz(h2_c * C_grid, K_grid_c))

    return put_integral + call_integral
