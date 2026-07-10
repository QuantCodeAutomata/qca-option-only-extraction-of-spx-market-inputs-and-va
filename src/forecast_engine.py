"""
Out-of-sample forecasting engine for option-implied equity premium (EP).

Implements:
- Bond-consistency beta adjustment β_{tT}
- SDF-implied equity premium EP_{tT}
- Martin (2017) SVIX lower bound
- Chabi-Yo & Loudis (CYL) extended bound
- Historical-average benchmark

Notation follows the paper methodology:
  y  = log(K/F) / (σ√τ)  (standardised log-moneyness)
  f(y) = θ' ψ(y)          (piecewise polynomial log-SDF)
  n(K) = exp(f(y(K)))     (SDF as function of terminal wealth K)
  m(K) = β·n(K)           (bond-consistent SDF)

Day-count convention: ACT/365.
"""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np

from sdf_spec import eval_sdf, normalize_return

# Minimum allowed SDF value when computing 1/n(K) or g/n(K).
# A floor of 1e-2 limits 1/n(K) to at most 100, preventing blow-up from
# extreme polynomial coefficients while still allowing economically wide
# variation in the SDF shape.
_SDF_FLOOR: float = 1e-2


# ─────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────────────────────

def _safe_n(K: float, theta: np.ndarray, F: float, sigma: float, tau: float) -> float:
    """Evaluate n(K) = exp(f(y(K))), clipped away from zero."""
    if K <= 0:
        return _SDF_FLOOR
    y = normalize_return(K, F, sigma, tau)
    val = eval_sdf(y, theta)
    return float(max(val, _SDF_FLOOR))


def _h_inv_n(K: float, theta: np.ndarray, F: float, sigma: float, tau: float) -> float:
    """h(K) = 1/n(K)."""
    return 1.0 / _safe_n(K, theta, F, sigma, tau)


def _h_g_over_n(
    K: float,
    theta: np.ndarray,
    F: float,
    sigma: float,
    tau: float,
    beta: float,
) -> float:
    """h(K) = g(K)/m(K) = (K/F - 1) / (β·n(K))."""
    g = K / F - 1.0
    m = beta * _safe_n(K, theta, F, sigma, tau)
    return g / m


def _second_derivative(
    h: Callable[[float], float],
    K: float,
    dK: float,
) -> float:
    """Central finite-difference second derivative h''(K)."""
    Kp = K + dK
    Km = max(K - dK, 1e-8)
    return (h(Kp) - 2.0 * h(K) + h(Km)) / dK ** 2


# ── Vectorized alternatives (use numpy arrays; ~50× faster than the loop above)

def _h2_inv_n_vec(
    K_arr: np.ndarray,
    theta: np.ndarray,
    F: float,
    sigma: float,
    tau: float,
    delta: float,
) -> np.ndarray:
    """Vectorised (1/n(K))'' over an array of strikes K_arr."""
    Kp = K_arr + delta
    Km = np.maximum(K_arr - delta, 1e-8)

    def _n(K: np.ndarray) -> np.ndarray:
        return np.maximum(eval_sdf(normalize_return(K, F, sigma, tau), theta), _SDF_FLOOR)

    return (1.0 / _n(Kp) - 2.0 / _n(K_arr) + 1.0 / _n(Km)) / delta ** 2


def _h2_g_over_n_vec(
    K_arr: np.ndarray,
    theta: np.ndarray,
    F: float,
    sigma: float,
    tau: float,
    beta: float,
    delta: float,
) -> np.ndarray:
    """Vectorised ((K/F − 1) / (β·n(K)))'' over an array of strikes K_arr."""
    def _h(K: np.ndarray) -> np.ndarray:
        nK = np.maximum(eval_sdf(normalize_return(K, F, sigma, tau), theta), _SDF_FLOOR)
        return (K / F - 1.0) / (beta * nK)

    Kp = K_arr + delta
    Km = np.maximum(K_arr - delta, 1e-8)
    return (_h(Kp) - 2.0 * _h(K_arr) + _h(Km)) / delta ** 2


def _interp_option(
    K_grid: np.ndarray,
    strikes: np.ndarray,
    prices: np.ndarray,
) -> np.ndarray:
    """Linear interpolation with constant (flat) extrapolation."""
    if len(strikes) == 0:
        return np.zeros_like(K_grid)
    return np.interp(K_grid, strikes, prices,
                     left=prices[0], right=prices[-1])


def _build_put_grid(
    put_strikes: np.ndarray,
    F: float,
    n_points: int,
) -> np.ndarray:
    lo = max(put_strikes[0] if len(put_strikes) else 0.5 * F, 1e-4)
    return np.linspace(lo, F, n_points)


def _build_call_grid(
    call_strikes: np.ndarray,
    F: float,
    n_points: int,
) -> np.ndarray:
    hi = call_strikes[-1] if len(call_strikes) else 2.0 * F
    return np.linspace(F, hi, n_points)


# ─────────────────────────────────────────────────────────────────────────────
# Shared density-based helper
# ─────────────────────────────────────────────────────────────────────────────

def _build_rn_density(
    put_strikes: np.ndarray,
    put_prices: np.ndarray,
    call_strikes: np.ndarray,
    call_prices: np.ndarray,
    F: float,
    D: float,
    n_points: int = 400,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Estimate the risk-neutral density q(K) = D⁻¹ × V''(K) on a uniform grid.

    V(K) is the option price: P(K) for K ≤ F, C(K) for K > F.  The second
    derivative V''(K) (Breeden–Litzenberger) gives the undiscounted Q-density
    times D, so q(K) = V''(K) / D.

    Using option price second derivatives rather than (g/m)'' avoids amplifying
    kinks in the piecewise-polynomial SDF, which are the primary source of
    numerical blow-up in the alternative h''(K) × V(K) integration.

    Parameters
    ----------
    put_strikes, put_prices : np.ndarray
        Observed (sorted ascending) put quotes.
    call_strikes, call_prices : np.ndarray
        Observed (sorted ascending) call quotes.
    F : float
        Forward price.
    D : float
        Discount factor.
    n_points : int
        Number of grid points (uniform spacing).

    Returns
    -------
    K_grid : np.ndarray  shape (n_points,)
        Uniform strike grid.
    q : np.ndarray  shape (n_points,)
        Non-negative risk-neutral density on K_grid (un-normalised; will
        integrate to approximately 1 if the tails are well covered).
    """
    has_put = len(put_strikes) >= 2
    has_call = len(call_strikes) >= 2

    lo = float(put_strikes[0] if has_put else F * 0.5)
    lo = max(lo, 1e-4)
    hi = float(call_strikes[-1] if has_call else F * 2.0)

    K_grid = np.linspace(lo, hi, n_points)
    dK = K_grid[1] - K_grid[0]

    # Option prices on grid: P for K ≤ F, C for K > F (flat extrapolation)
    put_mask = K_grid <= F
    P_grid = _interp_option(K_grid, put_strikes, put_prices) if has_put else np.zeros(n_points)
    C_grid = _interp_option(K_grid, call_strikes, call_prices) if has_call else np.zeros(n_points)

    V = np.where(put_mask, P_grid, C_grid)

    # Central-difference second derivative; forward/backward at boundaries
    d2V = np.empty(n_points)
    d2V[1:-1] = (V[2:] - 2.0 * V[1:-1] + V[:-2]) / dK ** 2
    d2V[0] = d2V[1]
    d2V[-1] = d2V[-2]

    q = np.maximum(d2V / D, 0.0)  # non-negative density
    return K_grid, q


# ─────────────────────────────────────────────────────────────────────────────
# 1. Beta (bond-consistency) adjustment
# ─────────────────────────────────────────────────────────────────────────────

def compute_beta_adjustment(
    n_func: Callable[[float], float],
    F_tT: float,
    D_tT: float,
    put_strikes: np.ndarray,
    put_prices: np.ndarray,
    call_strikes: np.ndarray,
    call_prices: np.ndarray,
    delta: float = None,          # kept for API compatibility; unused
    n_points: int = 400,
    theta: Optional[np.ndarray] = None,
    sigma: Optional[float] = None,
    tau: Optional[float] = None,
) -> float:
    """
    Compute the bond-consistency adjustment β_{tT}.

    Uses risk-neutral density integration (Breeden–Litzenberger) instead of
    the second-derivative-of-(1/n) representation, which is numerically
    unstable for polynomials with large end-slopes.

    The bond-consistency condition E^Q[β·n(S_T)] = 1 gives:

        β = 1 / E^Q[n(S_T)]

    where E^Q[n] = ∫ n(K) q(K) dK with q(K) the risk-neutral density.

    Parameters
    ----------
    n_func : callable
        K → n(K).  Used only when *theta* is None.
    F_tT : float
        Forward price.
    D_tT : float
        Discount factor.
    put_strikes, put_prices : np.ndarray
        Observed put quotes (sorted ascending).
    call_strikes, call_prices : np.ndarray
        Observed call quotes (sorted ascending).
    delta : float, optional
        Ignored (retained for API compatibility).
    n_points : int
        Density grid resolution.
    theta, sigma, tau : optional
        Enable vectorised SDF evaluation.

    Returns
    -------
    float
        β > 0.  Returns 1.0 on failure.
    """
    put_strikes = np.asarray(put_strikes, float)
    put_prices = np.asarray(put_prices, float)
    call_strikes = np.asarray(call_strikes, float)
    call_prices = np.asarray(call_prices, float)

    use_vec = (theta is not None) and (sigma is not None) and (tau is not None)

    try:
        K_grid, q = _build_rn_density(
            put_strikes, put_prices, call_strikes, call_prices,
            F_tT, D_tT, n_points=n_points,
        )

        total_q = float(np.trapz(q, K_grid))
        if total_q < 1e-10:
            return 1.0

        # Evaluate n(K) on the same grid
        if use_vec:
            nK = np.maximum(
                eval_sdf(normalize_return(K_grid, F_tT, sigma, tau), theta),
                _SDF_FLOOR,
            )
        else:
            nK = np.array([max(float(n_func(K)), _SDF_FLOOR) for K in K_grid])

        # E^Q[n] ≈ ∫ n(K) q(K) dK  (un-normalised density; total_q ≈ 1)
        eq_n = float(np.trapz(nK * q, K_grid))

        if not np.isfinite(eq_n) or eq_n < 1e-12:
            return 1.0

        beta = 1.0 / eq_n
        return float(beta) if (np.isfinite(beta) and beta > 0) else 1.0

    except Exception:
        return 1.0


# ─────────────────────────────────────────────────────────────────────────────
# 2. SDF-implied equity premium
# ─────────────────────────────────────────────────────────────────────────────

def compute_sdf_implied_ep(
    theta: np.ndarray,
    beta_tT: float,
    F_tT: float,
    D_tT: float,
    sigma: float,
    tau: float,
    put_strikes: np.ndarray,
    put_prices: np.ndarray,
    call_strikes: np.ndarray,
    call_prices: np.ndarray,
    n_order: int,
    delta: float = None,          # kept for API compatibility; unused
    n_points: int = 400,
) -> float:
    """
    Compute the SDF-implied equity premium EP_{tT} via density integration.

    Equivalent to the Breeden–Litzenberger representation

        EP = E^Q[(S_T/F − 1) / m(S_T)]

    but evaluated as

        EP = ∫ (K/F − 1)/m(K) · q(K) dK

    where q(K) is the Breeden–Litzenberger risk-neutral density estimated
    from the option price surface.

    This formulation avoids second derivatives of the SDF h(K) = (g/m)(K),
    which become numerically large near the piecewise-polynomial kink points
    (y = ±1) when GMM polynomial coefficients are large — the primary source
    of EP blow-up in the alternative h''×V representation.

    Parameters
    ----------
    theta : np.ndarray
        SDF polynomial coefficients.
    beta_tT : float
        Bond-consistency adjustment.
    F_tT : float
        Forward price.
    D_tT : float
        Discount factor.
    sigma : float
        Volatility scaling.
    tau : float
        Time to expiry in years.
    put_strikes, put_prices : np.ndarray
        Observed put quotes (sorted ascending).
    call_strikes, call_prices : np.ndarray
        Observed call quotes (sorted ascending).
    n_order : int
        Polynomial order (unused in computation; kept for API compatibility).
    delta : float, optional
        Ignored.
    n_points : int
        Density grid resolution.

    Returns
    -------
    float
        EP_{tT}.  Returns NaN if numerically unstable.
    """
    put_strikes = np.asarray(put_strikes, float)
    put_prices = np.asarray(put_prices, float)
    call_strikes = np.asarray(call_strikes, float)
    call_prices = np.asarray(call_prices, float)

    beta = max(float(beta_tT), 1e-12)

    try:
        K_grid, q = _build_rn_density(
            put_strikes, put_prices, call_strikes, call_prices,
            F_tT, D_tT, n_points=n_points,
        )

        total_q = float(np.trapz(q, K_grid))
        if total_q < 1e-10:
            return float('nan')

        # SDF on grid: m(K) = β · n(K), floored away from zero
        nK = np.maximum(
            eval_sdf(normalize_return(K_grid, F_tT, sigma, tau), theta),
            _SDF_FLOOR,
        )
        mK = beta * nK

        # EP integrand: (K/F − 1) / m(K)
        h = (K_grid / F_tT - 1.0) / mK

        # EP = E^Q[h(S_T)] = ∫ h(K) q(K) dK
        ep = float(np.trapz(h * q, K_grid))

        return ep if np.isfinite(ep) else float('nan')

    except Exception:
        return float('nan')


# ─────────────────────────────────────────────────────────────────────────────
# 3. Martin (2017) SVIX lower bound
# ─────────────────────────────────────────────────────────────────────────────

def compute_martin_bound(
    F_tT: float,
    D_tT: float,
    put_strikes: np.ndarray,
    put_prices: np.ndarray,
    call_strikes: np.ndarray,
    call_prices: np.ndarray,
    n_points: int = 100,
) -> float:
    """
    Martin (2017) SVIX² lower bound on the equity premium.

    SVIX² = (2/F²) × [∫₀^F P(K) dK + ∫_F^∞ C(K) dK]

    E_P[R] − R_f  ≥  SVIX²

    Parameters
    ----------
    F_tT : float
        Forward price.
    D_tT : float
        Discount factor (normalises the bound to gross returns).
    put_strikes, put_prices : np.ndarray
        Observed put strikes and mid prices.
    call_strikes, call_prices : np.ndarray
        Observed call strikes and mid prices.
    n_points : int
        Quadrature points per side.

    Returns
    -------
    float
        SVIX² ≥ 0.
    """
    put_strikes = np.asarray(put_strikes, float)
    put_prices = np.asarray(put_prices, float)
    call_strikes = np.asarray(call_strikes, float)
    call_prices = np.asarray(call_prices, float)

    # Put side
    if len(put_strikes) >= 2:
        K_p = _build_put_grid(put_strikes, F_tT, n_points)
        P_p = _interp_option(K_p, put_strikes, put_prices)
        put_int = float(np.trapz(P_p, K_p))
    else:
        put_int = 0.0

    # Call side
    if len(call_strikes) >= 2:
        K_c = _build_call_grid(call_strikes, F_tT, n_points)
        C_c = _interp_option(K_c, call_strikes, call_prices)
        call_int = float(np.trapz(C_c, K_c))
    else:
        call_int = 0.0

    svix2 = (2.0 / F_tT ** 2) * (put_int + call_int)
    return max(float(svix2), 0.0)


# ─────────────────────────────────────────────────────────────────────────────
# 4. Chabi-Yo & Loudis (CYL) extended bound
# ─────────────────────────────────────────────────────────────────────────────

def compute_cyl_bound(
    F_tT: float,
    D_tT: float,
    put_strikes: np.ndarray,
    put_prices: np.ndarray,
    call_strikes: np.ndarray,
    call_prices: np.ndarray,
    n_points: int = 100,
) -> float:
    """
    Chabi-Yo & Loudis (CYL) extended lower bound on the equity premium.

    Extends the Martin bound by incorporating the option-implied skewness
    correction:

        CYL ≥ SVIX² + (1/6) × skew_correction

    where skew_correction = (2/F³) × ∫ (K−F) × option_payoff dK.

    For robustness the absolute skew correction is bounded at 10×SVIX².

    Parameters
    ----------
    F_tT : float
        Forward price.
    D_tT : float
        Discount factor.
    put_strikes, put_prices : np.ndarray
        Observed put strikes and mid prices.
    call_strikes, call_prices : np.ndarray
        Observed call strikes and mid prices.
    n_points : int
        Quadrature points per side.

    Returns
    -------
    float
        CYL bound ≥ 0.
    """
    put_strikes = np.asarray(put_strikes, float)
    put_prices = np.asarray(put_prices, float)
    call_strikes = np.asarray(call_strikes, float)
    call_prices = np.asarray(call_prices, float)

    # Base Martin bound
    martin = compute_martin_bound(
        F_tT, D_tT, put_strikes, put_prices,
        call_strikes, call_prices, n_points,
    )

    # Third central moment proxy via ∫ (K−F) × options / F³
    if len(put_strikes) >= 2:
        K_p = _build_put_grid(put_strikes, F_tT, n_points)
        P_p = _interp_option(K_p, put_strikes, put_prices)
        # payoff weight (K-F) is negative on put side → skew contribution
        skew_p = float(np.trapz((K_p - F_tT) * P_p, K_p))
    else:
        skew_p = 0.0

    if len(call_strikes) >= 2:
        K_c = _build_call_grid(call_strikes, F_tT, n_points)
        C_c = _interp_option(K_c, call_strikes, call_prices)
        skew_c = float(np.trapz((K_c - F_tT) * C_c, K_c))
    else:
        skew_c = 0.0

    # Third-moment scaling: (2/F³)
    skew_term = (2.0 / F_tT ** 3) * (skew_p + skew_c)
    skew_correction = skew_term / 6.0

    # Guard: cap skew correction magnitude
    max_correction = 10.0 * martin
    skew_correction = float(np.clip(skew_correction, -max_correction, max_correction))

    cyl = martin + skew_correction
    return max(float(cyl), 0.0)


# ─────────────────────────────────────────────────────────────────────────────
# 5. Historical-average benchmark
# ─────────────────────────────────────────────────────────────────────────────

def compute_historical_average_ep(
    realized_epr: np.ndarray,
    min_obs: int = 12,
) -> float:
    """
    Compute the expanding-window historical average equity premium.

    Parameters
    ----------
    realized_epr : np.ndarray
        All past realised excess-return observations available at time t.
    min_obs : int
        Minimum number of observations required; returns NaN if fewer.

    Returns
    -------
    float
        Mean of *realized_epr*, or NaN if insufficient data.
    """
    arr = np.asarray(realized_epr, float)
    valid = arr[np.isfinite(arr)]
    if len(valid) < min_obs:
        return float('nan')
    return float(np.mean(valid))
