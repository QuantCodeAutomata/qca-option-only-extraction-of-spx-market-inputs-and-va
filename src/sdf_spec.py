"""
Piecewise polynomial log-SDF specification for SPX options research.

The log-SDF f(y) is a polynomial inside [-1, 1] and linearly extrapolated
outside with matching slope, ensuring continuity and differentiability at
the knot points y = ±1.
"""

import numpy as np


def poly_deriv_at_endpoints(coeffs: np.ndarray) -> tuple:
    """
    Compute the first derivative of the polynomial at y = -1 and y = 1.

    The polynomial is f(y) = sum_{i=0}^n a_i * y^i, so
    f'(y) = sum_{i=1}^n i * a_i * y^{i-1}.

    Parameters
    ----------
    coeffs : np.ndarray
        Polynomial coefficients [a_0, a_1, ..., a_n].

    Returns
    -------
    tuple
        (deriv_at_minus1, deriv_at_plus1) as floats.
    """
    n = len(coeffs) - 1
    if n == 0:
        return 0.0, 0.0

    # Derivative polynomial coefficients: [1*a_1, 2*a_2, ..., n*a_n]
    # For np.polyval we need highest-degree first:
    # deriv poly is (n-1) degree: n*a_n*y^{n-1} + ... + 1*a_1
    deriv_coeffs_polyval = np.array([i * coeffs[i] for i in range(1, n + 1)])[::-1]

    deriv_at_minus1 = float(np.polyval(deriv_coeffs_polyval, -1.0))
    deriv_at_plus1 = float(np.polyval(deriv_coeffs_polyval, 1.0))
    return deriv_at_minus1, deriv_at_plus1


def eval_log_sdf(y: np.ndarray, coeffs: np.ndarray) -> np.ndarray:
    """
    Evaluate the piecewise polynomial log-SDF f(y) for normalised return y.

    Specification:
      |y| <= 1  : f(y) = sum_{i=0}^n a_i * y^i
      y  <  -1  : f(y) = f(-1) + f'(-1) * (y + 1)   (continuous linear extension)
      y  >   1  : f(y) = f(1)  + f'(1)  * (y - 1)   (continuous linear extension)

    Parameters
    ----------
    y : np.ndarray
        Normalised return values.
    coeffs : np.ndarray
        Polynomial coefficients [a_0, a_1, ..., a_n].

    Returns
    -------
    np.ndarray
        Log-SDF values, same shape as y.
    """
    y = np.asarray(y, dtype=float)
    scalar_input = y.ndim == 0
    y = np.atleast_1d(y)

    # np.polyval expects highest-degree coefficient first
    poly_coeffs_pv = coeffs[::-1]

    # Boundary values
    f_m1 = np.polyval(poly_coeffs_pv, -1.0)
    f_p1 = np.polyval(poly_coeffs_pv, 1.0)
    d_m1, d_p1 = poly_deriv_at_endpoints(coeffs)

    # Evaluate polynomial for all y (np.polyval is vectorised)
    f_interior = np.polyval(poly_coeffs_pv, y)

    result = np.where(
        y < -1,
        f_m1 + d_m1 * (y + 1),
        np.where(
            y > 1,
            f_p1 + d_p1 * (y - 1),
            f_interior,
        ),
    )

    return float(result[0]) if scalar_input else result


def eval_sdf(y: np.ndarray, coeffs: np.ndarray) -> np.ndarray:
    """
    Evaluate the SDF m(y) = exp(f(y)) for normalised return y.

    The log values are clipped to [-50, 50] before exponentiation for
    numerical stability.

    Parameters
    ----------
    y : np.ndarray
        Normalised return values.
    coeffs : np.ndarray
        Polynomial coefficients [a_0, a_1, ..., a_n].

    Returns
    -------
    np.ndarray
        SDF values, same shape as y.
    """
    log_m = eval_log_sdf(y, coeffs)
    return np.exp(np.clip(log_m, -50.0, 50.0))


def poly_basis_vector(y: float, n_order: int) -> np.ndarray:
    """
    Compute the gradient of f(y) with respect to coefficients [a_0, ..., a_n].

    This is the basis vector psi(y) used in the GMM moment conditions.

    Derivation:
      Interior (|y| <= 1):
        df/da_i = y^i

      Left tail (y < -1), f(y) = f(-1) + f'(-1)*(y+1):
        df/da_i = (-1)^i + i * (-1)^{i-1} * (y + 1)   for i >= 1
        df/da_0 = 1

      Right tail (y > 1), f(y) = f(1) + f'(1)*(y-1):
        df/da_i = 1 + i * (y - 1)

    Parameters
    ----------
    y : float
        Single normalised return value.
    n_order : int
        Polynomial order n; number of coefficients is n_order + 1.

    Returns
    -------
    np.ndarray
        Basis vector of length n_order + 1.
    """
    y = float(y)
    n = n_order
    idx = np.arange(n + 1)

    if abs(y) <= 1.0:
        return y ** idx

    if y < -1.0:
        # psi_0 = 1; psi_i = (-1)^i + i*(-1)^{i-1}*(y+1)  for i >= 1
        psi = np.where(
            idx == 0,
            1.0,
            (-1.0) ** idx + idx * (-1.0) ** (idx - 1) * (y + 1),
        )
        return psi

    # y > 1: psi_i = 1 + i*(y-1)
    return 1.0 + idx * (y - 1.0)


# ─── public aliases expected by tests and downstream modules ─────────────────

def build_basis_vector(y: float, n_order: int) -> np.ndarray:
    """Alias for :func:`poly_basis_vector`."""
    return poly_basis_vector(y, n_order)


def evaluate_f(y: np.ndarray, coeffs: np.ndarray, n_order: int = None) -> np.ndarray:
    """Alias for :func:`eval_log_sdf` (coeffs length determines order)."""
    return eval_log_sdf(y, coeffs)


def evaluate_sdf(y: np.ndarray, coeffs: np.ndarray, n_order: int = None) -> np.ndarray:
    """Alias for :func:`eval_sdf` (coeffs length determines order)."""
    return eval_sdf(y, coeffs)


def normalize_return(
    S_T: np.ndarray,
    F: float,
    sigma: float,
    tau: float,
) -> np.ndarray:
    """
    Compute the normalised log-return y = log(S_T / F) / (sigma * sqrt(tau)).

    Parameters
    ----------
    S_T : np.ndarray
        Realised index levels at maturity.
    F : float
        Forward price at the observation date.
    sigma : float
        Annualised volatility (CVS sigma_tilde or sqrt(V_{tT})).
    tau : float
        Time to maturity in years.

    Returns
    -------
    np.ndarray
        Normalised returns, same shape as S_T.
    """
    S_T = np.asarray(S_T, dtype=float)
    denom = sigma * np.sqrt(tau)
    return np.log(S_T / F) / denom
