"""
HJ-distance GMM estimation of the piecewise polynomial log-SDF.

Reference: Hansen and Jagannathan (1997), "Assessing Specification Errors
in Stochastic Discount Factor Models", Journal of Finance.

Notation
--------
T          : number of time-series observations
n_moments  : number of basis assets (= columns of f_matrix)
n_params   : polynomial order + 1
theta      : coefficient vector [a_0, ..., a_{n_order}]
f_matrix   : (T, n_moments) normalised basis-asset payoffs
y_matrix   : (T,) normalised log-returns
W          : (n_moments, n_moments) weighting matrix, = [(1/T) f'f]^{-1}
g(theta)   : (n_moments,) average moment conditions = (1/T) sum_t [m_t * f_t - 1]
"""

import numpy as np
from scipy import stats
from scipy.optimize import minimize
from statsmodels.stats.sandwich_covariance import S_hac_simple

from sdf_spec import eval_sdf, poly_basis_vector


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _moment_vector(
    theta: np.ndarray,
    f_matrix: np.ndarray,
    y_matrix: np.ndarray,
) -> np.ndarray:
    """
    Compute the (n_moments,) vector of average moment conditions.

    g(theta) = (1/T) sum_t [m_t(theta) * f_t - 1]
    """
    m = eval_sdf(y_matrix, theta)          # (T,)
    h = m[:, np.newaxis] * f_matrix - 1.0  # (T, n_moments)
    return h.mean(axis=0)


def _moment_matrix(
    theta: np.ndarray,
    f_matrix: np.ndarray,
    y_matrix: np.ndarray,
) -> np.ndarray:
    """
    Compute the (T, n_moments) matrix of individual moment conditions.

    h_t(theta) = m_t(theta) * f_t - 1
    """
    m = eval_sdf(y_matrix, theta)
    return m[:, np.newaxis] * f_matrix - 1.0


def _numerical_jacobian(
    theta: np.ndarray,
    f_matrix: np.ndarray,
    y_matrix: np.ndarray,
    eps: float = 1e-5,
) -> np.ndarray:
    """
    Compute G = d g / d theta via forward finite differences.

    Returns (n_moments, n_params) Jacobian matrix.
    """
    n_params = len(theta)
    g0 = _moment_vector(theta, f_matrix, y_matrix)
    n_moments = len(g0)
    G = np.empty((n_moments, n_params))
    for k in range(n_params):
        th_plus = theta.copy()
        th_plus[k] += eps
        G[:, k] = (_moment_vector(th_plus, f_matrix, y_matrix) - g0) / eps
    return G


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def compute_W_matrix(f_matrix: np.ndarray) -> np.ndarray:
    """
    Compute the HJ weighting matrix W = [(1/T) f'f]^{-1}.

    Uses the Moore-Penrose pseudo-inverse for numerical stability when the
    second-moment matrix is ill-conditioned.

    Parameters
    ----------
    f_matrix : np.ndarray
        (T, n_assets) matrix of normalised basis-asset payoffs.

    Returns
    -------
    np.ndarray
        (n_assets, n_assets) weighting matrix W.
    """
    T = f_matrix.shape[0]
    S2 = (f_matrix.T @ f_matrix) / T   # second-moment matrix
    return np.linalg.pinv(S2)


def hj_distance_objective(
    theta: np.ndarray,
    f_matrix: np.ndarray,
    y_matrix: np.ndarray,
    W: np.ndarray,
    n_order: int,
) -> float:
    """
    Compute the HJ-distance objective delta^2 = g(theta)' W g(theta).

    Parameters
    ----------
    theta : np.ndarray
        Polynomial coefficients [a_0, ..., a_{n_order}].
    f_matrix : np.ndarray
        (T, n_assets) normalised basis-asset payoffs.
    y_matrix : np.ndarray
        (T,) normalised log-returns.
    W : np.ndarray
        (n_assets, n_assets) HJ weighting matrix.
    n_order : int
        Polynomial order (unused at runtime, kept for signature consistency).

    Returns
    -------
    float
        Scalar value of the HJ-distance objective.
    """
    try:
        g = _moment_vector(theta, f_matrix, y_matrix)
        val = float(g @ W @ g)
        return val if np.isfinite(val) else 1e10
    except Exception:
        return 1e10


def estimate_sdf_gmm(
    f_matrix: np.ndarray,
    y_matrix: np.ndarray,
    n_order: int,
    n_starts: int = 5,
) -> dict:
    """
    Estimate the piecewise polynomial log-SDF by minimising the HJ distance.

    Strategy: run Nelder-Mead from n_starts random starting points, then
    refine the best solution with L-BFGS-B.

    Parameters
    ----------
    f_matrix : np.ndarray
        (T, n_assets) normalised basis-asset payoffs.
    y_matrix : np.ndarray
        (T,) normalised log-returns.
    n_order : int
        Polynomial order n; the coefficient vector has length n + 1.
    n_starts : int
        Number of random starting points for the multi-start search.

    Returns
    -------
    dict
        Keys:
          'theta'     : np.ndarray of estimated coefficients
          'objective' : minimised HJ-distance value (delta^2)
          'success'   : bool, True if optimisation converged
    """
    W = compute_W_matrix(f_matrix)
    n_params = n_order + 1

    # Hard bounds on every polynomial coefficient: prevents explosive SDFs.
    # log-SDF values outside ±COEFF_BOUND are economically implausible.
    COEFF_BOUND = 20.0
    lb_bounds = [(-COEFF_BOUND, COEFF_BOUND)] * n_params

    rng = np.random.default_rng(seed=42)

    def _obj(theta):
        return hj_distance_objective(theta, f_matrix, y_matrix, W, n_order)

    best_val = np.inf
    best_theta = np.zeros(n_params)
    best_success = False

    for i in range(n_starts):
        if i == 0:
            theta0 = np.zeros(n_params)
        else:
            theta0 = rng.normal(0.0, 0.3, size=n_params)
            theta0[0] = rng.normal(0.0, 0.5)

        # Stage 1: gradient-free global search (bounds enforced via clipping)
        nm_res = minimize(
            _obj,
            theta0,
            method="Nelder-Mead",
            options={"maxiter": 10_000, "xatol": 1e-8, "fatol": 1e-10},
        )

        # Clip Nelder-Mead solution before feeding to bounded L-BFGS-B
        x_clipped = np.clip(nm_res.x, -COEFF_BOUND, COEFF_BOUND)

        # Stage 2: gradient-based refinement with hard coefficient bounds
        lb_res = minimize(
            _obj,
            x_clipped,
            method="L-BFGS-B",
            bounds=lb_bounds,
            options={"maxiter": 5_000, "ftol": 1e-12, "gtol": 1e-8},
        )

        candidate_theta = lb_res.x
        candidate_val = float(lb_res.fun)

        # Reject solutions whose Linf norm exceeds the safety threshold.
        # This guards against numerical near-boundary artefacts.
        if (np.isfinite(candidate_val)
                and candidate_val < best_val
                and np.max(np.abs(candidate_theta)) < COEFF_BOUND * 0.99):
            best_val = candidate_val
            best_theta = candidate_theta
            best_success = lb_res.success or nm_res.success

    return {
        "theta": best_theta,
        "objective": best_val,
        "success": best_success,
    }


def compute_gmm_covariance(
    theta: np.ndarray,
    f_matrix: np.ndarray,
    y_matrix: np.ndarray,
    W: np.ndarray,
    n_order: int,
    n_lags: int,
) -> np.ndarray:
    """
    Compute the HAC-robust asymptotic covariance matrix of theta.

    Uses the standard two-step GMM sandwich formula:

        Sigma = (G'WG)^{-1} G'W S WG (G'WG)^{-1} / T

    where S = S_hac / T is the Newey-West long-run variance estimator of the
    average moment conditions g_T (S_hac is the raw output of S_hac_simple).

    Parameters
    ----------
    theta : np.ndarray
        Estimated coefficient vector.
    f_matrix : np.ndarray
        (T, n_assets) normalised basis-asset payoffs.
    y_matrix : np.ndarray
        (T,) normalised log-returns.
    W : np.ndarray
        (n_assets, n_assets) HJ weighting matrix.
    n_order : int
        Polynomial order.
    n_lags : int
        Number of lags for the Newey-West HAC estimator.

    Returns
    -------
    np.ndarray
        (n_params, n_params) covariance matrix of theta.
    """
    T = f_matrix.shape[0]

    # Individual moment conditions h_t  (T, n_moments)
    h = _moment_matrix(theta, f_matrix, y_matrix)

    # Newey-West long-run variance: S = S_hac / T
    S_hac = S_hac_simple(h, nlags=n_lags)   # (n_moments, n_moments)
    S = S_hac / T

    # Numerical Jacobian G  (n_moments, n_params)
    G = _numerical_jacobian(theta, f_matrix, y_matrix)

    # Sandwich: Sigma = (G'WG)^{-1} G'W S WG (G'WG)^{-1} / T
    GWG = G.T @ W @ G                        # (n_params, n_params)
    GWG_inv = np.linalg.pinv(GWG)
    inner = G.T @ W @ S @ W @ G              # (n_params, n_params)
    Sigma = GWG_inv @ inner @ GWG_inv / T

    return Sigma


def hansen_j_test(
    theta: np.ndarray,
    f_matrix: np.ndarray,
    y_matrix: np.ndarray,
    W: np.ndarray,
    n_order: int,
    n_lags: int,
) -> dict:
    """
    Compute Hansen's J over-identification test statistic.

    Under the null that the model is correctly specified:

        J = T * g(theta)' S^{-1} g(theta)  ~  chi^2(n_moments - n_params)

    where S = S_hac / T is the HAC long-run variance of g_T.

    Parameters
    ----------
    theta : np.ndarray
        Estimated coefficient vector.
    f_matrix : np.ndarray
        (T, n_assets) normalised basis-asset payoffs.
    y_matrix : np.ndarray
        (T,) normalised log-returns.
    W : np.ndarray
        (n_assets, n_assets) HJ weighting matrix (used only for reference).
    n_order : int
        Polynomial order.
    n_lags : int
        Number of lags for the Newey-West HAC estimator.

    Returns
    -------
    dict
        Keys: 'j_stat' (float), 'df' (int), 'p_value' (float).
    """
    T = f_matrix.shape[0]
    n_params = n_order + 1
    n_moments = f_matrix.shape[1]
    df = n_moments - n_params

    g = _moment_vector(theta, f_matrix, y_matrix)                # (n_moments,)
    h = _moment_matrix(theta, f_matrix, y_matrix)                # (T, n_moments)

    S_hac = S_hac_simple(h, nlags=n_lags)   # (n_moments, n_moments)
    S = S_hac / T                            # long-run variance of g_T

    try:
        S_inv = np.linalg.pinv(S)
        j_stat = float(T * (g @ S_inv @ g))
    except np.linalg.LinAlgError:
        j_stat = np.nan

    if df > 0 and np.isfinite(j_stat) and j_stat >= 0:
        p_value = float(1.0 - stats.chi2.cdf(j_stat, df=df))
    else:
        p_value = np.nan

    return {"j_stat": j_stat, "df": df, "p_value": p_value}


def hc_test_highest_coeff(
    theta: np.ndarray,
    cov_matrix: np.ndarray,
) -> dict:
    """
    Test significance of the highest-order polynomial coefficient a_n.

    H_0: a_n = 0  vs  H_1: a_n != 0

    t-statistic = a_n / se(a_n),  p-value from standard normal two-tail test.

    Parameters
    ----------
    theta : np.ndarray
        Estimated coefficient vector.  theta[-1] is the highest-order coeff.
    cov_matrix : np.ndarray
        (n_params, n_params) asymptotic covariance matrix of theta.

    Returns
    -------
    dict
        Keys: 'coeff' (float), 'se' (float), 't_stat' (float), 'p_value' (float).
    """
    coeff = float(theta[-1])
    variance = float(cov_matrix[-1, -1])
    se = float(np.sqrt(max(variance, 0.0)))

    if se > 0:
        t_stat = coeff / se
        p_value = float(2.0 * (1.0 - stats.norm.cdf(abs(t_stat))))
    else:
        t_stat = np.nan
        p_value = np.nan

    return {"coeff": coeff, "se": se, "t_stat": t_stat, "p_value": p_value}


def compute_confidence_bands(
    theta: np.ndarray,
    cov_matrix: np.ndarray,
    y_grid: np.ndarray,
    n_order: int,
) -> dict:
    """
    Compute pointwise 95 % confidence bands for the log-SDF and SDF.

    At each evaluation point y, the variance of the log-SDF estimate is

        Var[f_hat(y)] = psi(y)' Sigma psi(y)

    and the +/- 2*SE bands give approximate 95 % pointwise intervals.

    Parameters
    ----------
    theta : np.ndarray
        Estimated coefficient vector.
    cov_matrix : np.ndarray
        (n_params, n_params) asymptotic covariance matrix of theta.
    y_grid : np.ndarray
        Grid of normalised return values at which to evaluate the SDF.
    n_order : int
        Polynomial order.

    Returns
    -------
    dict
        Keys: 'y', 'f_hat', 'f_lower', 'f_upper',
              'sdf_hat', 'sdf_lower', 'sdf_upper'.
    """
    from sdf_spec import eval_log_sdf, eval_sdf

    y_grid = np.asarray(y_grid, dtype=float)
    f_hat = eval_log_sdf(y_grid, theta)

    # Pointwise standard error: se(y) = sqrt(psi(y)' Sigma psi(y))
    se = np.empty_like(y_grid)
    for i, y in enumerate(y_grid):
        psi = poly_basis_vector(y, n_order)
        var_y = float(psi @ cov_matrix @ psi)
        se[i] = np.sqrt(max(var_y, 0.0))

    f_lower = f_hat - 2.0 * se
    f_upper = f_hat + 2.0 * se

    sdf_hat = np.exp(np.clip(f_hat, -50.0, 50.0))
    sdf_lower = np.exp(np.clip(f_lower, -50.0, 50.0))
    sdf_upper = np.exp(np.clip(f_upper, -50.0, 50.0))

    return {
        "y": y_grid,
        "f_hat": f_hat,
        "f_lower": f_lower,
        "f_upper": f_upper,
        "sdf_hat": sdf_hat,
        "sdf_lower": sdf_lower,
        "sdf_upper": sdf_upper,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Compatibility aliases (used by tests and forecast_engine)
# ─────────────────────────────────────────────────────────────────────────────

def compute_gmm_objective(
    theta: np.ndarray,
    f_matrix: np.ndarray,
    y_matrix: np.ndarray,
    W: np.ndarray = None,
    n_order: int = None,
) -> float:
    """Alias for :func:`hj_distance_objective` with optional W default."""
    if W is None:
        W = compute_W_matrix(f_matrix)
    if n_order is None:
        n_order = len(theta) - 1
    return hj_distance_objective(theta, f_matrix, y_matrix, W, n_order)


# compute_w_matrix: lower-case alias
def compute_w_matrix(f_matrix: np.ndarray) -> np.ndarray:
    """Alias for :func:`compute_W_matrix`."""
    return compute_W_matrix(f_matrix)


def j_test(
    theta: np.ndarray,
    moment_matrix: np.ndarray,
    W: np.ndarray,
) -> dict:
    """Simplified J-test wrapper.

    Returns dict with keys: statistic, p_value, df.
    """
    from scipy.stats import chi2 as _chi2

    T, K = moment_matrix.shape
    p = len(theta)
    g_bar = moment_matrix.mean(axis=0)
    stat = float(T * g_bar @ W @ g_bar)
    df = max(K - p, 0)
    p_val = float(1 - _chi2.cdf(stat, df)) if df > 0 else float('nan')
    return {'statistic': stat, 'p_value': p_val, 'df': df}


def hc_test(
    theta: np.ndarray,
    sdf_values: np.ndarray = None,
    excess_returns: np.ndarray = None,
    cov_matrix: np.ndarray = None,
) -> dict:
    """Simplified HC-test wrapper.

    If *cov_matrix* is supplied, delegates to :func:`hc_test_highest_coeff`.
    Otherwise, computes the HJ ratio statistic from *sdf_values*.

    Returns dict with keys: statistic, bound, sharpe_ratio, coeff, se,
    t_stat, p_value.
    """
    if cov_matrix is not None:
        base = hc_test_highest_coeff(theta, cov_matrix)
    else:
        base = {'coeff': float(theta[-1]), 'se': float('nan'),
                't_stat': float('nan'), 'p_value': float('nan')}

    if sdf_values is not None and excess_returns is not None:
        sdf_values = np.asarray(sdf_values, float)
        er = np.asarray(excess_returns, float)
        if er.ndim == 1:
            er = er[:, None]
        mu_m = float(np.mean(sdf_values))
        std_m = float(np.std(sdf_values, ddof=1))
        std_m = max(std_m, 1e-12)
        stat = mu_m / std_m
        mu_e = er.mean(axis=0)
        std_e = er.std(axis=0, ddof=1)
        std_e = np.where(std_e < 1e-12, 1e-12, std_e)
        max_sharpe = float(np.max(np.abs(mu_e) / std_e))
    else:
        stat = base.get('t_stat', float('nan'))
        max_sharpe = float('nan')

    return {
        'statistic': stat,
        'bound': max_sharpe,
        'sharpe_ratio': max_sharpe,
        **base,
    }


def confidence_bands(
    theta: np.ndarray,
    cov_matrix: np.ndarray,
    z_grid: np.ndarray,
    F: float = None,
    sigma: float = None,
    tau: float = None,
    n_order: int = None,
    alpha: float = 0.05,
) -> dict:
    """Wrapper around :func:`compute_confidence_bands` returning centre/lower/upper.

    Returns dict with keys: center, lower, upper, z_grid,
    sdf_center, sdf_lower, sdf_upper (plus original f_hat, f_lower, f_upper).
    """
    if n_order is None:
        n_order = len(theta) - 1
    z_grid = np.asarray(z_grid, dtype=float)
    base = compute_confidence_bands(theta, cov_matrix, z_grid, n_order)
    return {
        'center': base['f_hat'],
        'lower': base['f_lower'],
        'upper': base['f_upper'],
        'z_grid': base['y'],
        'sdf_center': base['sdf_hat'],
        'sdf_lower': base['sdf_lower'],
        'sdf_upper': base['sdf_upper'],
        **base,
    }
