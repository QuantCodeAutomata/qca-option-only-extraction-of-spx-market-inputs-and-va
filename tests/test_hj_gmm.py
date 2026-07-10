"""Unit tests for src/hj_gmm.py."""

import numpy as np
import pytest

from hj_gmm import (
    compute_W_matrix,
    compute_confidence_bands,
    compute_gmm_covariance,
    hansen_j_test,
    hc_test_highest_coeff,
    hj_distance_objective,
)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers – synthetic data
# ─────────────────────────────────────────────────────────────────────────────

def _make_trivial_data(T: int = 60) -> tuple:
    """
    Build (f_matrix, y_matrix, theta) where the moment conditions hold exactly.

    Construction (single asset for exact satisfaction):
      - y_matrix = 0  →  m_t = exp(f(0)) = exp(a_0) for all t.
      - f_matrix = ones(T, 1): the single asset always pays 1.
      - theta = [0, 0, ...]   →  m_t = 1  →  E[m * f] = 1*1 = 1.  g = 0.
    """
    f_matrix = np.ones((T, 1))
    y_matrix = np.zeros(T)
    n_order = 2
    theta = np.zeros(n_order + 1)   # a_0=0 → m_t = exp(0) = 1; E[1*1] - 1 = 0
    return f_matrix, y_matrix, theta, n_order


def _make_random_data(T: int = 80, n_assets: int = 5, n_order: int = 2) -> tuple:
    """Random f_matrix and y_matrix for structural tests."""
    rng = np.random.default_rng(seed=99)
    f_matrix = rng.standard_normal((T, n_assets)) * 0.1 + 1.0
    y_matrix = rng.standard_normal(T) * 0.5
    theta = np.zeros(n_order + 1)
    return f_matrix, y_matrix, theta, n_order


# ─────────────────────────────────────────────────────────────────────────────
# Tests
# ─────────────────────────────────────────────────────────────────────────────

def test_objective_zero_at_true() -> None:
    """HJ-distance objective should be exactly zero at the true theta.

    Single-asset construction: f_matrix = ones(T, 1), y = 0 → m_t = 1,
    so E[m * f] = 1*1 = 1 and g = 0 exactly.
    """
    f_matrix, y_matrix, theta, n_order = _make_trivial_data()
    W = compute_W_matrix(f_matrix)
    obj = hj_distance_objective(theta, f_matrix, y_matrix, W, n_order)
    assert np.isfinite(obj), "Objective is NaN/Inf at true theta"
    assert obj < 1e-10, f"Objective at true theta = {obj:.2e}, expected 0"


def test_w_matrix_invertible() -> None:
    """W = inv((1/T) f'f) should be symmetric positive definite."""
    f_matrix, _, _, _ = _make_random_data(T=100, n_assets=6)
    W = compute_W_matrix(f_matrix)
    assert W.shape == (6, 6), f"W shape {W.shape} unexpected"
    # Positive definite ⟺ all eigenvalues > 0
    eigvals = np.linalg.eigvalsh(W)
    assert np.all(eigvals > 0), (
        f"W not positive definite; min eigenvalue = {eigvals.min():.4e}"
    )
    # Symmetry
    np.testing.assert_allclose(W, W.T, atol=1e-12,
                               err_msg="W matrix not symmetric")


def test_j_test_structure() -> None:
    """hansen_j_test should return a dict with keys 'j_stat', 'df', 'p_value'."""
    f_matrix, y_matrix, theta, n_order = _make_random_data(T=60, n_assets=5)
    W = compute_W_matrix(f_matrix)
    result = hansen_j_test(theta, f_matrix, y_matrix, W, n_order, n_lags=4)
    assert isinstance(result, dict), "hansen_j_test must return a dict"
    for key in ('j_stat', 'df', 'p_value'):
        assert key in result, f"Key '{key}' missing from J-test result"
    assert np.isfinite(result['j_stat']), "j_stat is NaN/Inf"
    assert result['df'] >= 0, "Degrees of freedom must be non-negative"
    assert 0.0 <= result['p_value'] <= 1.0, f"p_value={result['p_value']} outside [0,1]"


def test_hc_test_structure() -> None:
    """hc_test_highest_coeff should return a dict with 'coeff','se','t_stat','p_value'."""
    n_order = 3
    theta = np.array([0.5, -0.1, 0.2, 0.05])  # length = n_order + 1 = 4
    cov_matrix = np.diag([0.01, 0.02, 0.01, 0.005])
    result = hc_test_highest_coeff(theta, cov_matrix)
    assert isinstance(result, dict), "hc_test_highest_coeff must return a dict"
    for key in ('coeff', 'se', 't_stat', 'p_value'):
        assert key in result, f"Key '{key}' missing from HC test result"
    assert abs(result['coeff'] - 0.05) < 1e-10, "coeff should be theta[-1]"
    assert 0.0 <= result['p_value'] <= 1.0, f"p_value={result['p_value']} outside [0,1]"


def test_confidence_bands_shape() -> None:
    """compute_confidence_bands should return arrays matching the y_grid length."""
    n_order = 2
    theta = np.array([0.0, -0.3, 0.1])   # order-2 polynomial
    cov_matrix = np.eye(n_order + 1) * 0.01
    y_grid = np.linspace(-3.0, 3.0, 50)
    result = compute_confidence_bands(theta, cov_matrix, y_grid, n_order)
    assert isinstance(result, dict), "compute_confidence_bands must return a dict"
    expected_keys = ('y', 'f_hat', 'f_lower', 'f_upper', 'sdf_hat', 'sdf_lower', 'sdf_upper')
    for key in expected_keys:
        assert key in result, f"Key '{key}' missing from confidence bands"
        arr = np.asarray(result[key])
        assert arr.shape == (50,), (
            f"Key '{key}' has shape {arr.shape}, expected (50,)"
        )
