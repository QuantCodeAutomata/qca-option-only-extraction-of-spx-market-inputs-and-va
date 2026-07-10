"""Unit tests for src/sdf_spec.py."""

import numpy as np
import pytest

from sdf_spec import (
    eval_log_sdf,
    eval_sdf,
    normalize_return,
    poly_basis_vector,
    poly_deriv_at_endpoints,
)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _random_coeffs(order: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.standard_normal(order + 1) * 0.5


# ─────────────────────────────────────────────────────────────────────────────
# Tests
# ─────────────────────────────────────────────────────────────────────────────

def test_polynomial_continuity() -> None:
    """f(y) must be continuous at y = -1 and y = +1."""
    for order in [2, 3, 4, 5, 6]:
        coeffs = _random_coeffs(order)
        eps = 1e-6
        # Continuity at y = -1: interior limit == exterior linear extension
        f_m1_interior = eval_log_sdf(np.array([-1.0]), coeffs)[0]
        f_m1_left = eval_log_sdf(np.array([-1.0 - eps]), coeffs)[0]
        deriv_m1, _ = poly_deriv_at_endpoints(coeffs)
        f_m1_left_expected = f_m1_interior + deriv_m1 * (-eps)
        assert abs(f_m1_left - f_m1_left_expected) < 1e-5, (
            f"order={order}: discontinuity at y=-1 in linear tail"
        )
        # Continuity at y = +1: linear tail starts at polynomial value
        f_p1_interior = eval_log_sdf(np.array([1.0]), coeffs)[0]
        f_p1_right = eval_log_sdf(np.array([1.0 + eps]), coeffs)[0]
        _, deriv_p1 = poly_deriv_at_endpoints(coeffs)
        f_p1_right_expected = f_p1_interior + deriv_p1 * eps
        assert abs(f_p1_right - f_p1_right_expected) < 1e-5, (
            f"order={order}: discontinuity at y=+1 in linear tail"
        )


def test_derivative_continuity() -> None:
    """f'(y) must be continuous at y = -1 and y = +1 (C1 piecewise polynomial)."""
    for order in [2, 3, 4, 5, 6]:
        coeffs = _random_coeffs(order, seed=order)
        eps = 1e-5
        # Numerical derivative from interior vs slope of linear tail
        deriv_m1_poly, deriv_p1_poly = poly_deriv_at_endpoints(coeffs)
        # Numerical slope of tail just outside y=-1
        f_out_low = eval_log_sdf(np.array([-1.0 - eps]), coeffs)[0]
        f_at_m1 = eval_log_sdf(np.array([-1.0]), coeffs)[0]
        slope_left_tail = (f_at_m1 - f_out_low) / eps
        assert abs(slope_left_tail - deriv_m1_poly) < 1e-3, (
            f"order={order}: derivative discontinuity at y=-1"
        )
        # Numerical slope of tail just outside y=+1
        f_out_high = eval_log_sdf(np.array([1.0 + eps]), coeffs)[0]
        f_at_p1 = eval_log_sdf(np.array([1.0]), coeffs)[0]
        slope_right_tail = (f_out_high - f_at_p1) / eps
        assert abs(slope_right_tail - deriv_p1_poly) < 1e-3, (
            f"order={order}: derivative discontinuity at y=+1"
        )


def test_sdf_positive() -> None:
    """m(y) = exp(f(y)) must be strictly positive for all y."""
    for order in [2, 3, 4, 5, 6]:
        coeffs = _random_coeffs(order, seed=order + 10)
        y = np.linspace(-5.0, 5.0, 200)
        sdf_vals = eval_sdf(y, coeffs)
        assert np.all(sdf_vals > 0), (
            f"order={order}: SDF non-positive at some y values"
        )


def test_basis_vector_shape() -> None:
    """poly_basis_vector(y, n) should return an array of length n+1."""
    for n_order in [2, 3, 4, 5, 6]:
        psi = poly_basis_vector(0.5, n_order)
        assert len(psi) == n_order + 1, (
            f"order={n_order}: basis vector length {len(psi)}, expected {n_order + 1}"
        )


def test_normalize_return_at_forward() -> None:
    """When S_T == F, the normalised return y should equal 0."""
    F = 1000.0
    sigma = 0.20
    tau = 0.25
    S_T = np.array([F])
    y = normalize_return(S_T, F, sigma, tau)
    assert abs(y[0]) < 1e-12, f"normalize_return at S_T=F gives y={y[0]}, expected 0"
