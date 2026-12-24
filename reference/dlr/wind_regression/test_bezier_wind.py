import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bezier_wind import (bernstein_basis, fit_piecewise_bezier,
                         regression_metrics, sample_polyline)


def test_bernstein_partition_endpoints_and_polyline_sampling():
    u = np.linspace(0, 1, 17)
    b = bernstein_basis(5, u)
    assert np.allclose(b.sum(axis=1), 1)
    assert np.allclose(b[0], [1, 0, 0, 0, 0, 0])
    assert np.allclose(b[-1], [0, 0, 0, 0, 0, 1])
    t, p, knots = sample_polyline([[0, 0, 0], [3, 0, 0], [3, 4, 0]], 1.0, 0.25)
    assert t[-1] == pytest.approx(7.0)
    assert np.allclose(p[[0, -1]], [[0, 0, 0], [3, 4, 0]])
    assert np.allclose(knots, [0, 3, 7])


def test_exact_single_segment_curve_is_recovered():
    rng = np.random.default_rng(3)
    control = rng.normal(size=(4, 3))
    t = np.linspace(0, 6, 80)
    truth = bernstein_basis(3, t / 6) @ control
    model = fit_piecewise_bezier(t, truth, degree=3, n_segments=1, continuity=0)
    assert np.allclose(model.control_points[0], control, atol=1e-11)
    assert np.allclose(model.evaluate(t), truth, atol=1e-11)


def test_c1_constraint_matches_value_and_time_derivative_at_join():
    t = np.linspace(0, 10, 201)
    y = np.column_stack([np.sin(t / 2), np.cos(t / 3), 0.1 * t])
    model = fit_piecewise_bezier(t, y, degree=5, n_segments=2, continuity=1)
    join = model.breakpoints[1]
    eps = 1e-7
    left_value = model.evaluate(join - eps)
    right_value = model.evaluate(join)
    left_derivative = model.evaluate(join - eps, derivative=1)
    right_derivative = model.evaluate(join, derivative=1)
    assert np.allclose(left_value, right_value, atol=1e-6)
    assert np.allclose(left_derivative, right_derivative, atol=1e-6)


def test_more_segments_reduce_error_for_nonpolynomial_signal():
    t = np.linspace(0, 12, 241)
    y = np.column_stack([np.sin(1.7 * t), np.cos(0.8 * t), 0.2 * np.sin(2.3 * t)])
    one = fit_piecewise_bezier(t, y, degree=3, n_segments=1, continuity=0)
    six = fit_piecewise_bezier(t, y, degree=3, n_segments=6, continuity=1)
    e1 = regression_metrics(y, one.evaluate(t))["vector_rmse_mps"]
    e6 = regression_metrics(y, six.evaluate(t))["vector_rmse_mps"]
    assert e6 < 0.25 * e1


def test_rejects_undersampled_segments():
    t = np.linspace(0, 1, 10)
    y = np.zeros((10, 3))
    with pytest.raises(ValueError, match="each segment needs"):
        fit_piecewise_bezier(t, y, degree=5, n_segments=3)
