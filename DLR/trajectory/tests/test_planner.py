"""Checks of the Bezier algebra and the planner guarantees (no CFD needed)."""
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from bezier import PiecewiseBezier, segment_rows  # noqa: E402
from corridor import Box  # noqa: E402
from wind_planner import Problem, Vehicle, Weights, metrics  # noqa: E402

BOXES = [Box(np.array([0, -5, 0.]), np.array([40, 5, 10.])),
         Box(np.array([30, -5, 0.]), np.array([60, 30, 10.])),
         Box(np.array([50, 20, 0.]), np.array([90, 30, 10.]))]
START, GOAL = np.array([2, 0, 5.]), np.array([88, 25, 5.])


@pytest.fixture(scope="module")
def solved():
    prob = Problem(BOXES, START, GOAL, [4.0, 4.0, 4.0])
    return prob, prob.min_snap()


def test_time_derivative_matches_finite_difference():
    rng = np.random.default_rng(0)
    P, T, lam, h = rng.normal(size=(8, 3)), 2.5, np.array([0.3]), 1e-5
    for k in (1, 2, 3):
        num = (segment_rows(7, k - 1, lam + h, T) - segment_rows(7, k - 1, lam - h, T)) @ P / (2 * h * T)
        assert np.allclose(segment_rows(7, k, lam, T) @ P, num, atol=1e-5)


def test_hover_and_c4_continuity(solved):
    prob, r = solved
    pb = r.pb
    for k in range(1, 4):
        assert np.allclose(r.evaluate([0.0, pb.total_time], k), 0, atol=1e-6)
    assert np.allclose(r.evaluate(0.0)[0], START, atol=1e-6) and np.allclose(r.evaluate(pb.total_time)[0], GOAL, atol=1e-6)
    for tj in pb.tau[1:-1]:
        for k in range(5):
            assert np.allclose(r.evaluate(tj - 1e-9, k), r.evaluate(tj + 1e-9, k), atol=1e-4)


def test_convex_hull_keeps_every_segment_in_its_box(solved):
    prob, r = solved
    n1 = r.pb.n + 1
    for j, b in enumerate(BOXES):
        t = np.linspace(r.pb.tau[j], r.pb.tau[j + 1], 200)
        assert b.contains(r.evaluate(t)).all()
        assert b.contains(r.X[j * n1:(j + 1) * n1]).all()


def test_uniform_time_scaling_preserves_continuity(solved):
    prob, r = solved
    pb2 = r.pb.scaled(1.7)
    for tj in pb2.tau[1:-1]:
        for k in range(5):
            assert np.allclose(pb2.evaluate(r.X, tj - 1e-9, k), pb2.evaluate(r.X, tj + 1e-9, k), atol=1e-4)


def test_sqp_never_increases_true_cost_and_avoids_strong_headwind(solved):
    """Headwind (-x) only in the lower half of the corridor: the wind-aware path should climb into the calm."""
    prob, r = solved

    def wind(p):
        w = np.zeros((len(p), 3))
        w[:, 0] = -8.0 / (1 + np.exp(2 * (p[:, 2] - 5.0)))     # smooth: strong below z = 5, calm above
        return w

    veh = Vehicle(drag_scale=4.0)
    c0 = prob.costs(r.X, r.pb, veh, wind)
    w = Weights(lam=30).normalise(c0["JS"], r.pb.total_time)
    res = prob.wind_aware(veh, w, wind, r.X, mode="sqp")
    J = [h["J"] for h in res.history if h["accepted"]]
    assert all(b <= a + 1e-9 for a, b in zip(J, J[1:]))
    t = np.linspace(0, res.pb.total_time, 300)
    assert res.evaluate(t)[:, 2].mean() > r.evaluate(t)[:, 2].mean() + 0.5
    assert metrics(res, veh, wind)["energy_J"] < metrics(r, veh, wind)["energy_J"]
