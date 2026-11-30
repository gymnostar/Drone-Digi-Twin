"""Piecewise Bezier regression of a CFD wind field sampled along a trajectory.

This implements Sec. IV-A, equations (8)-(11), of Huang et al. (ACC 2024):

1. evaluate a spatial trajectory B(t) at sample times;
2. query the wind lookup at B(t_k);
3. regress a time-domain Bezier trajectory W(t) by linear least squares.

Adjacent wind segments can be constrained to C^k continuity.  The constraints
include the physical time scaling: a derivative of order r is divided by T^r.
"""
from dataclasses import dataclass
from math import comb, factorial

import numpy as np
from scipy.linalg import null_space


def bernstein_basis(degree, parameter):
    """Bernstein basis B_i^n(parameter), returned as (..., degree + 1)."""
    u = np.asarray(parameter, dtype=float)
    if degree < 0:
        raise ValueError("degree must be non-negative")
    if np.any((u < -1e-12) | (u > 1 + 1e-12)):
        raise ValueError("Bezier parameter must lie in [0, 1]")
    u = np.clip(u, 0.0, 1.0)
    return np.stack([comb(degree, i) * (1 - u) ** (degree - i) * u**i
                     for i in range(degree + 1)], axis=-1)


def sample_polyline(waypoints, ground_speed, sample_dt):
    """Sample a polyline at constant ground speed.

    Returns ``times, positions, waypoint_times``.  The trajectory is a practical
    input adapter; the wind regression itself is independent of how B(t) is made.
    """
    p = np.asarray(waypoints, dtype=float)
    if p.ndim != 2 or p.shape[1] != 3 or len(p) < 2:
        raise ValueError("waypoints must have shape (N >= 2, 3)")
    if ground_speed <= 0 or sample_dt <= 0:
        raise ValueError("ground_speed and sample_dt must be positive")
    delta = np.diff(p, axis=0)
    length = np.linalg.norm(delta, axis=1)
    if np.any(length <= 0):
        raise ValueError("consecutive waypoints must be distinct")
    distance_at_waypoint = np.r_[0.0, np.cumsum(length)]
    duration = distance_at_waypoint[-1] / ground_speed
    times = np.linspace(0.0, duration, max(2, int(np.ceil(duration / sample_dt)) + 1))
    distance = np.minimum(times * ground_speed, distance_at_waypoint[-1])
    segment = np.searchsorted(distance_at_waypoint[1:-1], distance, side="right")
    local = (distance - distance_at_waypoint[segment]) / length[segment]
    positions = p[segment] + local[:, None] * delta[segment]
    return times, positions, distance_at_waypoint / ground_speed


def _segment_assignment(times, breakpoints):
    segment = np.searchsorted(breakpoints[1:-1], times, side="right")
    duration = np.diff(breakpoints)
    local = (times - breakpoints[segment]) / duration[segment]
    return segment, np.clip(local, 0.0, 1.0)


def _design_matrix(times, breakpoints, degree):
    segment, local = _segment_assignment(times, breakpoints)
    n_segments = len(breakpoints) - 1
    design = np.zeros((len(times), n_segments * (degree + 1)))
    basis = bernstein_basis(degree, local)
    row = np.arange(len(times))
    for i in range(degree + 1):
        design[row, segment * (degree + 1) + i] = basis[:, i]
    return design, segment


def _endpoint_coefficients(degree, derivative, duration, at_end):
    """Indices and coefficients for d^r B/dt^r at a segment endpoint."""
    if not 0 <= derivative <= degree:
        raise ValueError("derivative must be between zero and the degree")
    factor = factorial(degree) / factorial(degree - derivative) / duration**derivative
    coeff = factor * np.array([(-1) ** (derivative - i) * comb(derivative, i)
                               for i in range(derivative + 1)], dtype=float)
    start = degree - derivative if at_end else 0
    return np.arange(start, start + derivative + 1), coeff


def _continuity_matrix(breakpoints, degree, continuity):
    n_segments = len(breakpoints) - 1
    width = n_segments * (degree + 1)
    if continuity < 0 or n_segments == 1:
        return np.zeros((0, width))
    if continuity > degree:
        raise ValueError("continuity cannot exceed degree")
    duration = np.diff(breakpoints)
    rows = []
    for boundary in range(n_segments - 1):
        for derivative in range(continuity + 1):
            row = np.zeros(width)
            li, lc = _endpoint_coefficients(degree, derivative, duration[boundary], at_end=True)
            ri, rc = _endpoint_coefficients(degree, derivative, duration[boundary + 1], at_end=False)
            left = boundary * (degree + 1)
            right = (boundary + 1) * (degree + 1)
            row[left + li] = lc
            row[right + ri] = -rc
            rows.append(row)
    return np.asarray(rows)


@dataclass(frozen=True)
class PiecewiseBezierWind:
    """A vector-valued piecewise Bezier curve W(t)."""

    breakpoints: np.ndarray
    control_points: np.ndarray
    degree: int
    continuity: int
    condition_number: float
    samples_per_segment: np.ndarray
    effective_parameters_per_component: int

    @property
    def n_segments(self):
        return len(self.breakpoints) - 1

    def evaluate(self, times, derivative=0):
        """Evaluate W(t), or its time derivative, at scalar or array times."""
        scalar = np.ndim(times) == 0
        t = np.atleast_1d(np.asarray(times, dtype=float))
        if np.any(t < self.breakpoints[0] - 1e-10) or np.any(t > self.breakpoints[-1] + 1e-10):
            raise ValueError("evaluation time is outside the fitted interval")
        if not 0 <= derivative <= self.degree:
            raise ValueError("derivative must be between zero and the degree")
        segment, local = _segment_assignment(np.clip(t, self.breakpoints[0], self.breakpoints[-1]), self.breakpoints)
        cp = self.control_points.copy()
        durations = np.diff(self.breakpoints)
        for order in range(derivative):
            cp = (self.degree - order) * np.diff(cp, axis=1) / durations[:, None, None]
        basis = bernstein_basis(self.degree - derivative, local)
        result = np.einsum("ni,nic->nc", basis, cp[segment])
        return result[0] if scalar else result


def fit_piecewise_bezier(times, wind_samples, degree, n_segments=1, continuity=0, breakpoints=None):
    """Fit a piecewise Bezier wind curve by equality-constrained least squares.

    ``continuity=0`` enforces C0, ``continuity=1`` enforces C1, and so on.
    A homogeneous constraint null-space is used, so the remaining solve is an
    ordinary linear least-squares problem.  At least ``degree + 1`` samples are
    required in every segment, matching the well-posedness condition in the paper.
    """
    t = np.asarray(times, dtype=float)
    y = np.asarray(wind_samples, dtype=float)
    if t.ndim != 1 or y.shape != (len(t), 3):
        raise ValueError("times must be (N,) and wind_samples must be (N, 3)")
    if len(t) < 2 or np.any(np.diff(t) <= 0) or not np.isfinite(y).all():
        raise ValueError("times must be strictly increasing and all samples finite")
    if degree < 0 or n_segments < 1:
        raise ValueError("degree must be non-negative and n_segments positive")
    if breakpoints is None:
        bp = np.linspace(t[0], t[-1], n_segments + 1)
    else:
        bp = np.asarray(breakpoints, dtype=float)
        n_segments = len(bp) - 1
    if bp.ndim != 1 or len(bp) < 2 or np.any(np.diff(bp) <= 0):
        raise ValueError("breakpoints must be a strictly increasing 1D array")
    if not np.isclose(bp[0], t[0]) or not np.isclose(bp[-1], t[-1]):
        raise ValueError("breakpoints must start and end at the sample interval")

    design, segment = _design_matrix(t, bp, degree)
    counts = np.bincount(segment, minlength=n_segments)
    if np.any(counts < degree + 1):
        raise ValueError(f"each segment needs at least {degree + 1} samples; got {counts.tolist()}")
    constraints = _continuity_matrix(bp, degree, continuity)
    basis = null_space(constraints) if len(constraints) else np.eye(design.shape[1])
    reduced = design @ basis
    if reduced.shape[1] == 0:
        raise ValueError("continuity constraints removed every degree of freedom")
    reduced_control, _, rank, _ = np.linalg.lstsq(reduced, y, rcond=None)
    if rank < reduced.shape[1]:
        raise ValueError("Bezier regression is rank deficient; add samples or reduce model complexity")
    control = basis @ reduced_control
    condition = float(np.linalg.cond(reduced))
    return PiecewiseBezierWind(
        breakpoints=bp,
        control_points=control.reshape(n_segments, degree + 1, 3),
        degree=degree,
        continuity=continuity,
        condition_number=condition,
        samples_per_segment=counts,
        effective_parameters_per_component=int(reduced.shape[1]),
    )


def regression_metrics(truth, prediction):
    """Vector and component error metrics in m/s."""
    truth = np.asarray(truth, dtype=float)
    prediction = np.asarray(prediction, dtype=float)
    if truth.shape != prediction.shape or truth.ndim != 2 or truth.shape[1] != 3:
        raise ValueError("truth and prediction must both have shape (N, 3)")
    residual = prediction - truth
    norm = np.linalg.norm(residual, axis=1)
    return {
        "vector_rmse_mps": float(np.sqrt(np.mean(norm**2))),
        "vector_mae_mps": float(np.mean(norm)),
        "vector_p95_mps": float(np.percentile(norm, 95)),
        "vector_max_mps": float(np.max(norm)),
        "component_rmse_mps": np.sqrt(np.mean(residual**2, axis=0)).tolist(),
    }
