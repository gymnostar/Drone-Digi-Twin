"""Linear algebra for piecewise, time-scaled Bezier trajectories (Huang et al., ACC 2024, Sec. II).

A trajectory is m segments of degree n. Segment j has control points P[j] (n+1, 3) and duration T[j].
Everything a planner needs is a LINEAR map of the control points:

    d^k/dt^k B_j(lambda) = (1 / T_j^k) * basis_{n-k}(lambda) @ Diff_k @ P[j]

so position, velocity, acceleration, jerk and snap at any sample time are rows of a matrix times the
stacked control points. Costs built from them are quadratic, constraints are linear: a QP.

Control points are stacked per axis: for axis a, x_a = P[:, :, a].reshape(-1), length m (n+1).
The same sample matrix S_k (n_samples x m(n+1)) is used for x, y and z.
"""
from math import comb

import numpy as np


def bernstein(n, lam):
    """Bernstein basis of degree n at parameters lam -> (len(lam), n+1)."""
    lam = np.atleast_1d(np.asarray(lam, float))
    return np.stack([comb(n, i) * (1 - lam) ** (n - i) * lam**i for i in range(n + 1)], -1)


def diff_matrix(n, k):
    """(n-k+1, n+1) matrix mapping control points to the control points of the k-th lambda-derivative
    (Property 2 of the paper: the derivative of a Bezier curve is a Bezier curve of degree n-k)."""
    D = np.eye(n + 1)
    for order in range(k):
        rows = n - order
        step = np.zeros((rows, rows + 1))
        step[np.arange(rows), np.arange(rows)] = -1
        step[np.arange(rows), np.arange(rows) + 1] = 1
        D = (n - order) * step @ D
    return D


def segment_rows(n, k, lam, T):
    """Rows (len(lam), n+1) giving the k-th TIME derivative of one segment at local parameters lam."""
    return bernstein(n - k, lam) @ diff_matrix(n, k) / T**k


class PiecewiseBezier:
    """Fixed structure (m segments, degree n, quadrature) with the sample matrices for given durations."""

    def __init__(self, m, n, durations, n_quad=16):
        self.m, self.n = m, n
        self.T = np.asarray(durations, float)
        assert self.T.shape == (m,) and np.all(self.T > 0)
        g, w = np.polynomial.legendre.leggauss(n_quad)
        self.lam_q = 0.5 * (g + 1)                     # Gauss-Legendre nodes on [0, 1]
        self.w_lam = 0.5 * w                           # weights on [0, 1]
        self.n_quad = n_quad
        self.tau = np.r_[0.0, np.cumsum(self.T)]       # segment start times
        # quadrature times and weights in physical time: integral over [0, T_total] = sum w_t f(t)
        self.t_q = (self.tau[:-1, None] + self.T[:, None] * self.lam_q[None, :]).ravel()
        self.w_t = (self.T[:, None] * self.w_lam[None, :]).ravel()
        self.S = [self.sample_matrix(k, self.lam_q) for k in range(5)]

    @property
    def total_time(self):
        return float(self.tau[-1])

    @property
    def nv(self):                                       # control points per axis
        return self.m * (self.n + 1)

    def sample_matrix(self, k, lam):
        """(m * len(lam), m(n+1)) block-diagonal matrix: k-th time derivative at lam in every segment."""
        lam = np.atleast_1d(lam)
        out = np.zeros((self.m * len(lam), self.nv))
        for j in range(self.m):
            out[j * len(lam):(j + 1) * len(lam), j * (self.n + 1):(j + 1) * (self.n + 1)] = \
                segment_rows(self.n, k, lam, self.T[j])
        return out

    def continuity_rows(self, order):
        """Equality rows C x_a = 0 making the trajectory C^order at every junction (eq. 25-26)."""
        rows = []
        n1 = self.n + 1
        for j in range(self.m - 1):
            for k in range(order + 1):
                r = np.zeros(self.nv)
                r[j * n1:(j + 1) * n1] = segment_rows(self.n, k, [1.0], self.T[j])[0]
                r[(j + 1) * n1:(j + 2) * n1] -= segment_rows(self.n, k, [0.0], self.T[j + 1])[0]
                rows.append(r)
        return np.array(rows).reshape(-1, self.nv)

    def endpoint_rows(self, at_end, max_order):
        """Rows giving derivatives 0..max_order at the start (or end) of the whole trajectory."""
        j, lam = (self.m - 1, 1.0) if at_end else (0, 0.0)
        rows = np.zeros((max_order + 1, self.nv))
        for k in range(max_order + 1):
            rows[k, j * (self.n + 1):(j + 1) * (self.n + 1)] = segment_rows(self.n, k, [lam], self.T[j])[0]
        return rows

    def evaluate(self, X, t, k=0):
        """k-th derivative at arbitrary times t (array). X is (m(n+1), 3)."""
        t = np.clip(np.atleast_1d(np.asarray(t, float)), 0, self.total_time)
        j = np.minimum(np.searchsorted(self.tau[1:], t, side="right"), self.m - 1)
        lam = np.clip((t - self.tau[j]) / self.T[j], 0, 1)
        out = np.zeros((len(t), 3))
        for s in range(self.m):
            sel = j == s
            if sel.any():
                rows = segment_rows(self.n, k, lam[sel], self.T[s])
                out[sel] = rows @ X[s * (self.n + 1):(s + 1) * (self.n + 1)]
        return out

    def scaled(self, s):
        """Same control points, every duration multiplied by s (uniform time scaling).
        Derivative continuity is preserved: both sides of a junction scale by s^-k."""
        return PiecewiseBezier(self.m, self.n, self.T * s, self.n_quad)


