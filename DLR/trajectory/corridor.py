"""Safe flight corridor: a chain of overlapping, axis-aligned, obstacle-free boxes.

The paper confines segment j of the trajectory to a convex free-space set F_j (eq. 23). Because a Bezier
segment lies in the convex hull of its control points (Property 1), it is enough to put the CONTROL
POINTS in F_j. With axis-aligned boxes this becomes simple bounds lo <= P[j] <= hi: no polytope algebra.

Boxes are grown from a seed (the bounding box of one route leg) by pushing faces outwards one grid cell
at a time while every grid node inside stays at least `margin` metres from any solid. A 3D summed-area
table makes each "is this box free?" test O(1).
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Box:
    lo: np.ndarray   # (3,) metres
    hi: np.ndarray

    def contains(self, p, tol=1e-6):
        p = np.atleast_2d(p)
        return np.all((p >= self.lo - tol) & (p <= self.hi + tol), axis=1)


class FreeSpace:
    """Grid mask of allowed points (clearance >= margin, inside an altitude band) + box queries."""

    def __init__(self, env, margin=5.0, h_min=8.0, z_max=80.0):
        self.env = env
        agl = env.z[None, None, :] - env.terrain[:, :, None]
        self.ok = (env.dist >= margin) & (agl >= h_min) & (env.z[None, None, :] <= z_max)
        bad = (~self.ok).astype(np.int32)
        self._sat = np.pad(bad.cumsum(0).cumsum(1).cumsum(2), ((1, 0), (1, 0), (1, 0)))

    def _blocked(self, i0, i1, j0, j1, k0, k1):
        """Number of disallowed nodes in the inclusive index box."""
        s = self._sat
        i1, j1, k1 = i1 + 1, j1 + 1, k1 + 1
        return (s[i1, j1, k1] - s[i0, j1, k1] - s[i1, j0, k1] - s[i1, j1, k0]
                + s[i0, j0, k1] + s[i0, j1, k0] + s[i1, j0, k0] - s[i0, j0, k0])

    def _idx(self, p, round_fn):
        e = self.env
        return np.array([round_fn((p[0] - e.x[0]) / e.h[0]), round_fn((p[1] - e.y[0]) / e.h[1]),
                         round_fn((p[2] - e.z[0]) / e.h[2])], int)

    def grow(self, a, b, max_extent=(80.0, 80.0, 40.0), order=("x", "y", "z")):
        """Largest-ish free box containing points a and b, grown at most max_extent metres per side."""
        e = self.env
        lo = np.minimum(self._idx(np.minimum(a, b), np.floor), np.array(self.ok.shape) - 1)
        hi = np.minimum(self._idx(np.maximum(a, b), np.ceil), np.array(self.ok.shape) - 1)
        lo, hi = np.maximum(lo, 0), np.maximum(hi, 0)
        if self._blocked(lo[0], hi[0], lo[1], hi[1], lo[2], hi[2]):
            raise ValueError(f"seed box between {a} and {b} is not free")
        limit = np.array([max_extent[i] / e.h[i] for i in range(3)])
        lo0, hi0 = lo.copy(), hi.copy()
        axes = {"x": 0, "y": 1, "z": 2}
        active = [(axes[c], s) for c in order for s in (-1, 1)]
        while active:
            nxt = []
            for ax, sgn in active:
                tlo, thi = lo.copy(), hi.copy()
                if sgn < 0:
                    tlo[ax] -= 1
                else:
                    thi[ax] += 1
                if tlo[ax] < 0 or thi[ax] >= self.ok.shape[ax]:
                    continue
                if (lo0[ax] - tlo[ax] > limit[ax]) or (thi[ax] - hi0[ax] > limit[ax]):
                    continue
                if self._blocked(tlo[0], thi[0], tlo[1], thi[1], tlo[2], thi[2]):
                    continue
                lo, hi = tlo, thi
                nxt.append((ax, sgn))
            active = nxt
        grid = (e.x, e.y, e.z)
        return Box(np.array([grid[i][lo[i]] for i in range(3)]), np.array([grid[i][hi[i]] for i in range(3)]))


def corridor(free, waypoints, **grow_kw):
    """One box per leg of the waypoint polyline. Consecutive boxes share the leg's end waypoint, so
    they overlap and the trajectory can pass from one to the next."""
    W = np.asarray(waypoints, float)
    return [free.grow(W[i], W[i + 1], **grow_kw) for i in range(len(W) - 1)]
