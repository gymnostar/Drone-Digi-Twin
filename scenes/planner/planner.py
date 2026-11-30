"""Shortest vs wind-aware 3D paths around one turbine: obstacles, lattice graph, A*, shortcutting.

    world = World(from_deg)                      # box + inflated tower and rotor (rotor yawed into the wind)
    lat   = Lattice(world)                       # 26-connected lattice, segment-checked edges
    cost  = lat.energy_costs(wind, hub_speed)    # directed edge energy (J) at a fixed ground speed
    path  = lat.astar(cost, start, goal, rate)   # A*, heuristic = straight-line distance x rate
    path  = shortcut(path, world, cost_fn)       # greedy line-of-sight, never increases cost_fn

Coordinates: metres, east, north, up; tower base at the origin.
"""
from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import product

import numpy as np

from energy import ZENG2019, best_energy_per_metre, energy_per_metre
from wind import HUB_HEIGHT, ROTOR_DIAMETER, to_turbine_frame

V_GROUND = 10.0     # m/s, fixed ground speed for the fixed-speed comparison
CHECK_STEP = 1.0    # m, sample spacing for segment collision checks. A segment can clip an inflated
                    # obstacle corner between samples; the worst case found on the lattice is 0.18 m into the
                    # 10 m margin, so treat the guaranteed clearance as the margin minus about 0.2 m.


@dataclass(frozen=True)
class World:
    """Flight box and obstacles for one wind direction.

    Tower: vertical cylinder of radius `tower_radius` up to the hub. Rotor and nacelle: a disc of the
    rotor diameter centred at the hub, normal along the wind, with axial half-thickness
    `rotor_half_thickness` (hub, nacelle and overhang). Both are inflated by `margin` in every direction.
    """
    from_deg: float
    half_width: float = 300.0       # m, east/north extent: endpoints at +-250 plus room to detour
    z_min: float = 10.0             # m, lowest flight level (ground clearance)
    z_max: float = 80.0             # m, ~top of the CFD box; 24 m above the inflated rotor top
    margin: float = 10.0            # m, safety margin around every obstacle
    tower_radius: float = 1.5       # m, conservative (SWiFT tower base is about 2-3 m across)
    rotor_half_thickness: float = 3.375   # = the CFD actuator-disc half thickness (D/8)

    def in_box(self, p):
        p = np.atleast_2d(p)
        return ((np.abs(p[:, 0]) <= self.half_width + 1e-9) & (np.abs(p[:, 1]) <= self.half_width + 1e-9)
                & (p[:, 2] >= self.z_min - 1e-9) & (p[:, 2] <= self.z_max + 1e-9))

    def hits_obstacle(self, p):
        p = np.atleast_2d(np.asarray(p, dtype=float))
        m = self.margin
        tower = (np.hypot(p[:, 0], p[:, 1]) <= self.tower_radius + m) & (p[:, 2] <= HUB_HEIGHT + m)
        q = to_turbine_frame(p, self.from_deg)
        radial = np.hypot(q[:, 1], q[:, 2] - HUB_HEIGHT)
        rotor = (np.abs(q[:, 0]) <= self.rotor_half_thickness + m) & (radial <= ROTOR_DIAMETER / 2 + m)
        return tower | rotor

    def clear(self, p):
        return self.in_box(p) & ~self.hits_obstacle(p)

    def segments_clear(self, a, b, step=CHECK_STEP):
        """True for each segment a[i] -> b[i] whose densely sampled points (<= step apart) are all clear."""
        a, b = np.atleast_2d(a), np.atleast_2d(b)
        n = int(np.ceil(np.max(np.linalg.norm(b - a, axis=1)) / step)) + 1
        t = np.linspace(0.0, 1.0, max(n, 2))[:, None, None]
        pts = a[None] + t * (b - a)[None]                       # (n, S, 3)
        return self.clear(pts.reshape(-1, 3)).reshape(len(t), len(a)).all(axis=0)


class Lattice:
    """Regular 3D lattice (spacing h horizontally, dz vertically), 26-connected, directed edges in CSR order."""

    def __init__(self, world: World, h=10.0, dz=5.0):
        self.world = world
        xs = np.arange(-world.half_width, world.half_width + 1e-9, h)
        zs = np.arange(world.z_min, world.z_max + 1e-9, dz)
        self.shape = (len(xs), len(xs), len(zs))
        self.axes = (xs, xs, zs)
        X, Y, Z = np.meshgrid(xs, xs, zs, indexing="ij")
        self.xyz = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)
        self.free = world.clear(self.xyz)

        ijk = np.stack(np.unravel_index(np.arange(len(self.xyz)), self.shape), axis=1)
        src, dst = [], []
        # 13 "forward" offsets; every undirected edge is stored once here and mirrored below
        offsets = [o for o in product((-1, 0, 1), repeat=3) if o > (0, 0, 0)]
        for o in offsets:
            nb = ijk + o
            ok = np.all((nb >= 0) & (nb < self.shape), axis=1)
            s = np.flatnonzero(ok)
            d = np.ravel_multi_index(nb[ok].T, self.shape)
            keep = self.free[s] & self.free[d]
            s, d = s[keep], d[keep]
            # obstacles lie within ~30 m of the tower axis; only edges near it need the dense check
            mid = 0.5 * (self.xyz[s] + self.xyz[d])
            near = np.hypot(mid[:, 0], mid[:, 1]) < 60.0
            ok_seg = np.ones(len(s), dtype=bool)
            ok_seg[near] = world.segments_clear(self.xyz[s[near]], self.xyz[d[near]])
            src.append(s[ok_seg]); dst.append(d[ok_seg])
        s, d = np.concatenate(src), np.concatenate(dst)
        self.n_undirected = len(s)
        s, d = np.concatenate([s, d]), np.concatenate([d, s])
        order = np.argsort(s, kind="stable")
        self.src, self.dst = s[order], d[order]
        self.indptr = np.searchsorted(self.src, np.arange(len(self.xyz) + 1))
        vec = self.xyz[self.dst] - self.xyz[self.src]
        self.length = np.linalg.norm(vec, axis=1)
        self.unit = vec / self.length[:, None]

    def node(self, p):
        """Index of the lattice node at point p (must be an exact, free node)."""
        idx = tuple(int(np.argmin(np.abs(ax - c))) for ax, c in zip(self.axes, p))
        i = int(np.ravel_multi_index(idx, self.shape))
        if not np.allclose(self.xyz[i], p) or not self.free[i]:
            raise ValueError(f"{p} is not a free lattice node")
        return i

    def edge_wind(self, wind, hub_speed, n_samples=1):
        """Wind at n_samples points per edge (midpoint rule on n equal parts): (n_samples, E, 3)."""
        t = (np.arange(n_samples) + 0.5) / n_samples
        a, b = self.xyz[self.src], self.xyz[self.dst]
        pts = a[None] + t[:, None, None] * (b - a)[None]
        U, _ = wind.velocity(pts.reshape(-1, 3), hub_speed, self.world.from_deg)
        return U.reshape(n_samples, len(a), 3)

    def energy_costs(self, U, speed_mode="fixed", v_ground=V_GROUND, drone=ZENG2019):
        """Directed edge energy (J) from edge winds U = edge_wind(...). 'fixed': mean J/m over the edge
        samples at v_ground. 'best': one speed per edge, the best_energy_per_metre speed for the edge's
        mean wind. NaN wind -> inf (edge unusable)."""
        if speed_mode == "fixed":
            epm = energy_per_metre(self.unit[None], v_ground, U, drone).mean(axis=0)
        else:
            Um = U.mean(axis=0)
            epm = np.empty(len(self.unit))
            for k in range(0, len(epm), 100_000):          # chunked: (chunk, n_speeds, 3) temporaries
                epm[k:k + 100_000] = best_energy_per_metre(self.unit[k:k + 100_000], Um[k:k + 100_000], drone)[0]
        return np.where(np.isfinite(epm), epm * self.length, np.inf)

    def astar(self, cost, start, goal, rate):
        """A* from node start to node goal on directed edge costs `cost`. Heuristic = rate x straight-line
        distance to the goal; admissible and consistent whenever every edge satisfies cost >= rate x length.
        Returns (node xyz (k, 3), total cost)."""
        h = rate * np.linalg.norm(self.xyz - self.xyz[goal], axis=1)
        g = np.full(len(self.xyz), np.inf)
        parent = np.full(len(self.xyz), -1)
        closed = np.zeros(len(self.xyz), dtype=bool)
        g[start] = 0.0
        heap = [(h[start], start)]
        while heap:
            _, u = heappop(heap)
            if closed[u]:
                continue
            if u == goal:
                break
            closed[u] = True
            a, b = self.indptr[u], self.indptr[u + 1]
            v, nd = self.dst[a:b], g[u] + cost[a:b]
            better = nd < g[v]
            v, nd = v[better], nd[better]
            g[v], parent[v] = nd, u
            for vi, fi in zip(v.tolist(), (nd + h[v]).tolist()):
                heappush(heap, (fi, vi))
        if not np.isfinite(g[goal]):
            raise RuntimeError("goal unreachable")
        nodes = [goal]
        while nodes[-1] != start:
            nodes.append(parent[nodes[-1]])
        return self.xyz[nodes[::-1]], float(g[goal])

    def shortest(self, start, goal):
        return self.astar(self.length, start, goal, 1.0)

    def cheapest(self, cost, start, goal):
        rate = float(np.min(cost / self.length))    # min J/m over all edges of this graph and wind
        return self.astar(cost, start, goal, rate)


def drop_collinear(path):
    """Remove interior vertices that lie on a straight line between their neighbours (cost-neutral)."""
    keep = [0]
    for i in range(1, len(path) - 1):
        a, b = path[i] - path[keep[-1]], path[i + 1] - path[i]
        if np.linalg.norm(np.cross(a, b)) > 1e-9 * np.linalg.norm(a) * np.linalg.norm(b) or a @ b < 0:
            keep.append(i)
    keep.append(len(path) - 1)
    return path[keep]


def segment_lengths(a, b):
    return np.linalg.norm(np.atleast_2d(b) - np.atleast_2d(a), axis=1)


def shortcut(path, world, cost_fn=segment_lengths):
    """Greedy line-of-sight shortcutting: from each kept vertex jump to the farthest later vertex whose
    straight segment is collision-free and costs no more than the path it replaces. cost_fn(a, b) returns
    the cost of each segment a[k] -> b[k] (vectorised, so one call prices every candidate from a vertex).
    With length this is plain string pulling; with an energy cost it keeps wind-aware detours."""
    path = drop_collinear(np.asarray(path, dtype=float))
    cum = np.concatenate([[0.0], np.cumsum(cost_fn(path[:-1], path[1:]))])
    out, i = [path[0]], 0
    while i < len(path) - 1:
        js = np.arange(i + 1, len(path))
        a = np.repeat(path[i][None], len(js), axis=0)
        ok = cost_fn(a, path[js]) <= cum[js] - cum[i] + 1e-9
        ok[0] = True                                       # the existing edge is always allowed
        cand = js[ok][::-1]
        clear = world.segments_clear(a[:len(cand)], path[cand])
        clear[-1] = True                                   # i -> i+1 is a lattice edge (already checked)
        j = int(cand[np.argmax(clear)])                    # farthest acceptable vertex (cand[-1] = i+1 is clear)
        out.append(path[j])
        i = j
    return np.array(out)
