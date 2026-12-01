"""Airspace graph over Hamburg HafenCity in the city frame (x, y metres in the PALM frame, z metres above water).

Nodes sit on a regular lattice (10 m horizontally, 5 m vertically, z 15-125 m). A node is allowed when
  - it keeps 10 m horizontal clearance from every building or 10 m vertical clearance above it: z >= max(height
    within 10 m) + 10 m (the building-height map inflated by a 10 m disc, plus 10 m);
  - it is at most 120 m above the local ground (EU open-category limit), ground = min(height map, 5 m quay level);
  - every CFD wind field the evaluation uses has a value there (status 0).
Edges join each node to its 26 lattice neighbours plus the 8 horizontal knight moves (+-2, +-1, 0) and (+-1, +-2, 0),
which allow smoother headings. Each edge is checked against the same clearance rule every 2 m. Only the largest
connected piece of the graph is kept.
"""
import numpy as np
from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

HEIGHT_ORIGIN = (3300.0, 400.0)     # x, y of the height map's first cell corner
HEIGHT_CELL = 2.0                   # m
REGION = dict(x=(3650.0, 5050.0), y=(650.0, 1850.0), z=(15.0, 125.0))
SPACING = (10.0, 10.0, 5.0)
CLEARANCE_H = 10.0                  # m, horizontal clearance from buildings
CLEARANCE_V = 10.0                  # m, vertical clearance above roofs
AGL_MAX = 120.0                     # m above local ground
GROUND_LEVEL = 5.0                  # m above water: quays (height-map values above this are buildings)
SAMPLE_STEP = 2.0                   # m, collision and wind sampling step along segments

_HALF = [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1) if (dx, dy, dz) > (0, 0, 0)]
_HALF += [(2, 1, 0), (2, -1, 0), (1, 2, 0), (1, -2, 0)]
OFFSETS = np.array(_HALF)           # one direction of each undirected edge type (13 + 4 = 17)


def segment_samples(a, b, step=SAMPLE_STEP):
    """Points every <= step metres from a to b, both ends included."""
    n = max(int(np.ceil(np.linalg.norm(np.subtract(b, a)) / step)), 1)
    t = np.linspace(0.0, 1.0, n + 1)[:, None]
    return a + t * (np.subtract(b, a))


class Clearance:
    """Height-map rules: lowest allowed z (inflated buildings + clearance) and highest allowed z (ground + 120 m)."""

    def __init__(self, heights, region=REGION, origin=HEIGHT_ORIGIN, cell=HEIGHT_CELL):
        self.h = np.asarray(heights, dtype=float)                       # [ny, nx]
        self.region = region
        self.origin, self.cell = origin, cell
        r = int(round(CLEARANCE_H / cell))
        yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
        disc = (xx**2 + yy**2) <= r * r
        self.floor = ndimage.maximum_filter(self.h, footprint=disc, mode='nearest') + CLEARANCE_V
        self.ceiling = np.minimum(self.h, GROUND_LEVEL) + AGL_MAX

    def cells(self, x, y):
        i = np.clip(((np.asarray(y) - self.origin[1]) // self.cell).astype(int), 0, self.h.shape[0] - 1)
        j = np.clip(((np.asarray(x) - self.origin[0]) // self.cell).astype(int), 0, self.h.shape[1] - 1)
        return i, j

    def height(self, x, y):
        return self.h[self.cells(x, y)]

    def free(self, p):
        """True where points (..., 3) satisfy the clearance and altitude rules (inside the region)."""
        p = np.asarray(p, dtype=float)
        i, j = self.cells(p[..., 0], p[..., 1])
        x, y, z = p[..., 0], p[..., 1], p[..., 2]
        R = self.region
        inside = ((x >= R['x'][0] - 1e-6) & (x <= R['x'][1] + 1e-6) & (y >= R['y'][0] - 1e-6)
                  & (y <= R['y'][1] + 1e-6) & (z >= R['z'][0] - 1e-6) & (z <= R['z'][1] + 1e-6))
        return inside & (z >= self.floor[i, j] - 1e-6) & (z <= self.ceiling[i, j] + 1e-6)

    def segment_free(self, a, b):
        return bool(self.free(segment_samples(a, b)).all())

    def segments_free(self, a, b):
        """Vectorised check of many segments a[k] -> b[k] (equal lengths not required)."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        n = np.maximum(np.ceil(np.linalg.norm(b - a, axis=1) / SAMPLE_STEP).astype(int), 1)
        nmax = int(n.max())
        t = np.arange(nmax + 1)[None, :] / n[:, None]                 # (k, nmax+1), > 1 beyond each segment's end
        t = np.minimum(t, 1.0)
        pts = a[:, None, :] + t[..., None] * (b - a)[:, None, :]
        return self.free(pts).all(axis=1)


class Airspace:
    """Lattice graph. Attributes: xyz (N, 3) node positions; ijk (N, 3) lattice indices; src, dst (E,) directed edges
    sorted by src; und (E,) index of the undirected edge; mid (Eu, 3) undirected-edge midpoints; csr_indptr."""

    def __init__(self, heights, wind_valid=None, region=REGION):
        """wind_valid(points (M,3)) -> bool (M,): True where every CFD field used has a value. `region` is a
        smaller box only in tests."""
        self.clear = Clearance(heights, region)
        gx = np.arange(region['x'][0], region['x'][1] + 1e-6, SPACING[0])
        gy = np.arange(region['y'][0], region['y'][1] + 1e-6, SPACING[1])
        gz = np.arange(region['z'][0], region['z'][1] + 1e-6, SPACING[2])
        self.axes = (gx, gy, gz)
        I, J, K = np.meshgrid(np.arange(len(gx)), np.arange(len(gy)), np.arange(len(gz)), indexing='ij')
        ijk = np.column_stack([I.ravel(), J.ravel(), K.ravel()])
        xyz = np.column_stack([gx[ijk[:, 0]], gy[ijk[:, 1]], gz[ijk[:, 2]]])
        ok = self.clear.free(xyz)
        if wind_valid is not None:
            ok[ok] = wind_valid(xyz[ok])
        ijk, xyz = ijk[ok], xyz[ok]
        shape = (len(gx), len(gy), len(gz))
        lookup = np.full(shape, -1, dtype=np.int64)
        lookup[tuple(ijk.T)] = np.arange(len(ijk))

        a_list, b_list = [], []
        for off in OFFSETS:
            nb = ijk + off
            inb = np.all((nb >= 0) & (nb < shape), axis=1)
            a = np.flatnonzero(inb)
            b = lookup[tuple(nb[inb].T)]
            keep = b >= 0
            a, b = a[keep], b[keep]
            free = self.clear.segments_free(xyz[a], xyz[b])
            a, b = a[free], b[free]
            if wind_valid is not None and len(a):
                good = wind_valid(0.5 * (xyz[a] + xyz[b]))
                a, b = a[good], b[good]
            a_list.append(a)
            b_list.append(b)
        ua, ub = np.concatenate(a_list), np.concatenate(b_list)

        # keep the largest connected component
        n = len(xyz)
        g = csr_matrix((np.ones(len(ua)), (ua, ub)), shape=(n, n))
        _, label = connected_components(g, directed=False)
        main = label == np.argmax(np.bincount(label))
        new = np.full(n, -1, dtype=np.int64)
        new[main] = np.arange(main.sum())
        keep = main[ua] & main[ub]
        ua, ub = new[ua[keep]], new[ub[keep]]
        self.ijk, self.xyz = ijk[main], xyz[main]
        self.lookup = np.full(shape, -1, dtype=np.int64)
        self.lookup[tuple(self.ijk.T)] = np.arange(len(self.ijk))

        self.mid = 0.5 * (self.xyz[ua] + self.xyz[ub])
        src = np.concatenate([ua, ub])
        dst = np.concatenate([ub, ua])
        und = np.concatenate([np.arange(len(ua)), np.arange(len(ua))])
        order = np.lexsort((dst, src))
        self.src, self.dst, self.und = src[order], dst[order], und[order]
        self.indptr = np.concatenate([[0], np.cumsum(np.bincount(self.src, minlength=len(self.xyz)))])
        vec = self.xyz[self.dst] - self.xyz[self.src]
        self.length = np.linalg.norm(vec, axis=1)
        self.direction = vec / self.length[:, None]

    @property
    def n_nodes(self):
        return len(self.xyz)

    def matrix(self, cost):
        """CSR matrix with the given directed edge costs (edge order of self.src/self.dst). inf removes an edge."""
        cost = np.asarray(cost, float)
        data = np.where(np.isfinite(cost), cost, 0.0)          # real costs are > 0; zeros are dropped below
        m = csr_matrix((data, self.dst.copy(), self.indptr.copy()), shape=(self.n_nodes, self.n_nodes))
        m.eliminate_zeros()
        return m

    def node_at(self, x, y, z):
        i = [int(round((v - ax[0]) / s)) for v, ax, s in zip((x, y, z), self.axes, SPACING)]
        if any(k < 0 or k >= len(ax) for k, ax in zip(i, self.axes)):
            return -1
        return int(self.lookup[tuple(i)])

    def lowest_node(self, x, y):
        """Lowest graph node in the column above (x, y), or -1."""
        i = int(round((x - self.axes[0][0]) / SPACING[0]))
        j = int(round((y - self.axes[1][0]) / SPACING[1]))
        if not (0 <= i < len(self.axes[0]) and 0 <= j < len(self.axes[1])):
            return -1
        col = self.lookup[i, j]
        hit = np.flatnonzero(col >= 0)
        return int(col[hit[0]]) if len(hit) else -1

    def candidate_sites(self):
        """Take-off/landing sites on lattice columns: open ground (quay level, no building or water within 10 m)
        and flat roofs (height >= 8 m, every cell within 10 m within 0.5 m of the roof height)."""
        h = self.clear.h
        r = int(round(CLEARANCE_H / self.clear.cell))
        yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
        disc = (xx**2 + yy**2) <= r * r
        hmax = ndimage.maximum_filter(h, footprint=disc, mode='nearest')
        hmin = ndimage.minimum_filter(h, footprint=disc, mode='nearest')
        sites = []
        for x in self.axes[0]:
            for y in self.axes[1]:
                i, j = self.clear.cells(x, y)
                hv, hi, lo = h[i, j], hmax[i, j], hmin[i, j]
                if GROUND_LEVEL - 0.5 <= lo and hi <= GROUND_LEVEL + 0.5:
                    kind = 'ground'
                elif hv >= 8.0 and hi - lo <= 1.0:
                    kind = 'roof'
                else:
                    continue
                node = self.lowest_node(x, y)
                if node >= 0:
                    sites.append(dict(x=float(x), y=float(y), ground_z=float(hv), kind=kind, node=node))
        return sites
