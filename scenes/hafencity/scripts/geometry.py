"""Hamburg HafenCity: PALM static driver -> closed 2 m column STL for snappyHexMesh.

Usage (needs numpy + h5py):
    scenes/hafencity/.venv-local/bin/python -I scenes/hafencity/scripts/geometry.py OUT_DIR

Reads the 1 m `buildings_3d` mask, crops frame x[3300,5600] y[400,2150]
(PALM frame, wind along +x), removes solids with x < 3450 and within 16 m of the other crop edges (the upstream
roughness fetch is represented by the inlet profile and a rough ground
patch instead), takes the max height of each 2x2 block and writes
OUT_DIR/city.stl (binary) plus OUT_DIR/height2m.npy (cell heights, shape
[ny, nx], 0 = no solid).  Solids run from z=-1 up to H, so the STL is a
closed oriented surface; lattice corners carry every neighbouring height as a
vertex, so vertical edges are conforming (no T-junctions).  Equal-height runs
are not merged, because merging would reintroduce T-junctions.
"""
import math
import sys
from collections import Counter
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
STATIC = HERE.parent / 'data/extracted/valm05_v02_input/valm05_v02_static'
X0, X1, Y0, Y1, XSOLID, DX, ZBOT = 3300, 5600, 400, 2150, 3450, 2, -1.
# Surface shifted by a fraction of a metre so its walls never coincide with base-grid cell faces
# (coincident faces produce baffle faces and disconnected regions in snappyHexMesh).
SHIFT = (0.37, 0.23)
MARGIN = 16      # no solids within this distance of the crop edge, so the surface never touches the domain boundary


def load_heights(static=STATIC):
    with h5py.File(static, 'r') as f:
        z = f['z'][:]
        b = f['buildings_3d'][:, Y0:Y1, X0:X1]       # 1 m cells, index = coordinate - 0.5
    solid = b == 1
    top = solid.shape[0] - 1 - np.argmax(solid[::-1], axis=0)
    h = np.where(solid.any(axis=0), z[top] + 0.5, 0.).astype(np.float32)
    ny, nx = h.shape[0] // DX, h.shape[1] // DX
    h2 = h.reshape(ny, DX, nx, DX).max(axis=(1, 3))
    m = MARGIN // DX
    h2[:, : (XSOLID - X0) // DX] = 0.
    h2[:, -m:] = 0.
    h2[:m] = 0.
    h2[-m:] = 0.
    return fill_pinches(h2)


# Wind-tunnel turntable: circular quay platform, found by a least-squares circle fit to the rim of the platform
# (outer boundary of the large connected solid area, left and upper arcs) in the full 6000 x 2880 m static driver.
TURNTABLE_CENTRE, TURNTABLE_RADIUS = (4350., 1400.), 880.
YT = 2300        # crop top for the turntable source (disc reaches y = 2280)
Y1_ATLAS = 2400  # atlas runs: height grid / domain top, symmetric about the disc centre (120 m clearance each side)


def load_heights_turntable(from_deg, wind_ref_deg=110., centre=TURNTABLE_CENTRE, radius=TURNTABLE_RADIUS, static=STATIC):
    """Heights (2 m cells, run frame, same grid as load_heights) of the solids inside the turntable disc, rotated about
    its centre by -alpha, alpha = wind_ref_deg - from_deg (counter-clockwise positive), so a wind from `from_deg`
    blows along +x.  Each 2 m cell takes the maximum over 4 x 4 sub-samples read from the 1 m mask.
    The grid covers y Y0..Y1_ATLAS (the atlas domain), x X0..X1.
    Returns (h2, info); solids outside the domain margins are dropped as in load_heights and counted in info."""
    alpha = math.radians(wind_ref_deg - from_deg)
    ca, sa = math.cos(alpha), math.sin(alpha)
    with h5py.File(static, 'r') as f:
        z = f['z'][:]
        b = f['buildings_3d'][:, Y0:YT, X0:X1]
    solid = b == 1
    top = solid.shape[0] - 1 - np.argmax(solid[::-1], axis=0)
    h1 = np.where(solid.any(axis=0), z[top] + 0.5, 0.).astype(np.float32)
    del b, solid
    ny, nx = (Y1_ATLAS - Y0) // DX, (X1 - X0) // DX
    xc = X0 + DX * (np.arange(nx) + 0.5)
    yc = Y0 + DX * (np.arange(ny) + 0.5)
    off = (np.arange(4) - 1.5) * DX / 4
    h2 = np.zeros((ny, nx), np.float32)
    for oy in off:
        for ox in off:
            xr, yr = xc[None, :] + ox, yc[:, None] + oy                  # run-frame sample points
            dx, dy = xr - centre[0], yr - centre[1]
            xs, ys = centre[0] + ca * dx - sa * dy, centre[1] + sa * dx + ca * dy      # source = centre + R(alpha)(p - centre)
            ix, iy = np.floor(xs - X0).astype(int), np.floor(ys - Y0).astype(int)
            ok = (dx ** 2 + dy ** 2 <= radius ** 2) & (ix >= 0) & (ix < h1.shape[1]) & (iy >= 0) & (iy < h1.shape[0])
            v = np.where(ok, h1[np.clip(iy, 0, h1.shape[0] - 1), np.clip(ix, 0, h1.shape[1] - 1)], 0.)
            h2 = np.maximum(h2, v)
    solid_before = h2 > 0
    m = MARGIN // DX
    h2[:, : (XSOLID - X0) // DX] = 0.
    h2[:, -m:] = 0.
    h2[:m] = 0.
    h2[-m:] = 0.
    clipped = int(solid_before.sum() - (h2 > 0).sum())
    info = dict(solid_cells_before_clip=int(solid_before.sum()), solid_cells_clipped_at_domain_margins=clipped)
    return fill_pinches(h2), info


def fill_pinches(h):
    """Raise the taller gap cell where two diagonal columns touch along a vertical edge above both
    gap cells (non-manifold edge, a zero-width passage that breaks snappyHexMesh's region logic)."""
    h = h.copy()
    n = 0
    while True:
        a, b, c, d = h[:-1, :-1], h[:-1, 1:], h[1:, :-1], h[1:, 1:]
        changed = 0
        for p, q, r, s in ((a, d, b, c), (b, c, a, d)):          # diagonal pair (p, q), gap pair (r, s)
            bad = np.minimum(p, q) > np.maximum(r, s)
            for j, i in zip(*np.nonzero(bad)):
                top = min(p[j, i], q[j, i])
                (rj, ri) = _cell(r, s, a, b, c, d, j, i)
                h[rj, ri] = top
                changed += 1
            if changed:
                break
        if not changed:
            return h
        n += changed


def _cell(r, s, a, b, c, d, j, i):
    """Lattice index of the taller of the gap cells r, s at corner block (j, i)."""
    pos = {id(a): (j, i), id(b): (j, i + 1), id(c): (j + 1, i), id(d): (j + 1, i + 1)}
    return pos[id(r)] if r[j, i] >= s[j, i] else pos[id(s)]


def build(h2):
    ny, nx = h2.shape
    he = np.where(h2 > 0, h2, ZBOT).astype(np.float64)
    pad = np.full((ny + 2, nx + 2), ZBOT)
    pad[1:-1, 1:-1] = he
    verts, vid = [], {}

    def v(i, j, z):
        k = (i, j, z)
        n = vid.get(k)
        if n is None:
            n = vid[k] = len(verts)
            verts.append((X0 + DX * i + SHIFT[0], Y0 + DX * j + SHIFT[1], z))
        return n

    # heights present at each lattice corner (i, j) = the 4 cells around it
    def levels(i, j):
        c = pad[j:j + 2, i:i + 2]            # cells (i-1..i, j-1..j) in padded coordinates
        return sorted(set(c.ravel().tolist()))

    tris = []
    sj, si = np.nonzero(h2 > 0)
    for j, i in zip(sj.tolist(), si.tolist()):
        H = float(he[j, i])
        a, b, c, d = v(i, j, H), v(i + 1, j, H), v(i + 1, j + 1, H), v(i, j + 1, H)
        tris += [(a, b, c), (a, c, d)]                       # top, normal +z
        a, b, c, d = v(i, j, ZBOT), v(i + 1, j, ZBOT), v(i + 1, j + 1, ZBOT), v(i, j + 1, ZBOT)
        tris += [(a, c, b), (a, d, c)]                       # bottom, normal -z

    def wall(p, q, zlo, zhi, flip):
        """Strip between vertical chains at corners p and q for z in [zlo, zhi]."""
        lp = [z for z in levels(*p) if zlo <= z <= zhi]
        lq = [z for z in levels(*q) if zlo <= z <= zhi]
        i = k = 0
        while i < len(lp) - 1 or k < len(lq) - 1:
            if k == len(lq) - 1 or (i < len(lp) - 1 and lp[i + 1] <= lq[k + 1]):
                t = (v(*p, lp[i]), v(*q, lq[k]), v(*p, lp[i + 1]))
                i += 1
            else:
                t = (v(*p, lp[i]), v(*q, lq[k]), v(*q, lq[k + 1]))
                k += 1
            tris.append(t[::-1] if flip else t)

    # +x/-x faces: between cell (i-1,j) and (i,j); +y/-y faces: between (i,j-1) and (i,j)
    for j in range(ny):
        for i in range(nx + 1):
            lo, hi = pad[j + 1, i], pad[j + 1, i + 1]
            if lo != hi and max(lo, hi) > 0:
                # wall at x=i between cells; normal points to the lower side
                wall((i, j), (i, j + 1), min(lo, hi), max(lo, hi), flip=lo < hi)
    for j in range(ny + 1):
        for i in range(nx):
            lo, hi = pad[j, i + 1], pad[j + 1, i + 1]
            if lo != hi and max(lo, hi) > 0:
                wall((i, j), (i + 1, j), min(lo, hi), max(lo, hi), flip=lo > hi)
    return np.array(verts, dtype=np.float64), np.array(tris, dtype=np.int64)


def check(vx, tr):
    """Closed, consistently oriented, enclosed volume > 0."""
    e = np.concatenate([tr[:, [0, 1]], tr[:, [1, 2]], tr[:, [2, 0]]])
    c = Counter(map(tuple, e.tolist()))
    unmatched = sum(1 for (a, b), n in c.items() if c.get((b, a), 0) != n)
    multi = sum(1 for n in c.values() if n > 1)
    p = vx[tr]
    vol = np.einsum('ij,ij->i', p[:, 0], np.cross(p[:, 1], p[:, 2])).sum() / 6
    degenerate = int((np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1) < 1e-9).sum())
    return dict(directed_edges_without_reverse=unmatched, edges_used_more_than_once=multi,
                degenerate_triangles=degenerate, signed_volume_m3=float(vol))


def write_stl(path, vx, tr):
    p = vx[tr].astype('<f4')
    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)
    rec = np.zeros(len(tr), dtype=[('n', '<f4', 3), ('v', '<f4', (3, 3)), ('a', '<u2')])
    rec['n'], rec['v'] = n, p
    with open(path, 'wb') as f:
        f.write(b'hafencity columns'.ljust(80, b' '))
        f.write(np.uint32(len(tr)).tobytes())
        f.write(rec.tobytes())


def main(out, h2=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if h2 is None:
        h2 = load_heights()
    np.save(out / 'height2m.npy', h2)
    vx, tr = build(h2)
    write_stl(out / 'city.stl', vx, tr)
    info = dict(cells=int(h2.size), solid_cells=int((h2 > 0).sum()), max_height_m=float(h2.max()),
                vertices=len(vx), triangles=len(tr), **check(vx, tr))
    print(info)
    if info['directed_edges_without_reverse'] or info['edges_used_more_than_once'] or info['signed_volume_m3'] <= 0:
        raise RuntimeError(f'City STL is not a closed, outward-facing surface: {info}')
    return info


if __name__ == '__main__':
    main(sys.argv[1])
