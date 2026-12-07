"""Step 4: the map → wind dataset for training.

Each CFD sample (data/wind/ds_<tile>_r<rot>.npz) becomes one pair, put in the CANONICAL frame where the wind always
blows along +x:
    input   x (2, 128, 128): surface height / 64 m, building footprint (surface above ground + 0.5 m)
    target  y (12, 128, 128): u, v, w / U_ref at 15, 30, 45, 60 m (channel = 3 * plane + component)
    mask    m (12, 128, 128): 1 where the point is in the air, 0 inside buildings (excluded from the loss)
The tile and its wind are turned with the same rotation the CFD used (case.rot2 on cell centres), so geometry and
vectors cannot get out of step. Augmentation (training only): mirror across the wind axis (y -> -y, v -> -v), an exact
symmetry of the steady flow with a flat inflow, which doubles the data for free.
Splits come from the radio team's index.json: train / val / test (in-distribution) and ood (held-out families).
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TILES = HERE / 'data/tiles'
WIND = HERE / 'data/wind'
N, HALF = 128, 64.0


def _rot_index(k):
    """Index map so that out[iy', ix'] = a[iy, ix] where (x', y') = rot2((x, y), k) on the cell centres."""
    c = np.arange(N) - HALF + 0.5
    X, Y = np.meshgrid(c, c)
    cs, sn = [(1, 0), (0, 1), (-1, 0), (0, -1)][k % 4]
    Xr, Yr = cs * X - sn * Y, sn * X + cs * Y
    jx = np.rint(Xr + HALF - 0.5).astype(int)
    jy = np.rint(Yr + HALF - 0.5).astype(int)
    iy, ix = np.mgrid[0:N, 0:N]
    src_y, src_x = np.empty((N, N), int), np.empty((N, N), int)
    src_y[jy, jx], src_x[jy, jx] = iy, ix
    return src_y, src_x


ROT = [_rot_index(k) for k in range(4)]


def to_canonical(height, wind, rot):
    """Turn a tile-frame sample into the frame where the wind blows along +x (the CFD run frame)."""
    sy, sx = ROT[rot % 4]
    h = height[sy, sx]
    w = wind[:, sy, sx, :].copy()
    cs, sn = [(1, 0), (0, 1), (-1, 0), (0, -1)][rot % 4]
    u, v = w[..., 0].copy(), w[..., 1].copy()
    w[..., 0], w[..., 1] = cs * u - sn * v, sn * u + cs * v
    return h, w


def make_pair(height, terrain, wind, rot):
    h, w = to_canonical(height, wind, rot)
    t, _ = to_canonical(terrain, wind, rot)
    x = np.stack([h / 64.0, (h > t + 0.5).astype(np.float32)]).astype(np.float32)
    m = np.isfinite(w[..., 0])                                       # (4, 128, 128)
    y = np.nan_to_num(np.moveaxis(w, -1, 1).reshape(12, N, N)).astype(np.float32)
    mask = np.repeat(m[:, None], 3, 1).reshape(12, N, N).astype(np.float32)
    return x, y, mask


def mirror(x, y, mask):
    """Mirror across the wind axis: flip rows (y -> -y) and negate v."""
    x, y, mask = x[:, ::-1].copy(), y[:, ::-1].copy(), mask[:, ::-1].copy()
    y[1::3] *= -1
    return x, y, mask


def load(prefix='ds_', names=None):
    """Finished samples as arrays per split: dict split -> (X, Y, M, names). `names` freezes the sample list (a sweep
    must train every model on the same data while production keeps adding samples)."""
    idx = {s['name']: s for s in json.loads((TILES / 'index.json').read_text())}
    out = {}
    for f in sorted(WIND.glob(f'{prefix}*.npz')):
        name = f.stem
        if names is not None and name not in names:
            continue
        tile = json.loads(f.with_suffix('.json').read_text())['tile']
        d = np.load(f)
        hm = np.load(TILES / tile / 'height_map.npz')
        x, y, m = make_pair(hm['surface'], hm['terrain'], d['wind'], int(d['rot']))
        split = idx[tile]['split']
        out.setdefault(split, ([], [], [], []))
        for lst, val in zip(out[split], (x, y, m, name)):
            lst.append(val)
    return {k: (np.stack(a), np.stack(b), np.stack(c), d) for k, (a, b, c, d) in out.items()}


if __name__ == '__main__':
    data = load()
    for k, (X, Y, M, names) in data.items():
        print(k, X.shape, f'air fraction {M.mean():.3f}')
