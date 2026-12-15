"""The two maps a planner needs, each behind one interface so that a better source can replace it later.

Radio:  hearing(tile, altitude) -> (positions (n, 3) in m, path gain (n, 128, 128) in dB), one map per possible transmitter.
        By reciprocity this is also the map of where the drone hears that transmitter.
Wind:   wind(tile, altitude, direction) -> (128, 128, 3) in m/s (u, v, w in the tile frame), NaN inside buildings.
        direction = quarter turns as in windtiles: 0 blows along +x, 1 along -y, 2 along -x, 3 along +y.
"""
from pathlib import Path

import numpy as np
from scipy import ndimage

import tiles

# radio stand-in
FSPL_1M_DB = 40.05                  # free-space path loss at 1 m and 2.4 GHz, dB
NO_SIGNAL_DB = -150.0               # floor of the ray-traced maps
SHADOW_DB = 25.0                    # loss in shadow, chosen on 45 test tiles to agree best with the traced maps at -104 dB

# wind
U_REF, Z_REF, Z0 = 8.0, 60.0, 0.1   # m/s at 60 m (the value of rl/headroom.py); roughness as in windtiles/case.py
CFD_DIR = Path(__file__).resolve().parents[1] / 'windtiles/data/wind'
DIRECTIONS = np.array([(1, 0), (0, -1), (-1, 0), (0, 1)], float)


def line_of_sight(tile, altitude, positions=None, shadow_db=None):
    """STAND-IN radio map for a weak transmitter: free-space loss where the straight line clears every building (checked every metre).
    Blocked cells get no signal; with shadow_db they get free-space loss minus that many dB instead."""
    src = tile.sources if positions is None else positions
    X, Y = np.meshgrid(tiles.AXIS, tiles.AXIS)
    gain = np.empty((len(src), tiles.N, tiles.N))
    for k, (sx, sy, sz) in enumerate(src):
        flat = np.hypot(X - sx, Y - sy)
        n = int(np.ceil(np.hypot(flat.max(), altitude)))
        clear = np.ones(flat.shape, bool)
        for t in (np.arange(n) + 0.5) / n:
            clear &= tile.surface[tiles.cell(sy + t * (Y - sy)), tiles.cell(sx + t * (X - sx))] < sz + t * (altitude - sz)
        free_space = -FSPL_1M_DB - 20 * np.log10(np.hypot(flat, altitude - sz))
        gain[k] = np.where(clear, free_space, NO_SIGNAL_DB if shadow_db is None else free_space - shadow_db)
    return src, gain


def shadow_loss(tile, altitude, positions=None):
    """STAND-IN radio map for a strong transmitter: blocked cells lose SHADOW_DB instead of everything."""
    return line_of_sight(tile, altitude, positions, SHADOW_DB)


def ray_traced(tile, altitude, split='test'):
    """The radio group's own maps: only 3 of the 24 candidates of each tile."""
    return tiles.traced(tile.name, altitude, split)


def log_law(tile, altitude, direction, u_ref=U_REF):
    """STAND-IN wind, what a forecast gives: one speed everywhere, log-law profile over height, no building effect."""
    speed = u_ref * np.log((altitude + Z0) / Z0) / np.log((Z_REF + Z0) / Z0)
    w = np.zeros((tiles.N, tiles.N, 3))
    w[..., :2] = speed * DIRECTIONS[direction]
    w[tile.surface >= altitude] = np.nan
    return w


def cfd_file(name, direction, folder=CFD_DIR, prefix='ds_'):
    return Path(folder) / f'{prefix}{name}_r{direction}.npz'


def cfd(tile, altitude, direction, u_ref=U_REF, folder=CFD_DIR, prefix='ds_'):
    """Henry's CFD wind of one tile (windtiles/extract.py), u / U_ref scaled to u_ref. Not on every machine."""
    with np.load(cfd_file(tile.name, direction, folder, prefix)) as d:
        plane = int(np.flatnonzero(d['planes_m'] == altitude)[0])
        return d['wind'][plane].astype(float) * u_ref


RADIOS = {'line_of_sight': line_of_sight, 'shadow_loss': shadow_loss}
WINDS = {'log_law': log_law, 'cfd': cfd}


class WindMap:
    """One horizontal wind plane in the form scenes/planner/flight.py expects: velocity(points, ...) -> (wind, status).
    Cells without a value (inside buildings) take the nearest valid one, so a stray gap beside a wall cannot break a
    flight; run.py counts such gaps in the legal airspace."""

    def __init__(self, field):
        self.missing = np.isnan(field).any(-1)
        near = ndimage.distance_transform_edt(self.missing, return_distances=False, return_indices=True)
        self.field = field[tuple(near)]

    def velocity(self, pts, *_):
        return self.field[tiles.cell(pts[:, 1]), tiles.cell(pts[:, 0])], None
