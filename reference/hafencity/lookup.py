"""Wind at arbitrary points of the HafenCity city frame, from the CFD lookup grids or from a weather-station profile.

Frame ("city frame" = PALM frame): +x points to compass bearing 290 deg, +y to 200 deg, z is metres above water level.
Wind FROM compass direction `from_deg` blows toward bearing b = from_deg + 180; its unit vector in the frame is
(cos t, sin t) with t = -radians(b - 290); from 110 deg this is +x.

Three models share one signature, velocity(points (N,3), u_ref, from_deg) -> (U (N,3) float64, status (N,) int8):
    CityWind     trilinear lookup of the CFD runs exported by scripts/export_lookup.py (field scaled by u_ref / 10)
    StationWind  horizontally uniform log-law profile, as measured at a weather station (no buildings)
    ZeroWind     no wind
status: 0 = CFD value, 1 = outside the grid (value from the inflow log-law profile), 2 = no value (inside a solid,
below z = 0, a NaN grid corner, or outside the turntable disc of an atlas lookup; U = NaN). ZeroWind and StationWind
return 0 everywhere.

CLI:  python reference/hafencity/lookup.py query <from_deg> <x> <y> <z> --u-ref 7 [--directory reference/hafencity/lookup/ms-m2]
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'scripts'))
KAPPA, U_REF_CFD, Z_REF = 0.41, 10.0, 54.75
DEFAULT_DIRECTORY = HERE / 'lookup' / 'ms-m2'


def wind_unit_vector(from_deg):
    """Unit vector (x, y) in the city frame of the direction the wind blows toward, for wind from `from_deg`."""
    theta = -math.radians(from_deg + 180.0 - 290.0)
    return np.array([math.cos(theta), math.sin(theta)])


def _points(points):
    p = np.asarray(points, dtype=float)
    if p.ndim == 1:
        p = p[None, :]
    if p.ndim != 2 or p.shape[1] != 3:
        raise ValueError('points must have shape (N, 3)')
    return p


class StationWind:
    """Log-law profile u*/kappa ln((z - d + z0)/z0) for z > d (0 below), scaled to u_ref at z = 54.75 m."""

    def __init__(self, z0=None, d=None):
        if z0 is None or d is None:
            import prepare
            fit = prepare.fit_inflow()                     # the fit of the CFD inflow (z0 0.66 m, d 5.9 m)
            z0, d = fit['z0_m'] if z0 is None else z0, fit['d_m'] if d is None else d
        self.z0, self.d = float(z0), float(d)
        self._ref = math.log((Z_REF - self.d + self.z0) / self.z0)

    def speed(self, z, u_ref):
        z = np.asarray(z, float)
        above = z > self.d
        shape = np.log(np.where(above, z - self.d + self.z0, 1.0) / self.z0) / self._ref
        return np.where(above, u_ref * shape, 0.0)

    def velocity(self, points, u_ref, from_deg):
        p = _points(points)
        s = self.speed(p[:, 2], u_ref)
        e = wind_unit_vector(from_deg)
        U = np.column_stack([s * e[0], s * e[1], np.zeros(len(p))])
        return U, np.zeros(len(p), dtype=np.int8)


class ZeroWind:
    def velocity(self, points, u_ref, from_deg):
        p = _points(points)
        return np.zeros((len(p), 3)), np.zeros(len(p), dtype=np.int8)


class CityWind:
    def __init__(self, fields):
        self.fields = fields                                 # {from_deg: dict(x, y, z, U, meta)}
        self.directions = tuple(sorted(fields))
        self.inflow = StationWind()

    @classmethod
    def load(cls, directory):
        fields = {}
        for f in sorted(Path(directory).glob('D*.npz')):
            with np.load(f) as d:
                meta = json.loads(str(d['meta']))
                fields[float(meta['from_deg'])] = dict(x=d['x'].astype(float), y=d['y'].astype(float), z=d['z'].astype(float),
                                                      U=d['U'], meta=meta)
        if not fields:
            raise FileNotFoundError(f'No D*.npz lookup files in {directory}')
        return cls(fields)

    def _field(self, from_deg):
        for k, f in self.fields.items():
            if abs(k - from_deg) < 1e-6:
                return f
        raise ValueError(f'No lookup for wind from {from_deg} deg; available: {self.directions}')

    def velocity(self, points, u_ref, from_deg):
        f = self._field(from_deg)
        p = _points(points)
        x, y, z, U = f['x'], f['y'], f['z'], f['U']
        out = np.full((len(p), 3), np.nan)
        status = np.full(len(p), 2, dtype=np.int8)
        eps = 1e-9
        inside = ((p[:, 0] >= x[0] - eps) & (p[:, 0] <= x[-1] + eps) & (p[:, 1] >= y[0] - eps) & (p[:, 1] <= y[-1] + eps)
                  & (p[:, 2] >= z[0] - eps) & (p[:, 2] <= z[-1] + eps))
        below = p[:, 2] < 0
        far = ~inside & ~below
        if far.any():
            out[far], _ = self.inflow.velocity(p[far], u_ref, from_deg)
            status[far] = 1
        if inside.any():
            q = p[inside]
            idx, w = [], []
            for a, ax in enumerate((x, y, z)):
                i = np.clip(np.searchsorted(ax, q[:, a], side='right') - 1, 0, len(ax) - 2)
                idx.append(i)
                w.append(np.clip((q[:, a] - ax[i]) / (ax[i + 1] - ax[i]), 0.0, 1.0))
            acc = np.zeros((len(q), 3))
            for dx in (0, 1):
                for dy in (0, 1):
                    for dz in (0, 1):
                        wt = (w[0] if dx else 1 - w[0]) * (w[1] if dy else 1 - w[1]) * (w[2] if dz else 1 - w[2])
                        acc += wt[:, None] * U[idx[0] + dx, idx[1] + dy, idx[2] + dz].astype(float)   # NaN corner -> NaN
            ok = ~np.isnan(acc).any(axis=1)
            sub = np.full((len(q), 3), np.nan)
            sub[ok] = acc[ok] * (u_ref / f['meta'].get('U_ref', U_REF_CFD))
            out[inside] = sub
            status[inside] = np.where(ok, 0, 2).astype(np.int8)
        t = f['meta'].get('turntable')
        if t:                       # atlas run: the city was simulated only inside the turntable disc, so no value outside
            c = t['centre_xy']
            off = np.hypot(p[:, 0] - c[0], p[:, 1] - c[1]) > t['radius_m']
            out[off], status[off] = np.nan, 2
        return out, status


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    q = sub.add_parser('query', help='wind at one point')
    q.add_argument('from_deg', type=float)
    q.add_argument('x', type=float)
    q.add_argument('y', type=float)
    q.add_argument('z', type=float)
    q.add_argument('--u-ref', type=float, default=10.0, help='reference speed at 54.75 m (default 10)')
    q.add_argument('--directory', default=str(DEFAULT_DIRECTORY))
    a = ap.parse_args()
    u, s = CityWind.load(a.directory).velocity([[a.x, a.y, a.z]], a.u_ref, a.from_deg)
    print(json.dumps(dict(U=u[0].tolist(), speed=float(np.linalg.norm(u[0])), status=int(s[0]),
                          status_meaning={0: 'CFD', 1: 'outside grid, inflow profile', 2: 'no value'}[int(s[0])])))


if __name__ == '__main__':
    main()
