"""Mean wind around the SWiFT V27 turbine for any hub speed and wind direction.

The fields come from steady realizable k-epsilon actuator-disk runs over flat ground (see
scripts/export_lookup.py). Each run is stored in the turbine frame: origin on the
ground below the rotor centre, x downstream, z up, y = z cross x. A query rotates
the points into that frame for the requested wind direction, interpolates, and
rotates the velocity back to east-north-up.

    python3 scenes/turbine/lookup.py query 0 0 -100 32 --speed 8.7
"""
import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TOWER_RADIUS_M = 1.2    # v3 AeroDyn tower base diameter 2.4 m (conservative over the full height)
TOWER_TOP_M = 31.0
DISK_HALF_THICKNESS_M = 3.375   # actuator source region is D/4 thick, centred on the hub

CFD, INFLOW, NO_VALUE = 0, 1, 2


class SwiftWind:
    hub_enu = (0.0, 0.0, 32.1)

    def __init__(self, runs):
        runs = sorted(runs, key=lambda r: r['speed'])
        first = runs[0]
        for run in runs[1:]:
            for key in 'xyz':
                if not np.array_equal(run[key], first[key]):
                    raise ValueError('All lookup runs must share one grid.')
        for run in runs:
            # Speed blending multiplies every run by its weight, so a NaN in any run would leak into all queries.
            if not (np.isfinite(run['U']).all() and np.isfinite(run['inflow_U']).all()):
                raise ValueError(f"Lookup run at {run['speed']} m/s contains missing values; re-export it.")
        self.x, self.y, self.z = first['x'], first['y'], first['z']
        self.speeds = tuple(r['speed'] for r in runs)
        self.fields = [r['U'] for r in runs]
        self.inflow = [(r['inflow_z'], r['inflow_U']) for r in runs]
        self.meta = [r['meta'] for r in runs]
        self.rotor_radius = first['meta']['rotor_D_m']/2

    @classmethod
    def load(cls, directory=None):
        directory = Path(directory) if directory is not None else HERE/'lookup'
        runs = []
        for path in sorted(directory.glob('U*.npz')):
            with np.load(path) as data:
                meta = json.loads(str(data['meta']))
                # Prepend the no-slip ground value so the inflow profile reaches z = 0.
                inflow_z = np.concatenate([[0.], data['inflow_z'].astype(float)])
                inflow_U = np.vstack([np.zeros((1, 3)), data['inflow_U'].astype(float)])
                runs.append(dict(speed=float(meta['hub_speed_m_s']), meta=meta,
                                 x=data['x'].astype(float), y=data['y'].astype(float), z=data['z'].astype(float),
                                 U=data['U'].astype(float), inflow_z=inflow_z, inflow_U=inflow_U))
        if not runs:
            raise FileNotFoundError(f'No U*.npz lookup files in {directory}')
        return cls(runs)

    def velocity(self, points_enu, hub_speed, from_deg):
        """points_enu: (N,3) east, north, up metres, turbine tower base at (0,0,0).
        hub_speed: m/s, linearly interpolated between available runs; ValueError outside range.
        from_deg: meteorological FROM direction (0 = wind from north, blowing south; 90 = from east).
        The rotor yaws into the wind, so the field is the turbine-frame field rotated.
        Returns (U_enu (N,3) m/s float64, status (N,) int8): 0 = CFD interpolated (trilinear),
        1 = outside CFD box -> undisturbed inflow profile (interpolated in z), 2 = no value (below ground,
        inside rotor/tower solid, or NaN): U is NaN."""
        p = np.atleast_2d(np.asarray(points_enu, dtype=float))
        if p.shape[1] != 3:
            raise ValueError('points_enu must have shape (N, 3).')
        weights = self._speed_weights(float(hub_speed))
        theta = np.radians(from_deg)
        ex = np.array([-np.sin(theta), -np.cos(theta), 0.])    # downstream
        ey = np.array([-ex[1], ex[0], 0.])                      # z cross x
        ez = np.array([0., 0., 1.])
        x, y, z = p @ ex, p @ ey, p[:, 2]

        inside = ((x >= self.x[0]) & (x <= self.x[-1]) & (y >= self.y[0]) & (y <= self.y[-1])
                  & (z >= 0) & (z <= self.z[-1]))
        local = np.zeros((len(p), 3))
        for i, w in weights:
            local[inside] += w*self._trilinear(self.fields[i], x[inside], y[inside], z[inside])
            heights, profile = self.inflow[i]
            outside = ~inside
            local[outside] += w*np.column_stack([np.interp(z[outside], heights, profile[:, k]) for k in range(3)])
        status = np.where(inside, CFD, INFLOW).astype(np.int8)

        tower = (np.hypot(p[:, 0], p[:, 1]) <= TOWER_RADIUS_M) & (z <= TOWER_TOP_M)
        disk = (np.abs(x) <= DISK_HALF_THICKNESS_M) & (np.hypot(y, z-self.hub_enu[2]) <= self.rotor_radius)
        blocked = (z < 0) | tower | disk | ~np.isfinite(local).all(1)
        status[blocked] = NO_VALUE
        local[blocked] = np.nan
        return local @ np.vstack([ex, ey, ez]), status

    def _speed_weights(self, speed):
        low, high = self.speeds[0], self.speeds[-1]
        if not np.isfinite(speed) or not low-1e-9 <= speed <= high+1e-9:
            raise ValueError(f'Hub speed {speed} m/s is outside the available range {low}..{high} m/s.')
        k = int(np.clip(np.searchsorted(self.speeds, speed), 1, max(len(self.speeds)-1, 1)))
        if len(self.speeds) == 1:
            return [(0, 1.)]
        a, b = self.speeds[k-1], self.speeds[k]
        f = min(max((speed-a)/(b-a), 0.), 1.)
        return [(k-1, 1.-f), (k, f)]

    def _trilinear(self, U, x, y, z):
        index, frac = [], []
        for axis, value in zip((self.x, self.y, self.z), (x, y, z)):
            i = np.clip(np.searchsorted(axis, value, side='right')-1, 0, len(axis)-2)
            index.append(i)
            frac.append(np.clip((value-axis[i])/(axis[i+1]-axis[i]), 0., 1.)[:, None])
        (i, j, k), (fx, fy, fz) = index, frac
        out = 0.
        for di, wx in ((0, 1-fx), (1, fx)):
            for dj, wy in ((0, 1-fy), (1, fy)):
                for dk, wz in ((0, 1-fz), (1, fz)):
                    out = out + wx*wy*wz*U[i+di, j+dj, k+dk]
        return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    query = sub.add_parser('query', help='Wind at one east/north/up point')
    query.add_argument('from_deg', type=float, help='Meteorological FROM direction, degrees')
    for name in ('east', 'north', 'up'):
        query.add_argument(name, type=float, help='metres from the tower base')
    query.add_argument('--speed', type=float, required=True, help='Hub-height wind speed, m/s')
    query.add_argument('--directory', type=Path)
    args = parser.parse_args()
    wind = SwiftWind.load(args.directory)
    try:
        U, status = wind.velocity([[args.east, args.north, args.up]], args.speed, args.from_deg)
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps(dict(U_enu_m_s=[None if np.isnan(v) else round(float(v), 4) for v in U[0]],
                          speed_m_s=None if status[0] == NO_VALUE else round(float(np.linalg.norm(U[0])), 4),
                          status=int(status[0]),
                          status_meaning=['CFD interpolated', 'undisturbed inflow profile', 'no value'][status[0]],
                          available_speeds=list(wind.speeds))))


if __name__ == '__main__':
    main()
