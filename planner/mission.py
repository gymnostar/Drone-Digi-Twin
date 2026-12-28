"""The mission rules (our assumptions), the legal airspace and the score of a flight.

Every rule is a named constant here, so it can change after a meeting without touching the planners.
The energy model, the flight in the true wind and the battery check come from energy.py, flight.py and battery.py,
shared unchanged with the HafenCity study.
"""
from functools import lru_cache

import numpy as np
from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

import battery
import energy
import flight
import tiles
from flight import segment_samples

ALTITUDES = (15.0, 30.0)         # m above the dataset datum; 45 m also works (run.py --altitudes)
CLEARANCE = 3.0                  # m, horizontal distance to any building that reaches the flight altitude
ROOF_GAP = 0.5                   # m, a surface closer than this below the drone counts as reaching its altitude
HEARD_DB = -84.0                 # weakest path gain that is heard: 1 mW (0 dBm) sent, isotropic antennas, 20 MHz,
                                 # noise figure 7 dB, SNR 10 dB. A 100 mW transmitter gives -104 dB
MIN_SPREAD = 20.0                # m between any two of the 3 measurement points of one source
MIN_OFF_LINE = 5.0               # m, smallest height of their triangle (this is what "not on one line" means here)
LISTEN_STEP = 2.0                # m between measurements along the path
LAUNCH_CORNER = (-64.0, -64.0)   # start and end at the legal lattice node nearest to this corner
DRONE, PACK = energy.ZENG2019, battery.PACK_6S_5000

TURN_COST = True                 # False: turns and stops cost nothing, the drone always cruises (run.py --steady)
ACCELERATION = 3.0               # m/s^2 along the track, the default of the PX4 autopilot in missions (MPC_ACC_HOR)
AIRSPEED_MARGIN = 1.0            # m/s that every plan stays below the top airspeed, because no wind map is exact
STRONG_WIND = 11.0               # m/s at 60 m; above it, plans on the wind network's map need a larger margin
EXTRA_MARGIN = 2 / 3             # m/s more for every m/s of wind above that: 3 m/s in all at 14 m/s, the strongest wind tested
CORNER_CUT = 1.0                 # m, how far the drone may round off a corner; the CLEARANCE leaves room for it

ROUTE_GRID = 4                   # m between lattice nodes used for routing
_STEPS = np.array([(1, 0), (0, 1), (1, 1), (1, -1), (2, 1), (2, -1), (1, 2), (1, -2)])


def heard(gain, limit=HEARD_DB):
    return gain >= limit


def triples(xy):
    """T[a, b, c] = True where points a, b, c form a valid measurement triangle (spread out and not on one line)."""
    d = xy[:, None] - xy[None]                                           # d[a, b] = a - b
    dist = np.hypot(d[..., 0], d[..., 1])
    far = dist >= MIN_SPREAD - 1e-9
    area2 = np.abs(d[:, :, None, 0] * d[:, None, :, 1] - d[:, :, None, 1] * d[:, None, :, 0])    # at corner a
    longest = np.maximum(np.maximum(dist[:, :, None], dist[:, None, :]), dist[None])
    return far[:, :, None] & far[:, None, :] & far[None] & (area2 >= MIN_OFF_LINE * longest)


def localisable(xy):
    """True if some 3 of the points (m, 2) form a valid measurement triangle. Exact, any number of points."""
    xy = np.asarray(xy, float)
    for p in xy:
        d = xy - p
        r = np.hypot(d[:, 0], d[:, 1])
        d, r = d[r >= MIN_SPREAD - 1e-9], r[r >= MIN_SPREAD - 1e-9]
        if len(d) < 2:
            continue
        side = np.hypot(d[:, None, 0] - d[None, :, 0], d[:, None, 1] - d[None, :, 1])
        area2 = np.abs(d[:, None, 0] * d[None, :, 1] - d[:, None, 1] * d[None, :, 0])
        longest = np.maximum(side, np.maximum(r[:, None], r[None]))
        if ((side >= MIN_SPREAD - 1e-9) & (area2 >= MIN_OFF_LINE * longest)).any():
            return True
    return False


class Airspace:
    """Legal airspace of one tile at one altitude: over streets only, CLEARANCE m away from buildings that reach it.

    `legal` is the 1 m map. xyz are the nodes of a ROUTE_GRID lattice, reduced to the connected piece that holds the
    launch point; src, dst, direction and length describe the directed edges (16 headings). `launch` is a node index."""

    def __init__(self, tile, altitude):
        wall = tile.surface > altitude - ROOF_GAP
        # two cells are closer than CLEARANCE if their nearest edges are; counting edges makes it hold anywhere in a cell
        r = int(np.ceil(CLEARANCE)) + 1
        gap = np.maximum(np.abs(np.mgrid[-r:r + 1, -r:r + 1]) - 1, 0)
        near_wall = ndimage.binary_dilation(wall, np.hypot(*gap) < CLEARANCE)
        self.altitude = altitude
        self.legal = ~tile.building & ~near_wall
        line = tiles.AXIS[1::ROUTE_GRID]
        n = len(line)
        ij = np.argwhere(self.legal[np.ix_(tiles.cell(line), tiles.cell(line))])              # (row, col)
        xyz = np.column_stack([line[ij[:, 1]], line[ij[:, 0]], np.full(len(ij), altitude)])
        index = np.full((n, n), -1)
        index[tuple(ij.T)] = np.arange(len(ij))
        src, dst = [], []
        for step in _STEPS:
            to = ij + step
            a = np.flatnonzero(((to >= 0) & (to < n)).all(1))
            b = index[tuple(to[a].T)]
            a, b = a[b >= 0], b[b >= 0]
            ok = self.segments_free(xyz[a], xyz[b])
            src += [a[ok], b[ok]]
            dst += [b[ok], a[ok]]
        src, dst = np.concatenate(src), np.concatenate(dst)
        _, piece = connected_components(csr_matrix((np.ones(len(src)), (src, dst)), shape=(len(ij),) * 2))
        # the launch point must be in the largest piece, otherwise a closed-off corner would end the mission
        main = piece == np.argmax(np.bincount(piece))
        new = np.cumsum(main) - 1
        keep = main[src]
        self.ij, self.xyz = ij[main], xyz[main]
        self.src, self.dst = new[src[keep]], new[dst[keep]]
        vec = self.xyz[self.dst] - self.xyz[self.src]
        self.length = np.linalg.norm(vec, axis=1)
        self.direction = vec / self.length[:, None]
        self.launch = int(np.argmin(np.hypot(*(self.xyz[:, :2] - LAUNCH_CORNER).T)))

    def segments_free(self, a, b):
        """True for each straight segment a[k] -> b[k] that stays in legal cells (same signature as in the HafenCity study).
        Exact: cut each segment where it crosses a cell border, then look up the cell of every piece."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        if not len(a):
            return np.zeros(0, bool)
        a, b = a[:, :2], b[:, :2]
        borders = np.arange(int(np.abs(b - a).max()) + 2)
        lines = np.floor(np.minimum(a, b))[:, None] + borders[None, :, None]               # cell borders at whole metres
        with np.errstate(divide='ignore', invalid='ignore'):
            t = np.nan_to_num((lines - a[:, None]) / (b - a)[:, None], nan=0.0, posinf=1.0, neginf=0.0)
        t = np.sort(np.clip(np.concatenate([t[..., 0], t[..., 1], np.zeros((len(a), 1)), np.ones((len(a), 1))], 1), 0, 1), 1)
        mid = 0.5 * (t[:, :-1] + t[:, 1:])
        p = a[:, None] + mid[..., None] * (b - a)[:, None]
        touched = np.diff(t, axis=1) < 1e-9                                                # only meets the cell in a point
        return (self.legal[tiles.cell(p[..., 1]), tiles.cell(p[..., 0])] | touched).all(1)


def listen(path, hears):
    """Measurement points along the path (M, 2) and which sources are heard at each, (n, M) bool. hears: (n, 128, 128)."""
    legs = [segment_samples(a, b, LISTEN_STEP) for a, b in zip(path[:-1], path[1:])]
    pts = np.concatenate(legs or [path])[:, :2]                          # no legs: the drone stayed at the launch point
    return pts, hears[:, tiles.cell(pts[:, 1]), tiles.cell(pts[:, 0])]


def _speed_profile(limit, step, turn):
    """Ground speed at the nodes between the pieces of a path: at most `limit` (per piece) and `turn` (per inner node),
    at rest at both ends, and never changing faster than ACCELERATION."""
    s = 2 * ACCELERATION * np.r_[0.0, np.cumsum(step)]
    square = np.r_[0.0, np.minimum(np.minimum(limit[:-1], limit[1:]), turn), 0.0] ** 2
    square = np.minimum(square, s + np.minimum.accumulate(square - s))                      # speeding up
    return np.sqrt(np.minimum(square, np.minimum.accumulate((square + s)[::-1])[::-1] - s))   # braking in time


def fly_with_turns(path, speeds, velocity, top=flight.V_AIR_MAX):
    """Fly the path from rest to rest, slowing down for corners. velocity(points) gives the wind,
    top is the highest airspeed.

    A corner is flown at the speed where a turn at ACCELERATION strays CORNER_CUT from it: the velocity may jump by
    sqrt(8 * ACCELERATION * CORNER_CUT). Energy is the cruise model at the momentary airspeed plus the work that speeds
    the drone up; braking gives nothing back. Left out: the extra thrust while tilted and the limit on jerk."""
    mids, step, leg, along, _ = flight._substeps(path[:-1], path[1:])
    d, w, command = along[leg], velocity(mids), np.asarray(speeds, float)[leg]
    jump = np.linalg.norm(np.diff(d, axis=0), axis=1)                    # 0 = straight on, 2 = back
    with np.errstate(divide='ignore'):
        turn = np.sqrt(8 * ACCELERATION * CORNER_CUT) / jump

    def times(limit):
        v = _speed_profile(limit, step, turn)
        return v, 2 * step / (v[:-1] + v[1:])
    _, dt = times(command)
    over = np.linalg.norm((step / dt)[:, None] * d - w, axis=1) > top + 1e-9
    limit, stuck = flight.saturated_speed(d, command, w, top)
    v, dt = times(limit)
    ground = step / dt
    speeding_up = np.maximum(np.diff(v ** 2) / (2 * step), 0)
    push = DRONE.W / 9.81 * speeding_up * np.maximum(ground - (w * d).sum(1), 0)
    power = energy.segment_power(d, ground, w, DRONE) + push
    return dict(energy_J=float((power * dt).sum()), time_s=float(dt.sum()), length_m=float(step.sum()), power=power, dt=dt,
                feasible=not stuck.any(), over_airspeed=bool(over.any()))


def still_air(pts):
    return np.zeros((len(pts), 3))


@lru_cache(maxsize=1)
def turn_metres():
    """What one right-angle turn between two 30 m legs costs in still air, as metres of cruise. Used to choose stops."""
    def cheapest(path):
        return min(fly_with_turns(np.array(path, float), [v] * (len(path) - 1), still_air)['energy_J'] for v in flight.SPEEDS)
    straight = cheapest([(0, 0, 0), (60, 0, 0)])
    cruise = energy.energy_per_metre(np.array([1.0, 0, 0]), energy.max_range_speed(DRONE), np.zeros(3), DRONE)
    return float((cheapest([(0, 0, 0), (30, 0, 0), (30, 30, 0)]) - straight) / cruise)


def score(path, speeds, hears, wind):
    """Fly the path in the true wind and judge the mission. The autopilot slows down where the commanded ground speed
    needs more airspeed than the drone has (amendment 1 of the HafenCity study); `over_airspeed` says whether it had to."""
    pts, h = listen(path, hears)
    ok = np.array([localisable(pts[row]) for row in h])                  # one per source
    if len(path) < 2:
        return dict(ok=ok, localised=int(ok.sum()), energy_J=0.0, time_s=0.0, length_m=0.0, soc=1.0,
                    battery_ok=True, flyable=True, over_airspeed=False)
    if TURN_COST:
        f = fly_with_turns(path, speeds, lambda pts: wind.velocity(pts)[0])
        over = f['over_airspeed']
    else:
        over = flight.fly(path, speeds, wind, None, None, DRONE)['n_over_airspeed'] > 0
        f = flight.fly(path, speeds, wind, None, None, DRONE, saturate=True)
    soc, _, battery_ok = flight.battery_check(f['power'], f['dt'], PACK)
    return dict(ok=ok, localised=int(ok.sum()), energy_J=f['energy_J'], time_s=f['time_s'], length_m=f['length_m'],
                soc=soc, battery_ok=battery_ok, flyable=f['feasible'], over_airspeed=over)
