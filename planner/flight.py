"""Edge costs, exact graph search, path post-processing and execution scoring for the planners.

Energy comes from energy.py (Zeng et al. 2019 rotary-wing model, unchanged). A planner is a wind model plus a time
weight lambda (W): the cost of flying length L at ground speed v is L * (E_per_m(v) + lambda / v), i.e. energy plus
lambda times flight time; lambda = 0 is pure minimum energy. Each edge or segment takes the cheapest ground speed
from SPEEDS whose required airspeed stays within V_AIR_MAX.

Execution (scoring) model: the autopilot holds the commanded ground speed on each segment. The true wind is sampled
every 2 m; power follows from the airspeed at each sample. If any sample needs more than V_AIR_MAX airspeed the
flight is infeasible (the drone could not hold its ground speed there).
"""
from dataclasses import dataclass

import numpy as np
from scipy.sparse.csgraph import dijkstra

import battery
import energy

V_AIR_MAX = 20.0                           # m/s, maximum airspeed of the drone (assumed; typical for 1-2 kg quads)
SPEEDS = np.arange(2.0, 20.0 + 1e-9, 0.5)  # candidate commanded ground speeds, m/s
SAMPLE_STEP = 2.0                          # m, collision and wind sampling step along segments
RESERVE_SOC = 0.20                         # a mission passes if it lands with at least 20 % charge


def segment_samples(a, b, step=SAMPLE_STEP):
    """Points every <= step metres from a to b, both ends included."""
    n = max(int(np.ceil(np.linalg.norm(np.subtract(b, a)) / step)), 1)
    t = np.linspace(0.0, 1.0, n + 1)[:, None]
    return a + t * (np.subtract(b, a))


def speed_energy(direction, wind, drone, speeds=SPEEDS, top=V_AIR_MAX):
    """Energy per metre (n, S) for each candidate ground speed; inf where the airspeed would exceed `top` or
    the wind is unknown (NaN)."""
    d = np.asarray(direction, float)[:, None, :]
    w = np.asarray(wind, float)[:, None, :]
    e = energy.energy_per_metre(d, speeds, w, drone)
    va = np.linalg.norm(speeds[None, :, None] * d - w, axis=-1)
    return np.where(va <= top, e, np.inf)        # NaN airspeed compares False -> inf


def edge_costs(direction, length, wind, drone, lambdas, chunk=100_000, top=V_AIR_MAX):
    """Directed edge costs {lambda: cost (E,)}: length x min over speeds of (E_per_m + lambda / v); inf when no
    candidate speed keeps the airspeed within `top` (the edge is then unusable)."""
    n = len(length)
    out = {lam: np.empty(n) for lam in lambdas}
    for s in range(0, n, chunk):
        sl = slice(s, s + chunk)
        e = speed_energy(direction[sl], wind[sl], drone, top=top)
        for lam in lambdas:
            c = e + lam / SPEEDS
            out[lam][sl] = length[sl] * c.min(axis=1)
    return out


def routes(airspace, cost, pairs):
    """Exact minimum-cost node paths for (origin, destination) node pairs: list of (node indices or None, cost)."""
    origins = sorted({o for o, _ in pairs})
    dist, pred = dijkstra(airspace.matrix(cost), directed=True, indices=origins, return_predecessors=True)
    row = {o: k for k, o in enumerate(origins)}
    out = []
    for o, d in pairs:
        r = row[o]
        if not np.isfinite(dist[r, d]):
            out.append((None, np.inf))
            continue
        path = [d]
        while path[-1] != o:
            path.append(pred[r, path[-1]])
        out.append((np.array(path[::-1]), float(dist[r, d])))
    return out


@dataclass
class Model:
    """What a planner believes: a wind model (None = still air) at forecast u_ref and from_deg, a drone, a time
    weight, and optionally a fixed flying speed (P0, P1, P7). kind 'length' means the planner minimises distance.
    top = the highest airspeed it plans with, m/s."""
    wind: object
    u_ref: float
    from_deg: float
    drone: energy.Drone
    lam: float = 0.0
    fixed_speed: float = None
    kind: str = 'energy'
    top: float = V_AIR_MAX

    def velocity(self, pts):
        if self.wind is None:
            return np.zeros((len(pts), 3))
        return self.wind.velocity(pts, self.u_ref, self.from_deg)[0]


def _substeps(a, b):
    """Split segments a[k] -> b[k] into pieces of <= 2 m. Returns midpoints (M, 3), piece lengths (M,), segment
    index (M,), unit directions (K, 3) and lengths (K,)."""
    a, b = np.atleast_2d(np.asarray(a, float)), np.atleast_2d(np.asarray(b, float))
    vec = b - a
    L = np.linalg.norm(vec, axis=1)
    n = np.maximum(np.ceil(L / SAMPLE_STEP).astype(int), 1)
    seg = np.repeat(np.arange(len(a)), n)
    k = np.arange(len(seg)) - np.repeat(np.cumsum(n) - n, n)
    t = (k + 0.5) / n[seg]
    mids = a[seg] + t[:, None] * vec[seg]
    return mids, (L / n)[seg], seg, vec / L[:, None], L


def segment_cost(model, a, b):
    """The planner's own cost of flying straight segments a[k] -> b[k] at one ground speed each, with its wind
    sampled every 2 m. Returns (cost (K,), best speed (K,)); a fixed-speed planner still prices its segments at
    its best speed (the route is chosen on energy), but flies at its fixed speed."""
    mids, dl, seg, d, L = _substeps(a, b)
    if model.kind == 'length':
        return L, np.full(len(L), model.fixed_speed)
    e = speed_energy(d[seg], model.velocity(mids), model.drone, top=model.top)          # (M, S)
    tot = np.zeros((len(L), len(SPEEDS)))
    np.add.at(tot, seg, e * dl[:, None])
    tot += model.lam * L[:, None] / SPEEDS
    i = np.argmin(tot, axis=1)
    return tot[np.arange(len(L)), i], SPEEDS[i]


def shortcut(points, model, clearance):
    """Line-of-sight shortcutting: from each kept point jump to the farthest later point whose straight segment is
    collision-free and does not cost more (under the planner's own model) than the path it replaces."""
    p = np.asarray(points, float)
    n = len(p)
    if n <= 2:
        return p
    c, _ = segment_cost(model, p[:-1], p[1:])
    cum = np.concatenate([[0.0], np.cumsum(c)])
    keep, i = [0], 0
    while i < n - 1:
        j = i + 1
        cand = np.arange(n - 1, i + 1, -1)
        if len(cand):
            free = clearance.segments_free(np.repeat(p[i][None], len(cand), 0), p[cand])
            cand = cand[free]
            for s in range(0, len(cand), 8):                   # price candidates farthest-first, 8 at a time
                c8 = cand[s:s + 8]
                cost, _ = segment_cost(model, np.repeat(p[i][None], len(c8), 0), p[c8])
                ok = cost <= (cum[c8] - cum[i]) * (1 + 1e-9) + 1e-9
                if ok.any():
                    j = int(c8[np.argmax(ok)])              # farthest acceptable
                    break
        keep.append(j)
        i = j
    return p[keep]


def plan_speeds(model, points):
    """Commanded ground speed for each segment: the planner's fixed speed, or its cheapest speed per segment."""
    p = np.asarray(points, float)
    if model.fixed_speed is not None:
        return np.full(len(p) - 1, float(model.fixed_speed))
    return segment_cost(model, p[:-1], p[1:])[1]


def saturated_speed(direction, v, wind, top=V_AIR_MAX):
    """Amendment 1 (added after the first evaluation because 44/120 headline cases were excluded as infeasible; the
    pre-registered model stays reported unchanged): real autopilots saturate instead of aborting. The drone keeps its
    track t and flies the largest ground speed g <= v whose airspeed |g t - w| is within `top`:
    g = t.w + sqrt((t.w)^2 - |w|^2 + top^2). Returns (g, truly_infeasible) where truly_infeasible marks samples
    with no positive g (the wind is too strong to make progress along the track) or no wind value."""
    tw = np.sum(direction * wind, axis=-1)
    disc = tw**2 - np.sum(wind * wind, axis=-1) + top**2
    with np.errstate(invalid='ignore'):
        g_max = tw + np.sqrt(np.where(disc >= 0, disc, np.nan))
    bad = ~(g_max > 0)                                   # NaN (no root or no wind) or no forward progress
    g = np.where(bad, v, np.minimum(v, g_max))
    return g, bad


def fly(points, speeds, truth, u_ref, from_deg, drone, saturate=False):
    """Fly the path at the commanded ground speeds through the true wind (sampled every 2 m). Returns energy (J),
    time (s), length (m), feasibility and the power trace (W per sub-step) with its durations (s).

    saturate=False: pre-registered model, any sample needing airspeed > V_AIR_MAX makes the flight infeasible.
    saturate=True: amendment 1 (see saturated_speed); the flight is infeasible only where no positive ground speed
    works. Also returns the saturated fraction of path length and the extra time against the commanded speeds."""
    p = np.asarray(points, float)
    mids, dl, seg, d, L = _substeps(p[:-1], p[1:])
    w, _ = truth.velocity(mids, u_ref, from_deg)
    v_cmd = np.asarray(speeds, float)[seg]
    v, truly = (v_cmd, None) if not saturate else saturated_speed(d[seg], v_cmd, w)
    va = v[:, None] * d[seg] - w
    air = np.linalg.norm(va, axis=1)
    P = energy.segment_power(d[seg], v, w, drone)
    dt = dl / v
    no_wind = int(np.isnan(w).any(axis=1).sum())
    over = int(np.sum(air > V_AIR_MAX + 1e-9))
    out = dict(energy_J=float(np.nansum(P * dt)), time_s=float(dt.sum()), length_m=float(L.sum()),
               max_airspeed=float(np.nanmax(air)), n_over_airspeed=over, n_no_wind=no_wind,
               feasible=bool(over == 0 and no_wind == 0), power=P, dt=dt)
    if saturate:
        sat = v < v_cmd - 1e-12
        out.update(feasible=bool(not truly.any()), n_truly_infeasible=int(truly.sum()),
                   saturated_fraction=float(dl[sat].sum() / dl.sum()),
                   extra_time_s=float(dt.sum() - (dl / v_cmd).sum()))
    return out


def battery_check(power, dt, pack, step=1.0):
    """Run battery.simulate on the power trace resampled to uniform steps (energy-conserving). Returns
    (final state of charge, cells energy J, passes the 20 % reserve and voltage limits)."""
    t = np.concatenate([[0.0], np.cumsum(dt)])
    e = np.concatenate([[0.0], np.cumsum(np.asarray(power) * dt)])
    n = max(int(np.ceil(t[-1] / step)), 1)
    edges = np.linspace(0.0, t[-1], n + 1)
    h = t[-1] / n
    p = np.diff(np.interp(edges, t, e)) / h
    r = battery.simulate(p, h, pack)
    soc = float(r.soc[-1])
    return soc, float(r.e_cell), bool(soc >= RESERVE_SOC and not r.cutoff and not r.infeasible)
