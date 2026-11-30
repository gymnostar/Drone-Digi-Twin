"""Shared, planner-independent scoring of a flight path (polyline) in a wind field.

Every segment is cut into equal steps of at most `step` metres; wind is sampled at each step's
midpoint, propulsion power comes from Henry's `energy.segment_power`, and the resulting power trace
is fed to `battery.simulate`. Both planners' paths go through exactly this function.

speed_mode 'fixed': constant ground speed v_ground on every segment.
speed_mode 'best' : one ground speed per polyline segment, chosen from energy.SPEEDS to minimise that
                    segment's propulsion energy (the per-segment analogue of best_energy_per_metre).
"""
import numpy as np

from battery import PACK_6S_5000, simulate
from energy import SPEEDS, ZENG2019, energy_per_metre, segment_power
from planner import V_GROUND

STEP = 1.0          # m, maximum sampling step along the path
BATTERY_DT = 0.1    # s, time step of the battery simulation


def sample_segments(a, b, step=STEP):
    """Cut segments a[k] -> b[k] (non-zero length) into n_k = ceil(L_k / step) equal steps.
    Returns step midpoints (M, 3), unit directions (M, 3), step lengths (M,) and segment index (M,)."""
    a, b = np.atleast_2d(np.asarray(a, dtype=float)), np.atleast_2d(np.asarray(b, dtype=float))
    vec = b - a
    L = np.linalg.norm(vec, axis=1)
    n = np.maximum(np.ceil(L / step).astype(int), 1)
    seg = np.repeat(np.arange(len(a)), n)
    first = np.r_[0, np.cumsum(n)[:-1]]
    t = (np.arange(len(seg)) - first[seg] + 0.5) / n[seg]
    return a[seg] + t[:, None] * vec[seg], vec[seg] / L[seg, None], (L / n)[seg], seg


def _speeds(dirs, ds, seg, U, speed_mode, v_ground, drone):
    """Ground speed per step: v_ground, or the per-segment speed from SPEEDS minimising segment energy."""
    if speed_mode == "fixed":
        return np.full(len(ds), float(v_ground))
    e = energy_per_metre(dirs[:, None, :], SPEEDS[None, :], U[:, None, :], drone) * ds[:, None]   # (M, n_speeds)
    starts = np.flatnonzero(np.r_[True, seg[1:] != seg[:-1]])
    best = np.argmin(np.add.reduceat(e, starts, axis=0), axis=1)
    return SPEEDS[np.repeat(best, np.diff(np.r_[starts, len(seg)]))]


def segment_energies(a, b, wind, hub_speed, from_deg, speed_mode="fixed", v_ground=V_GROUND, drone=ZENG2019):
    """Propulsion energy (J) of each straight segment a[k] -> b[k], all priced in one wind query."""
    mids, dirs, ds, seg = sample_segments(a, b)
    U, _ = wind.velocity(mids, hub_speed, from_deg)
    v = _speeds(dirs, ds, seg, U, speed_mode, v_ground, drone)
    return np.bincount(seg, segment_power(dirs, v, U, drone) * ds / v, minlength=len(np.atleast_2d(a)))


def power_trace(path, wind, hub_speed, from_deg, speed_mode="fixed", v_ground=V_GROUND, drone=ZENG2019):
    """Propulsion power (W), duration (s), ground speed (m/s), wind status and step length per step."""
    path = np.asarray(path, dtype=float)
    keep = np.linalg.norm(np.diff(path, axis=0), axis=1) > 0
    mids, dirs, ds, seg = sample_segments(path[:-1][keep], path[1:][keep])
    U, status = wind.velocity(mids, hub_speed, from_deg)
    v = _speeds(dirs, ds, seg, U, speed_mode, v_ground, drone)
    return segment_power(dirs, v, U, drone), ds / v, v, status, ds


def propulsion_energy(path, wind, hub_speed, from_deg, speed_mode="fixed", v_ground=V_GROUND, drone=ZENG2019):
    """Propulsion energy (J) of the path; NaN if any sample has no wind value."""
    P, dt, *_ = power_trace(path, wind, hub_speed, from_deg, speed_mode, v_ground, drone)
    return float(np.sum(P * dt))


def battery_run(P, dt, pack=PACK_6S_5000):
    """Resample a piecewise-constant power trace onto a uniform time grid (energy-conserving) and discharge."""
    t_edges = np.r_[0.0, np.cumsum(dt)]
    E_edges = np.r_[0.0, np.cumsum(P * dt)]
    n = max(int(np.ceil(t_edges[-1] / BATTERY_DT)), 1)
    grid = np.linspace(0.0, t_edges[-1], n + 1)
    h = grid[1] - grid[0]
    return simulate(np.diff(np.interp(grid, t_edges, E_edges)) / h, h, pack)


def score_path(path, wind, hub_speed, from_deg, speed_mode="fixed", v_ground=V_GROUND, drone=ZENG2019,
               pack=PACK_6S_5000):
    P, dt, v, status, ds = power_trace(path, wind, hub_speed, from_deg, speed_mode, v_ground, drone)
    if not np.all(np.isfinite(P)):
        raise ValueError("path samples a point with no wind value (status 2)")
    b = battery_run(P, dt, pack)
    return {
        "length_m": float(ds.sum()),
        "time_s": float(dt.sum()),
        "prop_J": float(np.sum(P * dt)),
        "battery_Wh": b.e_cell / 3600.0,
        "soc_pct": 100.0 * b.soc_used,
        "frac_inflow": float(ds[status == 1].sum() / ds.sum()),
        "mean_speed": float(ds.sum() / dt.sum()),
        "climb_m": float(np.sum(np.clip(np.diff(np.asarray(path, dtype=float)[:, 2]), 0.0, None))),
        "cutoff": bool(b.cutoff or b.infeasible),
    }
