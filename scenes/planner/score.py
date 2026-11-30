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
from energy import SPEEDS, energy_per_metre, segment_power
from planner import V_GROUND

STEP = 1.0          # m, maximum sampling step along the path
BATTERY_DT = 0.1    # s, time step of the battery simulation


def sample_path(path, step=STEP):
    """Midpoints (M, 3), unit directions (M, 3), step lengths (M,) and segment index (M,) of the path."""
    path = np.asarray(path, dtype=float)
    mids, dirs, ds, seg = [], [], [], []
    for k in range(len(path) - 1):
        vec = path[k + 1] - path[k]
        L = float(np.linalg.norm(vec))
        if L == 0.0:
            continue
        n = int(np.ceil(L / step))
        t = (np.arange(n) + 0.5) / n
        mids.append(path[k] + t[:, None] * vec)
        dirs.append(np.repeat((vec / L)[None], n, axis=0))
        ds.append(np.full(n, L / n))
        seg.append(np.full(n, k))
    return np.concatenate(mids), np.concatenate(dirs), np.concatenate(ds), np.concatenate(seg)


def power_trace(path, wind, hub_speed, from_deg, speed_mode="fixed", v_ground=V_GROUND, step=STEP):
    """Propulsion power (W), duration (s), ground speed (m/s) and wind status for every step."""
    mids, dirs, ds, seg = sample_path(path, step)
    U, status = wind.velocity(mids, hub_speed, from_deg)
    if speed_mode == "fixed":
        v = np.full(len(ds), float(v_ground))
    else:
        e = energy_per_metre(dirs[:, None, :], SPEEDS[None, :], U[:, None, :]) * ds[:, None]   # (M, n_speeds)
        starts = np.flatnonzero(np.r_[True, seg[1:] != seg[:-1]])
        best = np.argmin(np.add.reduceat(e, starts, axis=0), axis=1)                          # per segment
        v = SPEEDS[np.repeat(best, np.diff(np.r_[starts, len(seg)]))]
    P = segment_power(dirs, v, U)
    return P, ds / v, v, status, ds


def propulsion_energy(path, wind, hub_speed, from_deg, speed_mode="fixed", v_ground=V_GROUND):
    """Propulsion energy (J) of the path; NaN if any sample has no wind value."""
    P, dt, *_ = power_trace(path, wind, hub_speed, from_deg, speed_mode, v_ground)
    return float(np.sum(P * dt))


def battery_run(P, dt, pack=PACK_6S_5000):
    """Resample a piecewise-constant power trace onto a uniform time grid (energy-conserving) and discharge."""
    t_edges = np.r_[0.0, np.cumsum(dt)]
    E_edges = np.r_[0.0, np.cumsum(P * dt)]
    n = max(int(np.ceil(t_edges[-1] / BATTERY_DT)), 1)
    grid = np.linspace(0.0, t_edges[-1], n + 1)
    h = grid[1] - grid[0]
    return simulate(np.diff(np.interp(grid, t_edges, E_edges)) / h, h, pack)


def score_path(path, wind, hub_speed, from_deg, speed_mode="fixed", v_ground=V_GROUND, pack=PACK_6S_5000):
    P, dt, v, status, ds = power_trace(path, wind, hub_speed, from_deg, speed_mode, v_ground)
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
