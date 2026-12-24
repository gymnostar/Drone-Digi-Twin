#!/usr/bin/env python3
"""Step 5-6: does the CFD wind map change the trajectory, and does that save energy?

Scene: DLR Oberpfaffenhofen campus, CFD wind atlas (reference/dlr/atlas). A drone flies NE -> SW across the campus,
hovering at both ends, through a corridor of obstacle-free boxes. With the prevailing wind from 240 deg
(SW) that is a headwind, and the buildings leave a sheltered wake along the flight line.

Planners (same corridor, same flight time, same hover constraints):
  min-snap     wind-blind baseline (one QP)
  paper BCD    Huang et al. Algorithm 1: regress W(t) along the path, QP with W(t) frozen, repeat
  SQP (ours)   same, plus the wind gradient dU/dx and a trust region: sees where calmer air is

Outputs: results/*.json|csv, fig/*.png.  Usage:  .venv/bin/python reference/dlr/trajectory/run_demo.py [--quick]
"""
import argparse
import csv
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "atlas"), str(HERE.parent / "planner")]
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "drone-digi-twin-matplotlib"))
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from corridor import FreeSpace, corridor  # noqa: E402
from planner import Environment, WindField  # noqa: E402
from wind_atlas import WindAtlas  # noqa: E402
from wind_planner import Problem, Vehicle, Weights, metrics  # noqa: E402

# ---- scenario ---------------------------------------------------------------------------------
START = np.array([330.0, 250.0, 40.0])     # m, atlas frame (z absolute; terrain ~20 m -> ~20 m AGL)
GOAL = np.array([-300.0, -250.0, 40.0])
N_SEG = 12                                  # Bezier segments = corridor boxes
SEED_Z = 47.5                               # seed altitude of the intermediate waypoints
CRUISE = 10.0                               # m/s, sets the (fixed) flight time
MARGIN = 5.0                                # m clearance to any solid
THETA, SPEED = 240.0, 8.0                   # prevailing wind (from SW), m/s at 10 m
LAM = 10.0                                  # thrust weight: about 3x the snap of the baseline
COLORS = {"min-snap": "#8a8f98", "thrust, no wind": "#b9a3d9", "thrust, uniform wind": "#4cae8a",
          "paper BCD": "#e8853b", "SQP (ours)": "#2f6fdf"}


def build_scene():
    atlas = WindAtlas()
    env = Environment.from_atlas(atlas)
    free = FreeSpace(env, margin=MARGIN, h_min=8.0, z_max=80.0)
    wps = np.array([START + (GOAL - START) * i / N_SEG for i in range(N_SEG + 1)])
    wps[1:-1, 2] = SEED_Z
    boxes = corridor(free, wps, max_extent=(60.0, 60.0, 40.0), order=("z", "x", "y"))
    durations = np.linalg.norm(np.diff(wps, axis=0), axis=1) / CRUISE
    return atlas, env, boxes, durations


class WindCache:
    """The atlas field is linear in the reference speed: build each direction once at 1 m/s."""

    def __init__(self, atlas):
        self.atlas, self._f = atlas, {}

    def __call__(self, theta, speed):
        if theta not in self._f:
            self._f[theta] = WindField.from_atlas(self.atlas, theta, 1.0)
        f = self._f[theta]
        return lambda p: speed * f.sample(p)


def run_case(prob, base, veh, wind, lam=LAM, modes=("paper", "sqp"), env=None, optimize_time=False, kT=0.0,
             controls=False):
    """Plan with each method; ALWAYS evaluate in the true CFD wind.
    controls=True adds the two ablations that isolate the value of the CFD map:
      thrust, no wind       same thrust objective with W = 0 (only reshapes the speed profile)
      thrust, uniform wind  same objective with one constant wind vector = mean CFD wind along the
                            baseline path (knows the weather, not the buildings)"""
    c0 = prob.costs(base.X, base.pb, veh, wind)
    w = Weights(lam=lam, kT=kT).normalise(c0["JS"], base.pb.total_time)
    out = {"min-snap": (base, metrics(base, veh, wind, env))}
    if controls:
        mean_w = wind(base.pb.S[0] @ base.X).mean(0)
        for name, fn in (("thrust, no wind", lambda p: np.zeros((len(p), 3))),
                         ("thrust, uniform wind", lambda p: np.broadcast_to(mean_w, (len(p), 3)).copy())):
            r = prob.wind_aware(veh, w, fn, base.X, mode="sqp", optimize_time=optimize_time)
            out[name] = (r, metrics(r, veh, wind, env))
    for mode in modes:
        r = prob.wind_aware(veh, w, wind, base.X, mode=mode, optimize_time=optimize_time)
        out["paper BCD" if mode == "paper" else "SQP (ours)"] = (r, metrics(r, veh, wind, env))
    return out


def saving(case, key="SQP (ours)", metric="energy_J"):
    return 100 * (1 - case[key][1][metric] / case["min-snap"][1][metric])


# ---- figures ------------------------------------------------------------------------------------
def fig_scene(atlas, boxes, case, path):
    F = atlas.field(THETA, SPEED)
    ground = atlas.ground() - atlas.terrain()
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.2), gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axes[0]
    k = int(np.argmin(abs(atlas.z - 40.0)))
    im = ax.pcolormesh(atlas.x, atlas.y, np.linalg.norm(F[:, :, k, :2], axis=-1).T, cmap="Blues_r",
                       vmin=0, vmax=10, shading="auto")
    ax.contour(atlas.x, atlas.y, ground.T, [5.0], colors="#333", linewidths=0.6)
    for b in boxes:
        ax.add_patch(Rectangle(b.lo[:2], *(b.hi - b.lo)[:2], fill=False, ec="#ffffff", lw=0.7, alpha=0.8))
    for name, (r, _) in case.items():
        t = np.linspace(0, r.pb.total_time, 600)
        p = r.evaluate(t)
        ax.plot(p[:, 0], p[:, 1], color=COLORS[name], lw=2.2, label=name)
        axes[1].plot(t, p[:, 2] - 20.0, color=COLORS[name], lw=2.2, label=name)
    ax.plot(*START[:2], "o", color="k"), ax.plot(*GOAL[:2], "s", color="k")
    ax.annotate("start (hover)", START[:2], xytext=(10, 8), textcoords="offset points")
    ax.annotate("goal (hover)", GOAL[:2], xytext=(10, -14), textcoords="offset points")
    u = np.deg2rad(THETA)
    ax.annotate("", xy=(-330 - 60 * np.sin(u), 360 - 60 * np.cos(u)), xytext=(-330, 360),
                arrowprops=dict(arrowstyle="<-", color="k", lw=2))
    ax.text(-310, 380, f"wind from {THETA:.0f}° at {SPEED:.0f} m/s", fontsize=9)
    ax.set_xlim(-400, 440), ax.set_ylim(-360, 440), ax.set_aspect("equal")
    ax.set_xlabel("x [m]"), ax.set_ylabel("y [m]")
    ax.set_title("Horizontal wind speed at 40 m (≈20 m AGL), corridor boxes, trajectories")
    fig.colorbar(im, ax=ax, label="|U_h| [m/s]", shrink=0.8)
    ax.legend(loc="lower right")
    axes[1].set_xlabel("time [s]"), axes[1].set_ylabel("height above terrain (≈) [m]")
    axes[1].set_title("Altitude profile")
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig_along_path(case, veh, wind, path):
    import energy
    fig, axes = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True)
    for name, (r, _) in case.items():
        t = np.linspace(0, r.pb.total_time, 800)
        p, v = r.evaluate(t), r.evaluate(t, 1)
        W = wind(p)
        va = v - W
        P = energy.power(np.hypot(va[:, 0], va[:, 1]), va[:, 2], veh.drone)
        axes[0].plot(t, np.linalg.norm(W, axis=1), color=COLORS[name], label=name)
        axes[1].plot(t, P, color=COLORS[name], label=name)
    axes[0].set_ylabel("wind speed at drone [m/s]"), axes[1].set_ylabel("power (Zeng 2019) [W]")
    axes[1].set_xlabel("time [s]")
    for a in axes:
        a.grid(alpha=0.3)
    axes[0].legend()
    axes[0].set_title("What the drone feels along each trajectory")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig_sweeps(sweeps, path):
    fig, axes = plt.subplots(1, 4, figsize=(19, 4.2))
    d = sweeps["direction"]
    th = [r["theta"] for r in d]
    for key, name in (("sqp_saving_pct", "SQP (ours)"), ("paper_saving_pct", "paper BCD"),
                      ("uniform_saving_pct", "thrust, uniform wind"), ("nowind_saving_pct", "thrust, no wind")):
        axes[0].plot(th, [r[key] for r in d], "o-", color=COLORS[name], label=name)
    axes[0].set_xlabel("wind from [deg]"), axes[0].set_title(f"Direction (V = {SPEED:.0f} m/s)")
    axes[0].set_xticks(range(0, 361, 60))
    for ax, key, xl, title in ((axes[1], "speed", "wind speed [m/s]", f"Speed (from {THETA:.0f}°)"),
                               (axes[2], "drag", "drag scale × CdA", "Drag coefficient")):
        rows = sweeps[key]
        x = [r[key if key == "speed" else "drag_scale"] for r in rows]
        for k2, name in (("sqp_saving_pct", "SQP (ours)"), ("paper_saving_pct", "paper BCD"),
                         ("nowind_saving_pct", "thrust, no wind")):
            ax.plot(x, [r[k2] for r in rows], "o-", color=COLORS[name], label=name)
        ax.plot(x, [r["map_value_pct"] for r in rows], "s--", color="k", label="CFD-map share")
        ax.set_xlabel(xl), ax.set_title(title)
    axes[2].set_xscale("log", base=2)
    p = sweeps["pareto"]
    axes[3].plot([r["snap_ratio"] for r in p], [r["sqp_saving_pct"] for r in p], "o-", color=COLORS["SQP (ours)"])
    for r in p:
        axes[3].annotate(f"λ={r['lam']:g}", (r["snap_ratio"], r["sqp_saving_pct"]), fontsize=7,
                         xytext=(3, -9), textcoords="offset points")
    axes[3].set_xscale("log"), axes[3].set_xlabel("snap integral / min-snap"), axes[3].set_title("Trade-off (weight λ)")
    for a in axes:
        a.grid(alpha=0.3)
        a.axhline(0, color="k", lw=0.6)
    axes[0].set_ylabel("energy saving vs min-snap [%]")
    axes[0].plot(th, [r["map_value_pct"] for r in d], "s--", color="k", label="CFD-map share")
    axes[0].legend(fontsize=7)
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig_grid(grid, speeds, drags, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    for ax, key, title in ((axes[0], "sqp_saving_pct", "Total saving vs min-snap"),
                           (axes[1], "map_value_pct", "Share due to the CFD map\n(vs the same planner without wind)")):
        Z = np.array([[next(r[key] for r in grid if r["speed"] == s and r["drag_scale"] == d)
                       for s in speeds] for d in drags])
        im = ax.imshow(Z, origin="lower", cmap="Blues", aspect="auto")
        ax.set_xticks(range(len(speeds)), [f"{s:g}" for s in speeds])
        ax.set_yticks(range(len(drags)), [f"{d:g}×" for d in drags])
        for i in range(len(drags)):
            for j in range(len(speeds)):
                ax.text(j, i, f"{Z[i, j]:.1f}%", ha="center", va="center",
                        color="white" if Z[i, j] > Z.max() * 0.6 else "black", fontsize=9)
        ax.set_xlabel("wind speed [m/s]"), ax.set_ylabel("drag scale (× CdA)")
        ax.set_title(title)
        fig.colorbar(im, ax=ax, label="energy saving [%]")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig_convergence(case, path):
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    for name in ("paper BCD", "SQP (ours)"):
        if name not in case:
            continue
        h = case[name][0].history
        J = np.array([x["J"] for x in h])
        ax.plot(range(len(J)), J / J[0], "o-", ms=3, color=COLORS[name], label=name)
    ax.set_xlabel("BCD iteration"), ax.set_ylabel("true objective / start")
    ax.set_title("Convergence (wind re-sampled every iteration)")
    ax.grid(alpha=0.3), ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


# ---- main ---------------------------------------------------------------------------------------
def summarise(case):
    return {name: m for name, (_, m) in case.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="fewer sweep points")
    args = ap.parse_args()
    t_start = time.perf_counter()
    fig_dir, res_dir = HERE / "fig", HERE / "results"
    fig_dir.mkdir(exist_ok=True), res_dir.mkdir(exist_ok=True)

    atlas, env, boxes, durations = build_scene()
    winds = WindCache(atlas)
    prob = Problem(boxes, START, GOAL, durations, n=7, continuity=4, hover_order=3)
    base = prob.min_snap()
    print(f"corridor: {len(boxes)} boxes, T = {base.pb.total_time:.1f} s; min-snap solved in {base.solve_time:.2f} s")

    # 1. main demo
    veh = Vehicle()
    wind = winds(THETA, SPEED)
    main_case = run_case(prob, base, veh, wind, env=env, controls=True)
    for name, (r, m) in main_case.items():
        print(f"  {name:11s} E = {m['energy_J']:8.0f} J  thrust^2 = {m['thrust_energy_N2s']:8.0f}  "
              f"snap = {m['snap_integral']:.3g}  L = {m['path_length_m']:.0f} m  clr = {m['min_clearance_m']:.1f} m  "
              f"{m['compute_time_s']:.2f} s / {m['iterations']} it")
    shown = {k: main_case[k] for k in ("min-snap", "thrust, uniform wind", "SQP (ours)")}
    fig_scene(atlas, boxes, shown, fig_dir / "trajectories.png")
    fig_along_path(shown, veh, wind, fig_dir / "along-path.png")
    fig_convergence(main_case, fig_dir / "convergence.png")

    # 2. sweeps
    dirs = list(range(0, 360, 30))
    speeds = [4.0, 8.0, 12.0] if not args.quick else [4.0, 12.0]
    drags = [0.5, 1.0, 2.0, 4.0, 8.0] if not args.quick else [1.0, 4.0]
    lams = [0.3, 1, 3, 10, 30, 100, 300, 1000] if not args.quick else [1, 10, 100]

    def row(case, **kw):
        return dict(kw,
                    sqp_saving_pct=saving(case), paper_saving_pct=saving(case, "paper BCD"),
                    sqp_thrust_saving_pct=saving(case, metric="thrust_energy_N2s"),
                    paper_thrust_saving_pct=saving(case, "paper BCD", "thrust_energy_N2s"),
                    uniform_saving_pct=saving(case, "thrust, uniform wind") if "thrust, uniform wind" in case else None,
                    nowind_saving_pct=saving(case, "thrust, no wind") if "thrust, no wind" in case else None,
                    map_value_pct=(100 * (1 - case["SQP (ours)"][1]["energy_J"] / case["thrust, no wind"][1]["energy_J"])
                                   if "thrust, no wind" in case else None),
                    snap_ratio=case["SQP (ours)"][1]["snap_integral"] / case["min-snap"][1]["snap_integral"],
                    sqp_time_s=case["SQP (ours)"][1]["compute_time_s"],
                    energy_minsnap_J=case["min-snap"][1]["energy_J"], energy_sqp_J=case["SQP (ours)"][1]["energy_J"])

    sweeps = {"direction": [], "speed": [], "drag": [], "grid": [], "pareto": []}
    for th in dirs:
        sweeps["direction"].append(row(run_case(prob, base, veh, winds(th, SPEED), controls=True), theta=th))
        print(f"  dir {th:3d}: {sweeps['direction'][-1]['sqp_saving_pct']:+.2f} %")
    for s in speeds:
        sweeps["speed"].append(row(run_case(prob, base, veh, winds(THETA, s), controls=True), speed=s))
    for d in drags:
        sweeps["drag"].append(row(run_case(prob, base, Vehicle(drag_scale=d), wind, controls=True), drag_scale=d))
    for d in drags:
        for s in speeds:
            sweeps["grid"].append(row(run_case(prob, base, Vehicle(drag_scale=d), winds(THETA, s), controls=True),
                                      speed=s, drag_scale=d))
            print(f"  drag {d:g} speed {s:g}: {sweeps['grid'][-1]['sqp_saving_pct']:+.2f} %")
    for lam in lams:
        sweeps["pareto"].append(row(run_case(prob, base, veh, wind, lam=lam, controls=True), lam=lam))

    # 3. time scaling (Newton step on T): kT chosen so that min-snap alone keeps T (d/ds of s^-7 + kT T s = 0)
    kT = 7.0 / base.pb.total_time
    w_ms = Weights(lam=0.0, kT=kT).normalise(prob.costs(base.X, base.pb, veh, wind)["JS"], base.pb.total_time)
    ms_t = prob.wind_aware(veh, w_ms, wind, base.X, mode="sqp", optimize_time=True)
    timed = run_case(prob, base, veh, wind, modes=("sqp",), env=env, optimize_time=True, kT=kT)
    time_scaling = {"kT": kT, "min-snap + time": metrics(ms_t, veh, wind, env),
                    "SQP + time": timed["SQP (ours)"][1], "min-snap fixed T": timed["min-snap"][1]}
    print(f"  time scaling: min-snap T = {ms_t.pb.total_time:.1f} s, wind-aware T = {timed['SQP (ours)'][0].pb.total_time:.1f} s")

    fig_sweeps(sweeps, fig_dir / "sweeps.png")
    fig_grid(sweeps["grid"], speeds, drags, fig_dir / "drag-speed-grid.png")

    # 4. save
    traj = {}
    for name, (r, _) in main_case.items():
        t = np.linspace(0, r.pb.total_time, 400)
        traj[name] = {"t": t.tolist(), "p": r.evaluate(t).round(2).tolist(),
                      "wind": wind(r.evaluate(t)).round(3).tolist()}
        slug = "".join(ch if ch.isalnum() else "_" for ch in name).strip("_").replace("__", "_")
        np.savez(res_dir / f"trajectory_{slug}.npz", control_points=r.X,
                 durations=r.pb.T, degree=r.pb.n, theta=THETA, speed=SPEED,
                 note="control_points (m(n+1), 3) stacked by segment; segment j uses rows j(n+1):(j+1)(n+1)")
    summary = {
        "scenario": {"start": START.tolist(), "goal": GOAL.tolist(), "theta_from_deg": THETA, "speed_mps": SPEED,
                     "segments": N_SEG, "degree": 7, "continuity": 4, "flight_time_s": base.pb.total_time,
                     "lam": LAM, "margin_m": MARGIN, "K_Ns_per_m": Vehicle().K, "mass_kg": Vehicle().mass,
                     "boxes": [[b.lo.tolist(), b.hi.tolist()] for b in boxes]},
        "main": summarise(main_case),
        "sweeps": sweeps,
        "time_scaling": time_scaling,
        "runtime_s": time.perf_counter() - t_start,
    }
    (res_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    (res_dir / "trajectories.json").write_text(json.dumps(traj))
    for key, rows in sweeps.items():
        with (res_dir / f"sweep_{key}.csv").open("w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
            wr.writeheader(), wr.writerows(rows)
    print(f"done in {summary['runtime_s']:.0f} s")


if __name__ == "__main__":
    main()
