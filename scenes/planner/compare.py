"""Is a wind-aware path around the SWiFT turbine cheaper in battery energy than a wind-blind one?

    .venv/bin/python scenes/planner/compare.py              # CFD lookup; fails if it is missing
    .venv/bin/python scenes/planner/compare.py --wind standin   # development only

Pre-registered (fixed before the first CFD run, never tuned to the result):
  pair A  (-250, 0, 30) <-> (250, 0, 30)     straight line hits the turbine: obstacle-confounded
  pair B  (-250, -60, 30) <-> (250, -60, 30) passes 60 m from the tower, clear of the inflated rotor
  both travel directions, wind FROM 0, 30, ..., 330 deg, every hub speed of the wind source,
  drone drag (Zeng d0) x1 and x2, fixed ground speed 10 m/s and a speed-per-segment variant.
  Figure: pair B, wind from 0 deg, west -> east, hub 11 m/s, fixed speed: the path crosses the wake at
  right angles about 2.2 rotor diameters downstream. The first pre-registered figure case (wind from 90 deg)
  ran parallel to the wake 60 m to its side and never crossed it; it was replaced on geometry alone,
  before looking at this case's saving. The endpoints and the result table are unchanged.

Three paths per case, all on the same lattice, obstacles and endpoints, all scored by score.score_path
in the same wind:
  shortest  A* on length                                          (geometric baseline)
  still     A* on energy planned in STILL AIR (climb-aware, wind-blind)
  aware     A* on energy planned in the true wind
Primary metric: saving of aware vs still = the value of knowing the wind.
"""
import argparse
import csv
import json
import subprocess
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from energy import ZENG2019
from planner import V_GROUND, Lattice, World, shortcut
from score import STEP, score_path, segment_energies
from wind import downstream_unit, load_wind

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
PAIRS = {"A": ((-250.0, 0.0, 30.0), (250.0, 0.0, 30.0)),
         "B": ((-250.0, -60.0, 30.0), (250.0, -60.0, 30.0))}
DIRECTIONS = tuple(range(0, 360, 30))
DRAG_SCALES = (1.0, 2.0)
MODES = ("fixed", "best")
FIGURE_CASE = {"pair": "B", "from_deg": 0, "hub_speed": 11.0, "leg": "A->B", "drag_scale": 1.0}
METRICS = ("battery_Wh", "soc_pct", "length_m", "time_s", "frac_inflow", "climb_m")


class ZeroWind:
    """Still air everywhere (used to plan the wind-blind 'still' path and for the zero-wind control)."""
    speeds = (0.0,)

    def velocity(self, points_enu, hub_speed, from_deg):
        n = len(np.atleast_2d(points_enu))
        return np.zeros((n, 3)), np.zeros(n, dtype=np.int8)


def pct(new, old):
    return 100.0 * (1.0 - new / old)


def same_shape(p, q):
    return p.shape == q.shape and np.allclose(p, q)


def stats(x):
    x = np.asarray(x, dtype=float)
    return {"n": int(x.size), "mean": float(x.mean()), "median": float(np.median(x)),
            "min": float(x.min()), "max": float(x.max())}


def git_commit():
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=HERE, capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", ".", ":!results"], cwd=HERE,
                               capture_output=True, text=True).stdout.strip()
        return head + ("-dirty" if dirty else "")
    except OSError:
        return "unknown"


def lookup_meta(wind):
    meta = getattr(wind, "meta", None)
    if not meta:
        return None
    return [{"hub_speed_m_s": m.get("hub_speed_m_s"), "run": m.get("run"), "source_commit": m.get("source_commit"),
             "mesh_level": m.get("mesh_level"), "closure": m.get("closure"),
             "lidar_RMSE_m_s": (m.get("lidar_comparison") or {}).get("RMSE_m_s"),
             "lidar_bias_m_s": (m.get("lidar_comparison") or {}).get("bias_m_s")} for m in meta]


def plan(lat, cost, start, goal, wind, hub, deg, mode, drone):
    """Energy-optimal lattice path, then energy-aware shortcutting in the same wind and speed policy."""
    raw, _ = lat.cheapest(cost, start, goal)
    energy = lambda a, b: segment_energies(a, b, wind, hub, deg, mode, drone=drone)
    return raw, shortcut(raw, lat.world, energy)


def plot(lat, wind, hub, deg, paths, y_plane, label, path_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    z0 = 30.0
    world = lat.world
    xs = np.linspace(-300, 300, 241)
    X, Y = np.meshgrid(xs, xs)
    top = np.stack([X.ravel(), Y.ravel(), np.full(X.size, z0)], 1)
    S = np.linalg.norm(wind.velocity(top, hub, deg)[0][:, :2], axis=1).reshape(X.shape)
    blocked = world.hits_obstacle(top).reshape(X.shape)
    zs = np.linspace(world.z_min, world.z_max, 71)
    XZ, ZZ = np.meshgrid(xs, zs)
    side = np.stack([XZ.ravel(), np.full(XZ.size, y_plane), ZZ.ravel()], 1)
    Ss = np.linalg.norm(wind.velocity(side, hub, deg)[0][:, :2], axis=1).reshape(XZ.shape)
    # silhouette of the inflated obstacles seen from the south (any north coordinate)
    sil = np.zeros(XZ.shape, dtype=bool)
    for yv in np.arange(-40.0, 40.1, 1.0):
        sil |= world.hits_obstacle(np.stack([XZ.ravel(), np.full(XZ.size, yv), ZZ.ravel()], 1)).reshape(XZ.shape)
    vmax = float(np.nanmax([np.nanmax(S), np.nanmax(Ss)]))

    colors = {"short": "#1a1a19", "still": "#2a78d6", "aware": "#eb6834"}
    names = {"short": "shortest path", "still": "still-air energy plan", "aware": "wind-aware path"}
    styles = {"short": ":", "still": "--", "aware": "-"}
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 10.5), gridspec_kw={"height_ratios": [3, 1.3]})
    im = ax1.pcolormesh(X, Y, S, cmap="Greys", vmin=0, vmax=1.6 * vmax, shading="auto")
    ax1.contour(X, Y, blocked, levels=[0.5], colors="#555555", linewidths=1, linestyles="--")
    ex = downstream_unit(deg)
    ax1.annotate("", xy=(-200 + 60 * ex[0], 250 + 60 * ex[1]), xytext=(-200, 250),
                 arrowprops={"arrowstyle": "->", "lw": 2, "color": "black"})
    ax1.text(-200, 275, f"wind from {deg} deg, {hub:g} m/s at hub", ha="center", fontsize=9,
             bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8})
    ax1.plot(0, 0, "k^", ms=6)
    for k in ("short", "still", "aware"):
        p = paths[k]
        kw = dict(color=colors[k], lw=2, ls=styles[k], marker="o", ms=4, label=names[k])
        ax1.plot(p[:, 0], p[:, 1], **kw)
        ax2.plot(p[:, 0], p[:, 2], **kw)
    ax1.set_aspect("equal")
    ax1.set_xlabel("east (m)"); ax1.set_ylabel("north (m)")
    ax1.set_title(f"Top view, horizontal wind speed at {z0:g} m (dashed: inflated turbine)\n{label}", fontsize=10)
    ax1.legend(loc="lower left", fontsize=9)
    cbar = fig.colorbar(im, ax=ax1, shrink=0.7, label="horizontal wind speed (m/s)")
    cbar.ax.set_ylim(0, vmax)   # the colormap spans 1.6 x vmax only to keep the darkest greys off the map
    ax2.pcolormesh(XZ, ZZ, Ss, cmap="Greys", vmin=0, vmax=1.6 * vmax, shading="auto")
    ax2.contour(XZ, ZZ, sil, levels=[0.5], colors="#555555", linewidths=1, linestyles="--")
    ax2.set_xlim(-300, 300); ax2.set_ylim(world.z_min, world.z_max)
    ax2.set_xlabel("east (m)"); ax2.set_ylabel("height (m)")
    ax2.set_title(f"Side view: paths projected on east-up; background wind speed at north = {y_plane:g} m; "
                  "dashed: turbine silhouette", fontsize=9)
    fig.tight_layout()
    fig.savefig(path_png, dpi=130)
    plt.close(fig)


def summarise(rows, speeds, key, drag=1.0):
    sel = [r for r in rows if r["drag_scale"] == drag]
    return {"all": stats([r[key] for r in sel]),
            "by_pair": {p: stats([r[key] for r in sel if r["pair"] == p]) for p in PAIRS},
            "by_hub_speed": {f"{s:g}": stats([r[key] for r in sel if r["hub_speed"] == s]) for s in speeds},
            "by_pair_and_hub_speed": {p: {f"{s:g}": stats([r[key] for r in sel if r["pair"] == p and r["hub_speed"] == s])
                                          for s in speeds} for p in PAIRS},
            "by_drag_scale": {f"{d:g}": stats([r[key] for r in rows if r["drag_scale"] == d])
                              for d in DRAG_SCALES if any(r["drag_scale"] == d and key in r for r in rows)}}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--wind", default="cfd", choices=("cfd", "standin"))
    args = ap.parse_args()
    t_start = time.time()
    commit = git_commit()          # before any output is written
    wind, source = load_wind(args.wind)
    speeds = tuple(float(s) for s in wind.speeds)
    drones = {d: replace(ZENG2019, d0=ZENG2019.d0 * d) for d in DRAG_SCALES}
    still_air = ZeroWind()
    print(source)
    OUT.mkdir(exist_ok=True)
    rows, figure = [], None

    for deg in DIRECTIONS:
        lat = Lattice(World(deg))
        legs = []
        for pair, (a, b) in PAIRS.items():
            for leg, (s, g) in (("A->B", (a, b)), ("B->A", (b, a))):
                start, goal = lat.node(s), lat.node(g)
                short_raw, _ = lat.shortest(start, goal)
                legs.append((pair, leg, s, g, start, goal, short_raw, shortcut(short_raw, lat.world)))
        U = {hub: lat.edge_wind(wind, hub) for hub in speeds}                 # one batched query per speed
        U3 = {hub: lat.edge_wind(wind, hub, n_samples=3) for hub in speeds}   # edge-sampling sensitivity
        U0 = np.zeros((1, len(lat.src), 3))
        table = {}
        for drag, drone in drones.items():
            for mode in MODES:
                cost0 = lat.energy_costs(U0, mode, drone=drone)
                still = {}
                for (pair, leg, s, g, start, goal, short_raw, short) in legs:
                    _, still[pair, leg] = plan(lat, cost0, start, goal, still_air, 0.0, deg, mode, drone)
                for hub in speeds:
                    cost = lat.energy_costs(U[hub], mode, drone=drone)
                    for (pair, leg, s, g, start, goal, short_raw, short) in legs:
                        row = table.setdefault((pair, leg, hub, drag), {
                            "from_deg": deg, "hub_speed": hub, "pair": pair, "leg": leg, "drag_scale": drag,
                            "start": s, "goal": g})
                        t0 = time.time()
                        aware_raw, aware = plan(lat, cost, start, goal, wind, hub, deg, mode, drone)
                        row[f"{mode}_t_plan_aware_s"] = round(time.time() - t0, 4)
                        paths = {"short": short, "still": still[pair, leg], "aware": aware,
                                 "short_raw": short_raw, "aware_raw": aware_raw}
                        sc = {k: score_path(p, wind, hub, deg, mode, drone=drone) for k, p in paths.items()}
                        z = {k: score_path(paths[k], still_air, 0.0, deg, mode, drone=drone)["battery_Wh"]
                             for k in ("short", "still")}
                        row[f"{mode}_saving_vs_still_pct"] = pct(sc["aware"]["battery_Wh"], sc["still"]["battery_Wh"])
                        row[f"{mode}_saving_vs_short_pct"] = pct(sc["aware"]["battery_Wh"], sc["short"]["battery_Wh"])
                        row[f"{mode}_zero_wind_saving_vs_short_pct"] = pct(z["still"], z["short"])
                        row[f"{mode}_saving_raw_vs_short_raw_pct"] = pct(sc["aware_raw"]["battery_Wh"],
                                                                        sc["short_raw"]["battery_Wh"])
                        row[f"{mode}_aware_differs_from_still"] = not same_shape(aware, still[pair, leg])
                        for k in ("short", "still", "aware"):
                            for m in METRICS:
                                row[f"{mode}_{k}_{m}"] = sc[k][m]
                            row[f"{mode}_{k}_vertices"] = len(paths[k])
                        row[f"{mode}_any_cutoff"] = any(v["cutoff"] for v in sc.values())
                        if mode == "fixed" and drag == 1.0:
                            _, aware3 = plan(lat, lat.energy_costs(U3[hub], mode, drone=drone), start, goal,
                                             wind, hub, deg, mode, drone)
                            row["fixed_saving_vs_still_pct_3samples"] = pct(
                                score_path(aware3, wind, hub, deg, mode, drone=drone)["battery_Wh"],
                                sc["still"]["battery_Wh"])
                            case = {"pair": pair, "from_deg": deg, "hub_speed": hub, "leg": leg, "drag_scale": drag}
                            if case == FIGURE_CASE:
                                figure = (lat, hub, deg, paths, sc, s[1])
        rows.extend(table.values())
        print(f"from {deg:3d} deg done, {time.time() - t_start:.0f} s", flush=True)

    with open(OUT / "comparison.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})

    headline = {}
    for mode in MODES:
        headline[mode] = {
            "i_saving_vs_still_air_plan_pct": summarise(rows, speeds, f"{mode}_saving_vs_still_pct"),
            "ii_saving_vs_shortest_pct": summarise(rows, speeds, f"{mode}_saving_vs_short_pct"),
            "iii_zero_wind_saving_vs_shortest_pct": summarise(rows, speeds, f"{mode}_zero_wind_saving_vs_short_pct"),
            "aware_differs_from_still_air_plan": {
                p: {"cases": sum(r[f"{mode}_aware_differs_from_still"] for r in rows
                                 if r["pair"] == p and r["drag_scale"] == 1.0),
                    "of": sum(1 for r in rows if r["pair"] == p and r["drag_scale"] == 1.0)} for p in PAIRS},
        }
    headline["fixed"]["i_saving_vs_still_air_plan_pct_3_samples_per_edge"] = summarise(
        rows, speeds, "fixed_saving_vs_still_pct_3samples")
    d1 = [r for r in rows if r["drag_scale"] == 1.0]
    summary = {
        "question": "battery energy saved by planning with the wind, between fixed endpoints around one turbine",
        "wind_source": source,
        "metrics": {
            "i_saving_vs_still_air_plan_pct": "100 (1 - Wh(wind-aware) / Wh(energy plan made in still air)), both "
                                              "scored in the true wind: the value of knowing the wind (PRIMARY)",
            "ii_saving_vs_shortest_pct": "100 (1 - Wh(wind-aware) / Wh(shortest path)) in the true wind",
            "iii_zero_wind_saving_vs_shortest_pct": "100 (1 - Wh(still-air plan) / Wh(shortest)) in still air: "
                                                    "geometry only (the shortest path may climb over the rotor)",
            "fixed": f"constant ground speed {V_GROUND:g} m/s",
            "best": "ground speed chosen per segment from energy.SPEEDS (edges: best_energy_per_metre)",
            "scope": "blocks are for drag scale 1 unless keyed by_drag_scale",
        },
        "headline": headline,
        "drag_sensitivity_saving_vs_still_air_plan_pct": {
            mode: {f"x{d:g}": {f"{s:g}": stats([r[f"{mode}_saving_vs_still_pct"] for r in rows
                                                if r["drag_scale"] == d and r["hub_speed"] == s])["mean"]
                               for s in speeds} for d in DRAG_SCALES} for mode in MODES},
        "frac_path_in_inflow_fallback": {
            p: {k: stats([r[f"fixed_{k}_frac_inflow"] for r in d1 if r["pair"] == p])["mean"]
                for k in ("short", "still", "aware")} for p in PAIRS},
        "cases_with_battery_cutoff": sum(r["fixed_any_cutoff"] or r["best_any_cutoff"] for r in rows),
        "inputs": {
            "preregistered": {"fixed_before_first_cfd_run": True, "endpoint_pairs": PAIRS,
                              "legs": ["A->B", "B->A"], "from_directions_deg": DIRECTIONS,
                              "drag_scales": DRAG_SCALES, "figure_case": FIGURE_CASE,
                              "pair_notes": {"A": "straight line hits the turbine (obstacle-confounded)",
                                             "B": "60 m south of the tower, clear of the inflated rotor"}},
            "planner_commit": commit, "wind_source": source, "lookup_meta": lookup_meta(wind),
            "hub_speeds": speeds,
            "world": {k: getattr(World(0), k) for k in ("half_width", "z_min", "z_max", "margin", "tower_radius",
                                                         "rotor_half_thickness")},
            "lattice": {"h_m": 10.0, "dz_m": 5.0, "connectivity": 26, "edge_wind": "midpoint"},
            "ground_speed_fixed_mps": V_GROUND, "score_step_m": STEP,
            "drone": "energy.ZENG2019, d0 scaled by drag_scale", "battery": "battery.PACK_6S_5000",
            "heuristic": "straight-line distance x min J/m over all edges in this wind (admissible, consistent)",
            "shortcutting": "greedy line of sight; accepted only if collision-free and not costlier in the "
                            "path's own objective (length for shortest, energy for still/aware)",
        },
        "runtime_s": None,
    }
    lat, hub, deg, paths, sc, y_plane = figure
    label = (f"{source.split(' (')[0]}: shortest {sc['short']['battery_Wh']:.3f} Wh, still-air plan "
             f"{sc['still']['battery_Wh']:.3f} Wh, wind-aware {sc['aware']['battery_Wh']:.3f} Wh at {V_GROUND:g} m/s")
    plot(lat, wind, hub, deg, paths, y_plane, label, OUT / "paths.png")
    summary["figure_case"] = dict(FIGURE_CASE, battery_Wh={k: sc[k]["battery_Wh"] for k in ("short", "still", "aware")})
    summary["runtime_s"] = round(time.time() - t_start, 1)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    for mode in MODES:
        h = headline[mode]
        print(f"{mode}: vs still-air plan {h['i_saving_vs_still_air_plan_pct']['by_pair']}")
    print(f"runtime {summary['runtime_s']} s")


if __name__ == "__main__":
    main()
