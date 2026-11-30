"""Does a wind-aware path around the SWiFT turbine use less battery energy than the shortest path?

    .venv/bin/python scenes/planner/compare.py [--wind auto|cfd|standin]

Fixed in advance (never tuned to the result): two endpoint pairs at 30 m, one along the east axis and one
along the north axis, both flown in both directions; wind FROM 0, 30, ..., 330 deg; every hub speed the
wind source offers. For every case both planners use the same lattice, obstacles and endpoints, and both
paths are scored by score.score_path in the same wind. Outputs go to scenes/planner/results/.
"""
import argparse
import csv
import json
import subprocess
import time
from pathlib import Path

import numpy as np

from planner import V_GROUND, Lattice, World, shortcut
from score import STEP, propulsion_energy, score_path
from wind import ROTOR_DIAMETER, HUB_HEIGHT, downstream_unit, load_wind

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
PAIRS = {"east_axis": ((-250.0, 0.0, 30.0), (250.0, 0.0, 30.0)),
         "north_axis": ((0.0, -250.0, 30.0), (0.0, 250.0, 30.0))}
DIRECTIONS = tuple(range(0, 360, 30))
FIGURE_CASE = (270, 1, "east_axis", 0)   # from_deg, index into wind.speeds, pair, leg (0 = A->B); fixed in advance


class ZeroWind:
    """Still air everywhere: the control that shows how much 'saving' comes from geometry (climbs), not wind."""
    speeds = (0.0,)

    def velocity(self, points_enu, hub_speed, from_deg):
        n = len(np.atleast_2d(points_enu))
        return np.zeros((n, 3)), np.zeros(n, dtype=np.int8)


def length(a, b):
    return float(np.linalg.norm(b - a))


def run_case(lat, wind, hub, deg, start, goal, mode, shortest_raw, n_samples=1):
    """Plan the wind-aware path, shortcut both paths with their own objective, score all four."""
    cost = lat.energy_costs(wind, hub, mode, n_samples=n_samples)
    aware_raw, _ = lat.cheapest(cost, start, goal)
    energy = lambda a, b: propulsion_energy(np.array([a, b]), wind, hub, deg, mode)
    paths = {"short_raw": shortest_raw, "aware_raw": aware_raw,
             "short": shortcut(shortest_raw, lat.world, length), "aware": shortcut(aware_raw, lat.world, energy)}
    return paths, {k: score_path(p, wind, hub, deg, mode) for k, p in paths.items()}


def saving(s):
    return {"saving_pct": 100.0 * (1.0 - s["aware"]["battery_Wh"] / s["short"]["battery_Wh"]),
            "saving_raw_pct": 100.0 * (1.0 - s["aware_raw"]["battery_Wh"] / s["short_raw"]["battery_Wh"])}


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


def plot(lat, wind, hub, deg, paths, label, path_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    z0 = 30.0
    xs = np.linspace(-300, 300, 241)
    X, Y = np.meshgrid(xs, xs)
    U, _ = wind.velocity(np.stack([X.ravel(), Y.ravel(), np.full(X.size, z0)], 1), hub, deg)
    S = np.hypot(U[:, 0], U[:, 1]).reshape(X.shape)
    blocked = lat.world.hits_obstacle(np.stack([X.ravel(), Y.ravel(), np.full(X.size, z0)], 1)).reshape(X.shape)
    zs = np.linspace(lat.world.z_min, lat.world.z_max, 71)
    XZ, ZZ = np.meshgrid(xs, zs)
    side_pts = np.stack([XZ.ravel(), np.zeros(XZ.size), ZZ.ravel()], 1)
    Us, _ = wind.velocity(side_pts, hub, deg)
    Ss = np.hypot(Us[:, 0], Us[:, 1]).reshape(XZ.shape)
    side_block = lat.world.hits_obstacle(side_pts).reshape(XZ.shape)
    vmax = float(np.nanmax([S.max(), Ss.max()]))

    colors = {"short": "#1a1a19", "aware": "#eb6834"}
    names = {"short": "shortest path", "aware": "wind-aware path"}
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 10.5), gridspec_kw={"height_ratios": [3, 1.3]})
    im = ax1.pcolormesh(X, Y, S, cmap="Blues", vmin=0, vmax=1.6 * vmax, shading="auto")
    ax1.contour(X, Y, blocked, levels=[0.5], colors="#555555", linewidths=1, linestyles="--")
    ex = downstream_unit(deg)
    perp = np.array([-ex[1], ex[0]]) * ROTOR_DIAMETER / 2
    ax1.plot([-perp[0], perp[0]], [-perp[1], perp[1]], color="black", lw=3, solid_capstyle="round")
    ax1.plot(0, 0, "ko", ms=4)
    ax1.annotate("", xy=(-200 + 60 * ex[0], 250 + 60 * ex[1]), xytext=(-200, 250),
                 arrowprops={"arrowstyle": "->", "lw": 2, "color": "black"})
    ax1.text(-200, 275, f"wind from {deg} deg, {hub:g} m/s at hub", ha="center", fontsize=9,
             bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8})
    for k in ("short", "aware"):
        p = paths[k]
        ax1.plot(p[:, 0], p[:, 1], color=colors[k], lw=2, marker="o", ms=4, label=names[k])
        ax2.plot(p[:, 0], p[:, 2], color=colors[k], lw=2, marker="o", ms=4, label=names[k])
    ax1.set_aspect("equal")
    ax1.set_xlabel("east (m)"); ax1.set_ylabel("north (m)")
    ax1.set_title(f"Top view, horizontal wind speed at {z0:g} m (dashed: inflated obstacles)\n{label}", fontsize=10)
    ax1.legend(loc="lower left", fontsize=9)
    cbar = fig.colorbar(im, ax=ax1, shrink=0.7, label="horizontal wind speed (m/s)")
    cbar.ax.set_ylim(0, vmax)   # the colormap spans 1.6 x vmax only to keep the darkest blues off the map
    ax2.pcolormesh(XZ, ZZ, Ss, cmap="Blues", vmin=0, vmax=1.6 * vmax, shading="auto")
    ax2.contour(XZ, ZZ, side_block, levels=[0.5], colors="#555555", linewidths=1, linestyles="--")
    half = ROTOR_DIAMETER / 2 * abs(np.array([0.0, 1.0]) @ np.array([-ex[1], ex[0]]))   # disc seen in y = 0 plane
    ax2.plot([0, 0], [0, HUB_HEIGHT], color="black", lw=2)
    ax2.plot([0, 0], [HUB_HEIGHT - half, HUB_HEIGHT + half], color="black", lw=3)
    ax2.set_xlim(-300, 300); ax2.set_ylim(lat.world.z_min, lat.world.z_max)
    ax2.set_xlabel("east (m)"); ax2.set_ylabel("height (m)")
    ax2.set_title("Side view (paths projected on north = 0; background: wind speed in that plane)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path_png, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--wind", default="auto", choices=("auto", "cfd", "standin"))
    args = ap.parse_args()
    t_start = time.time()
    commit = git_commit()          # before any output is written
    wind, source = load_wind(args.wind)
    speeds = tuple(float(s) for s in wind.speeds)
    print(source)
    OUT.mkdir(exist_ok=True)
    rows, figure_paths = [], None

    for deg in DIRECTIONS:
        lat = Lattice(World(deg))
        for pair, (a, b) in PAIRS.items():
            for leg, (s, g) in enumerate(((a, b), (b, a))):
                start, goal = lat.node(s), lat.node(g)
                t0 = time.time()
                shortest_raw, _ = lat.shortest(start, goal)
                t_short = time.time() - t0
                control, still_air_path = {}, {}
                for m in ("fixed", "best"):
                    p0, sc0 = run_case(lat, ZeroWind(), 0.0, deg, start, goal, m, shortest_raw)
                    control[m], still_air_path[m] = saving(sc0)["saving_pct"], p0["aware"]
                for si, hub in enumerate(speeds):
                    row = {"from_deg": deg, "hub_speed": hub, "pair": pair, "leg": "A->B" if leg == 0 else "B->A",
                           "start": s, "goal": g, "t_plan_short_s": round(t_short, 4)}
                    for mode in ("fixed", "best"):
                        t0 = time.time()
                        paths, sc = run_case(lat, wind, hub, deg, start, goal, mode, shortest_raw)
                        row[f"{mode}_t_plan_aware_s"] = round(time.time() - t0, 4)
                        row.update({f"{mode}_{k}": v for k, v in saving(sc).items()})
                        row[f"{mode}_saving_zero_wind_pct"] = control[mode]
                        # wind-blind but climb-aware reference: energy-optimal path planned in still air,
                        # scored in the true wind; isolates what knowing the wind is worth
                        still = score_path(still_air_path[mode], wind, hub, deg, mode)
                        row[f"{mode}_stillair_battery_Wh"] = still["battery_Wh"]
                        row[f"{mode}_saving_vs_stillair_pct"] = 100.0 * (1.0 - sc["aware"]["battery_Wh"] / still["battery_Wh"])
                        for k in ("short", "aware"):
                            for m in ("battery_Wh", "soc_pct", "prop_J", "length_m", "time_s", "frac_inflow", "climb_m"):
                                row[f"{mode}_{k}_{m}"] = sc[k][m]
                            row[f"{mode}_{k}_vertices"] = len(paths[k])
                        row[f"{mode}_any_cutoff"] = any(v["cutoff"] for v in sc.values())
                        if mode == "fixed" and (deg, si, pair, leg) == FIGURE_CASE:
                            figure_paths = (lat, hub, deg, paths, sc)
                    # sensitivity to wind sampling along edges: 3 samples per edge instead of the midpoint
                    _, sc3 = run_case(lat, wind, hub, deg, start, goal, "fixed", shortest_raw, n_samples=3)
                    row["fixed_saving_pct_3samples"] = saving(sc3)["saving_pct"]
                    rows.append(row)
        print(f"from {deg:3d} deg done, {time.time() - t_start:.0f} s")

    with open(OUT / "comparison.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})

    def block(key):
        return {"all": stats([r[key] for r in rows]),
                "by_hub_speed": {f"{s:g}": stats([r[key] for r in rows if r["hub_speed"] == s]) for s in speeds},
                "by_pair": {p: stats([r[key] for r in rows if r["pair"] == p]) for p in PAIRS}}

    lat, hub, deg, paths, sc = figure_paths
    summary = {
        "question": "battery energy saving of the wind-aware path vs the shortest path, same endpoints and wind",
        "saving_definition": "100 * (1 - battery_Wh(wind-aware) / battery_Wh(shortest)); both shortcut, scored densely",
        "zero_wind_control": "same saving with the wind set to zero: the part due to geometry (the shortest path "
                             "climbs over the rotor; climbing costs W*dz, descent gives nothing back), not wind",
        "saving_vs_still_air_plan": "wind-aware path vs the energy-optimal path planned in still air, both scored "
                                    "in the true wind: the part of the saving that comes from knowing the wind",
        "inputs": {
            "wind_source": source, "git_commit": commit, "hub_speeds": speeds, "from_directions_deg": DIRECTIONS,
            "endpoint_pairs": PAIRS, "legs": ["A->B", "B->A"],
            "world": {k: getattr(World(0), k) for k in ("half_width", "z_min", "z_max", "margin", "tower_radius",
                                                         "rotor_half_thickness")},
            "lattice": {"h_m": 10.0, "dz_m": 5.0, "connectivity": 26, "edge_wind": "midpoint"},
            "ground_speed_fixed_mps": V_GROUND, "score_step_m": STEP,
            "drone": "energy.ZENG2019", "battery": "battery.PACK_6S_5000",
            "heuristic": "straight-line distance x min J/m over all edges of the graph in this wind (admissible)",
        },
        "fixed_speed": {"saving_pct": block("fixed_saving_pct"), "saving_raw_pct": block("fixed_saving_raw_pct"),
                        "saving_pct_3samples_per_edge": block("fixed_saving_pct_3samples"),
                        "zero_wind_control_saving_pct": block("fixed_saving_zero_wind_pct"),
                        "saving_vs_still_air_plan_pct": block("fixed_saving_vs_stillair_pct")},
        "best_speed_per_segment": {"saving_pct": block("best_saving_pct"),
                                   "zero_wind_control_saving_pct": block("best_saving_zero_wind_pct"),
                                   "saving_vs_still_air_plan_pct": block("best_saving_vs_stillair_pct"),
                                   "saving_raw_pct": block("best_saving_raw_pct")},
        "cases_with_battery_cutoff": sum(r["fixed_any_cutoff"] or r["best_any_cutoff"] for r in rows),
        "figure_case": {"from_deg": deg, "hub_speed": hub, "pair": FIGURE_CASE[2], "leg": "A->B",
                        "battery_Wh": {k: sc[k]["battery_Wh"] for k in ("short", "aware")}},
        "runtime_s": None,
    }
    label = (f"{source.split(' (')[0]}: shortest {sc['short']['battery_Wh']:.2f} Wh, "
             f"wind-aware {sc['aware']['battery_Wh']:.2f} Wh at {V_GROUND:g} m/s ground speed")
    plot(lat, wind, hub, deg, paths, label, OUT / "paths.png")
    summary["runtime_s"] = round(time.time() - t_start, 1)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    f = summary["fixed_speed"]["saving_pct"]["all"]
    b = summary["best_speed_per_segment"]["saving_pct"]["all"]
    sv = summary["fixed_speed"]["saving_vs_still_air_plan_pct"]["all"]
    z = summary["fixed_speed"]["zero_wind_control_saving_pct"]["all"]
    print(f"zero-wind control {z['mean']:.2f} %; vs still-air plan: mean {sv['mean']:.2f} %, max {sv['max']:.2f} %")
    print(f"{source}\nfixed {V_GROUND:g} m/s: saving mean {f['mean']:.2f} %, median {f['median']:.2f} %, "
          f"min {f['min']:.2f} %, max {f['max']:.2f} %\nbest speed per segment: mean {b['mean']:.2f} %, "
          f"median {b['median']:.2f} %\nruntime {summary['runtime_s']} s")


if __name__ == "__main__":
    main()
