#!/usr/bin/env python3
"""Run the step-3 wind-along-path Bezier regression study on the DLR atlas."""
import argparse
import csv
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DLR = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(DLR / "atlas"))
sys.path.insert(0, str(DLR / "planner"))

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "drone-digi-twin-matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from bezier_wind import fit_piecewise_bezier, regression_metrics, sample_polyline
from planner import Environment, WindField
from wind_atlas import WindAtlas


DEFAULT_PATH = np.array([
    [320.0, 200.0, 45.0],
    [300.0, 200.0, 35.0],
    [80.0, 140.0, 30.0],
    [20.0, 150.0, 30.0],
    [10.0, 160.0, 30.0],
])
DEGREES = (1, 3, 5, 7)
SEGMENTS = (1, 2, 4, 6, 8)


def continuity_for(degree):
    return 0 if degree < 2 else 1


def load_path(path_file):
    if path_file is None:
        return DEFAULT_PATH.copy()
    data = json.loads(Path(path_file).read_text())
    points = data.get("waypoints", data) if isinstance(data, dict) else data
    return np.asarray(points, dtype=float)


def fit_sweep(t_train, w_train, t_truth, w_truth):
    rows, models = [], {}
    mean_speed = float(np.mean(np.linalg.norm(w_truth, axis=1)))
    for degree in DEGREES:
        for segments in SEGMENTS:
            continuity = continuity_for(degree)
            model = fit_piecewise_bezier(t_train, w_train, degree, segments, continuity)
            metrics = regression_metrics(w_truth, model.evaluate(t_truth))
            row = {
                "degree": degree,
                "segments": segments,
                "continuity": continuity,
                "effective_parameters_per_component": model.effective_parameters_per_component,
                "condition_number": model.condition_number,
                **metrics,
                "rmse_over_mean_wind_pct": 100 * metrics["vector_rmse_mps"] / mean_speed,
            }
            rows.append(row)
            models[(degree, segments)] = model
    return rows, models


def save_rows(rows, path):
    columns = [k for k in rows[0] if k != "component_rmse_mps"] + ["rmse_x_mps", "rmse_y_mps", "rmse_z_mps"]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            flat = {k: v for k, v in row.items() if k != "component_rmse_mps"}
            flat.update(dict(zip(("rmse_x_mps", "rmse_y_mps", "rmse_z_mps"), row["component_rmse_mps"])))
            writer.writerow(flat)


def make_figures(atlas, env, wind, waypoints, t_truth, p_truth, w_truth, t_train, w_train,
                 selected, rows, out_dir, theta, speed):
    out_dir.mkdir(parents=True, exist_ok=True)
    colors = ("#0072B2", "#D55E00", "#009E73")
    labels = ("east, $W_x$", "north, $W_y$", "vertical, $W_z$")

    # 1. The spatial path over a representative horizontal wind slice.
    z_index = int(np.argmin(np.abs(atlas.z - 35.0)))
    field = np.linalg.norm(wind.U[:, :, z_index], axis=-1)
    ground = atlas.ground()
    buildings = np.nan_to_num(ground - env.terrain, nan=0.0) > 3.0
    fig, ax = plt.subplots(figsize=(8.2, 6.3))
    image = ax.pcolormesh(atlas.x, atlas.y, np.where(buildings, np.nan, field).T,
                          shading="auto", cmap="viridis")
    ax.contour(atlas.x, atlas.y, buildings.T.astype(float), levels=[0.5], colors="black", linewidths=0.55)
    ax.plot(p_truth[:, 0], p_truth[:, 1], color="white", linewidth=4.0, zorder=3)
    ax.plot(p_truth[:, 0], p_truth[:, 1], color="#D55E00", linewidth=2.2, zorder=4, label="sampled path")
    ax.plot(waypoints[:, 0], waypoints[:, 1], "o", color="#D55E00", mec="white", ms=5, zorder=5, label="waypoints")
    ax.set_aspect("equal")
    ax.set_xlabel("x east (m)")
    ax.set_ylabel("y north (m)")
    ax.set_title(f"Path used for wind regression - wind from {theta:g} deg at {speed:g} m/s")
    fig.colorbar(image, ax=ax, shrink=0.8, label="wind speed at z = 35 m (m/s)")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(out_dir / "path-and-wind.png", dpi=180)
    plt.close(fig)

    # 2. The requested W(t) versus sampled CFD velocities.
    prediction = selected.evaluate(t_truth)
    fig, axes = plt.subplots(3, 1, figsize=(10.5, 7.0), sharex=True)
    for component, ax in enumerate(axes):
        ax.plot(t_truth, w_truth[:, component], color="0.60", linewidth=1.1, label="dense CFD lookup")
        ax.plot(t_train, w_train[:, component], ".", color=colors[component], ms=3.5, alpha=0.7,
                label="samples used in least squares")
        ax.plot(t_truth, prediction[:, component], color=colors[component], linewidth=2.0,
                label=f"Bezier fit ({selected.n_segments} segments, degree {selected.degree})")
        for boundary in selected.breakpoints[1:-1]:
            ax.axvline(boundary, color="0.75", linewidth=0.7)
        ax.set_ylabel(labels[component] + " (m/s)")
        ax.grid(alpha=0.25)
        ax.legend(loc="best", fontsize=8)
    axes[-1].set_xlabel("time along path (s)")
    fig.suptitle("Wind along the trajectory: lookup samples and constrained Bezier regression")
    fig.tight_layout()
    fig.savefig(out_dir / "wind-fit-time-series.png", dpi=180)
    plt.close(fig)

    # 3. Error across degree and segment count.
    matrix = np.array([[next(r["vector_rmse_mps"] for r in rows
                             if r["degree"] == degree and r["segments"] == segments)
                        for segments in SEGMENTS] for degree in DEGREES])
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    image = ax.imshow(matrix, cmap="magma_r", aspect="auto")
    for i in range(len(DEGREES)):
        for j in range(len(SEGMENTS)):
            color = "white" if matrix[i, j] > np.median(matrix) else "black"
            ax.text(j, i, f"{matrix[i, j]:.3f}", ha="center", va="center", color=color, fontsize=9)
    ax.set_xticks(range(len(SEGMENTS)), SEGMENTS)
    ax.set_yticks(range(len(DEGREES)), DEGREES)
    ax.set_xlabel("number of Bezier segments")
    ax.set_ylabel("degree per segment")
    ax.set_title("Dense-path vector RMSE (m/s) - lower is better")
    fig.colorbar(image, ax=ax, label="vector RMSE (m/s)")
    fig.tight_layout()
    fig.savefig(out_dir / "fit-error-heatmap.png", dpi=180)
    plt.close(fig)

    # 4. Accuracy/complexity trend.
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    for degree, color in zip(DEGREES, ("#000000", "#0072B2", "#009E73", "#D55E00")):
        subset = [r for r in rows if r["degree"] == degree]
        ax.plot([r["effective_parameters_per_component"] for r in subset],
                [r["vector_rmse_mps"] for r in subset], "o-", color=color, label=f"degree {degree}")
    ax.set_xlabel("effective fitted parameters per wind component")
    ax.set_ylabel("vector RMSE (m/s)")
    ax.set_title("Accuracy versus model complexity")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "accuracy-vs-complexity.png", dpi=180)
    plt.close(fig)

    # 5. Residuals for the selected model.
    residual = np.linalg.norm(prediction - w_truth, axis=1)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
    axes[0].plot(t_truth, residual, color="#7B3294", linewidth=1.3)
    for boundary in selected.breakpoints[1:-1]:
        axes[0].axvline(boundary, color="0.75", linewidth=0.7)
    axes[0].set_xlabel("time along path (s)")
    axes[0].set_ylabel("vector error (m/s)")
    axes[0].set_title("Residual location")
    axes[0].grid(alpha=0.25)
    axes[1].hist(residual, bins=30, color="#7B3294", alpha=0.8)
    axes[1].axvline(np.percentile(residual, 95), color="#D55E00", linestyle="--", label="95th percentile")
    axes[1].set_xlabel("vector error (m/s)")
    axes[1].set_ylabel("dense samples")
    axes[1].set_title("Residual distribution")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "selected-fit-residuals.png", dpi=180)
    plt.close(fig)


def build_html(summary, rows, path):
    selected = summary["selected_model"]
    rows_json = json.dumps(rows)
    component = selected["component_rmse_mps"]
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Wind-along-path Bezier regression</title>
<style>
:root{{--bg:#f5f7fb;--card:#fff;--ink:#172033;--muted:#5c667a;--line:#dbe1eb;--accent:#1f67d2;--good:#087a55}}
*{{box-sizing:border-box}} body{{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}}
main{{max-width:1120px;margin:auto;padding:28px 20px 64px}} h1{{margin:.2em 0}} h2{{margin-top:2em}} p{{max-width:82ch}}
.hero,.card{{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:18px 22px;margin:14px 0}}
.hero{{border-left:5px solid var(--accent)}} .muted{{color:var(--muted)}} .grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:12px}}
.metric b{{display:block;font-size:1.45rem;color:var(--good)}} label{{font-weight:600}} select{{font:inherit;padding:7px 10px;margin:0 14px 0 6px}}
img{{display:block;width:100%;height:auto;border-radius:10px}} .two{{display:grid;grid-template-columns:1fr 1fr;gap:16px}}
table{{width:100%;border-collapse:collapse}} th,td{{padding:8px;border-bottom:1px solid var(--line);text-align:right}} th:first-child,td:first-child{{text-align:left}}
code{{background:#eef2f7;padding:2px 5px;border-radius:4px}} details{{margin:12px 0}} summary{{cursor:pointer;font-weight:650}}
@media(max-width:760px){{.two{{grid-template-columns:1fr}} select{{display:block;margin:5px 0 12px}}}}
</style></head><body><main>
<section class="hero"><div class="muted">Step 3 deliverable</div><h1>Wind-along-path regression is working on the DLR CFD atlas</h1>
<p>The implementation samples the interpolated 3D wind lookup along a time-parameterised path and solves the paper's linear least-squares problem for a piecewise Bezier wind curve. Adjacent segments are constrained to C1 continuity for degree 3 and above.</p></section>
<section class="grid">
 <div class="card metric"><span class="muted">Selected fit</span><b>{selected['vector_rmse_mps']:.3f} m/s RMSE</b><span>degree {selected['degree']} · {selected['segments']} segments</span></div>
 <div class="card metric"><span class="muted">95th percentile</span><b>{selected['vector_p95_mps']:.3f} m/s</b><span>dense samples along the whole path</span></div>
 <div class="card metric"><span class="muted">Relative error</span><b>{selected['rmse_over_mean_wind_pct']:.2f}%</b><span>of mean wind magnitude on this path</span></div>
 <div class="card metric"><span class="muted">Lookup samples</span><b>{summary['n_training_samples']}</b><span>fit samples; {summary['n_dense_samples']} dense evaluation points</span></div>
</section>
<section class="card"><h2>Explore the degree/segment trade-off</h2>
<label for="degree">Degree</label><select id="degree">{''.join(f'<option>{d}</option>' for d in DEGREES)}</select>
<label for="segments">Segments</label><select id="segments">{''.join(f'<option>{s}</option>' for s in SEGMENTS)}</select>
<div class="grid" style="margin-top:14px"><div><span class="muted">Vector RMSE</span><strong id="rmse"></strong></div><div><span class="muted">P95 error</span><strong id="p95"></strong></div><div><span class="muted">Effective parameters/component</span><strong id="params"></strong></div><div><span class="muted">Condition number</span><strong id="condition"></strong></div></div>
</section>
<h2>Where the samples come from</h2><img src="fig/path-and-wind.png" alt="Path over a horizontal slice of the DLR wind field">
<h2>CFD wind samples versus the fitted W(t)</h2><img src="fig/wind-fit-time-series.png" alt="Three wind components over time with CFD samples and Bezier fit">
<div class="two"><div><h2>Error sweep</h2><img src="fig/fit-error-heatmap.png" alt="Heatmap of vector RMSE by degree and segment count"></div><div><h2>Complexity trade-off</h2><img src="fig/accuracy-vs-complexity.png" alt="Regression error versus effective parameter count"></div></div>
<h2>Selected-model residuals</h2><img src="fig/selected-fit-residuals.png" alt="Residual magnitude over time and histogram">
<section class="card"><h2>What this proves - and what it does not</h2><ul><li>The existing regular-grid atlas can be queried densely without touching the raw OpenFOAM mesh.</li><li>The regression is a linear constrained least-squares solve; it is not a neural surrogate.</li><li>The fitted curve is compact and differentiable, which is the representation needed by the paper's thrust objective.</li><li>This step does not yet optimise the spatial trajectory. Step 5 will compare minimum snap against snap plus thrust using W(t).</li></ul>
<details><summary>Selected component RMSE</summary><p>east: {component[0]:.4f} m/s · north: {component[1]:.4f} m/s · vertical: {component[2]:.4f} m/s</p></details></section>
<p class="muted">Scenario: wind from {summary['theta_deg']:g} degrees at {summary['reference_speed_mps']:g} m/s; constant path speed {summary['path_ground_speed_mps']:g} m/s; source: DLR 12-direction steady RANS atlas.</p>
</main><script>
const rows={rows_json}; const degree=document.getElementById('degree'),segments=document.getElementById('segments');
degree.value='{selected['degree']}'; segments.value='{selected['segments']}';
function update(){{const r=rows.find(x=>x.degree===+degree.value&&x.segments===+segments.value);document.getElementById('rmse').textContent=r.vector_rmse_mps.toFixed(4)+' m/s';document.getElementById('p95').textContent=r.vector_p95_mps.toFixed(4)+' m/s';document.getElementById('params').textContent=r.effective_parameters_per_component;document.getElementById('condition').textContent=r.condition_number.toExponential(2)}}
degree.addEventListener('change',update);segments.addEventListener('change',update);update();
</script></body></html>"""
    path.write_text(html)


def build_tex_numbers(summary, path):
    """Write LaTeX macros so the PDF cannot silently drift from summary.json."""
    selected = summary["selected_model"]
    values = {
        "WindDirection": f"{summary['theta_deg']:g}",
        "ReferenceSpeed": f"{summary['reference_speed_mps']:g}",
        "PathSpeed": f"{summary['path_ground_speed_mps']:g}",
        "PathDuration": f"{summary['path_duration_s']:.1f}",
        "PathLength": f"{summary['path_length_m']:.1f}",
        "TrainingSamples": str(summary["n_training_samples"]),
        "DenseSamples": str(summary["n_dense_samples"]),
        "SelectedDegree": str(selected["degree"]),
        "SelectedSegments": str(selected["segments"]),
        "EffectiveParameters": str(selected["effective_parameters_per_component"]),
        "FitRMSE": f"{selected['vector_rmse_mps']:.3f}",
        "FitMAE": f"{selected['vector_mae_mps']:.3f}",
        "FitPninetyfive": f"{selected['vector_p95_mps']:.3f}",
        "FitMaximum": f"{selected['vector_max_mps']:.3f}",
        "FitRelative": f"{selected['rmse_over_mean_wind_pct']:.2f}",
        "MeanWind": f"{summary['mean_wind_speed_mps']:.2f}",
        "FitRMSEX": f"{selected['component_rmse_mps'][0]:.3f}",
        "FitRMSEY": f"{selected['component_rmse_mps'][1]:.3f}",
        "FitRMSEZ": f"{selected['component_rmse_mps'][2]:.3f}",
        "FitCondition": f"{selected['condition_number']:.1f}",
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("% Generated by run_study.py - do not edit.\n" +
                    "\n".join(f"\\newcommand{{\\{key}}}{{{value}}}" for key, value in values.items()) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--theta", type=float, default=240.0, help="meteorological wind-from direction (deg)")
    parser.add_argument("--wind-speed", type=float, default=8.0, help="10 m reference wind speed (m/s)")
    parser.add_argument("--path-speed", type=float, default=12.0, help="constant ground speed along path (m/s)")
    parser.add_argument("--path", type=Path, help="JSON array, or object with a waypoints array")
    parser.add_argument("--selected-degree", type=int, default=7,
                        help="reference fit; degree 7 matches the paper's trajectory degree")
    parser.add_argument("--selected-segments", type=int, default=4)
    args = parser.parse_args()

    waypoints = load_path(args.path)
    atlas = WindAtlas()
    env = Environment.from_atlas(atlas)
    wind = WindField.from_atlas(atlas, args.theta, args.wind_speed)
    t_truth, p_truth, waypoint_times = sample_polyline(waypoints, args.path_speed, sample_dt=0.05)
    t_train, p_train, _ = sample_polyline(waypoints, args.path_speed, sample_dt=0.25)
    w_truth, w_train = wind.sample(p_truth), wind.sample(p_train)
    if not np.isfinite(w_truth).all() or not np.isfinite(w_train).all():
        raise RuntimeError("path produced non-finite wind samples; move it farther from solid cells")

    rows, models = fit_sweep(t_train, w_train, t_truth, w_truth)
    key = (args.selected_degree, args.selected_segments)
    if key not in models:
        raise ValueError(f"selected model {key} is not in the configured sweep")
    selected = models[key]
    selected_row = next(r for r in rows if (r["degree"], r["segments"]) == key)
    results = HERE / "results"
    figures = HERE / "fig"
    results.mkdir(exist_ok=True)
    save_rows(rows, results / "fit_sweep.csv")
    np.savez_compressed(results / "selected_wind_curve.npz",
                        breakpoints_s=selected.breakpoints,
                        control_points_mps=selected.control_points,
                        degree=selected.degree,
                        continuity=selected.continuity,
                        theta_from_deg=args.theta,
                        reference_speed_mps=args.wind_speed,
                        path_ground_speed_mps=args.path_speed,
                        path_waypoints_m=waypoints,
                        waypoint_times_s=waypoint_times)
    summary = {
        "method": "Huang et al. ACC 2024 equations 8-11; equality-constrained linear least squares",
        "theta_deg": args.theta,
        "reference_speed_mps": args.wind_speed,
        "path_ground_speed_mps": args.path_speed,
        "path_duration_s": float(t_truth[-1]),
        "path_length_m": float(np.linalg.norm(np.diff(waypoints, axis=0), axis=1).sum()),
        "n_training_samples": len(t_train),
        "n_dense_samples": len(t_truth),
        "selected_model": selected_row,
        "mean_wind_speed_mps": float(np.mean(np.linalg.norm(w_truth, axis=1))),
        "waypoints_m": waypoints.tolist(),
    }
    (results / "summary.json").write_text(json.dumps(summary, indent=2))
    make_figures(atlas, env, wind, waypoints, t_truth, p_truth, w_truth, t_train, w_train,
                 selected, rows, figures, args.theta, args.wind_speed)
    build_html(summary, rows, HERE / "report.html")
    build_tex_numbers(summary, HERE / "report" / "numbers.tex")
    print(json.dumps(summary, indent=2))
    print("wrote", HERE / "report.html")


if __name__ == "__main__":
    main()
