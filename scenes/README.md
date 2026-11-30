# Buildings and turbine wind study

**Question:** can we generate wind maps more cheaply while keeping their numerical error small? We tested the full Niigata building district and a SWiFT V27 turbine separately, then solved their interacting flow in one domain. The pipeline is geometry → mesh → solve → wind map → comparison.

| Study | Result | Interpretation |
|---|---|---|
| Isolated turbine | About **6× faster** complete map generation; wake vector RMSE **1.38–1.63%** on three reserved numerical conditions | Successful numerical cost reduction within the tested setup |
| Buildings | **112,358 cells, 81.85 s**; city RMSE **6.42%**, above the 5% target | Cheap solve works, but accuracy target is unmet and stricter references did not converge |
| Buildings + turbine, N wind | **230,898 cells, 249.42 s**, versus **422,894 cells, 525.27 s** for the checked north-wind reference | **2.106×** cold speedup; all four regional velocity and coverage gates passed |
| Buildings + turbine, NE wind | **228,432 cells, 200.40 s**, versus **425,006 cells, 398.86 s** for the checked northeast reference, timed back to back | **1.99×**: all gates passed, 2× target missed by 0.5% |

Errors compare calculations with a numerical reference, **not with real wind**. These are research results, not flight-safety or physical-validation claims. Each timing is a single measured run on Studio (three CPUs, 5 GiB) covering preparation, meshing, solving and extraction.

Targets were fixed before testing in the [frozen protocol](poc-protocol.json): at least 2× faster, vector RMSE ≤5% of incoming speed, P95 ≤15%, coverage ≥95%. They are proof-of-concept targets, not agreed drone tolerances.

**Released for drone work:** N (0°) and NE (45°) coupled wind fields on a common grid. No other heading is validated, and there is one inflow speed.

## Turbine-only wind lookup and energy comparison

The Niigata scene has no measured wind at flight height, so drone energy work uses the isolated SWiFT turbine. Its inflow and wake are measured. On flat ground the rotor turns into the wind, so a single solved field covers every direction by rotation. Only hub speed needs separate runs.

**Lookup.** `turbine/lookup.py` answers `wind(p, V, direction)`. The commands below need a Python environment with NumPy, SciPy and Matplotlib, for example `uv venv .venv && uv pip install --python .venv numpy scipy matplotlib`.

```bash
.venv/bin/python scenes/turbine/lookup.py query 0 0 -100 32.1 --speed 8.7
```

The arguments are the direction the wind comes **from** (degrees), then metres east, north and above the ground, with the tower base at the origin. The query above reports wind blowing south at about 6.6 m/s, inside the wake 100 m downwind.

- **Speeds:** three runs at 6, 8.7 and 11 m/s. Speeds in between are interpolated linearly and have not been checked. 11 m/s is the top of the rotor table.
- **Mesh and closure:** level 2 (about 3.4 m cells in the wake), plus 1.7 m cells below 6.75 m height, with the realizable k-epsilon turbulence model. The grid has 275k cells and solves in about 45 s.
- **Near-ground accuracy:** the upstream profile is within 0.5% of the log law at 5, 10 and 20 m. Values below about 2.5 m are still too slow.
- **Outside the CFD box:** the box is 135 m upstream, 405 m downstream and 135 m to each side. Outside it, the lookup returns the undisturbed inflow profile and status 1.
- **Lidar check:** at 8.7 m/s the wake error is 0.86 m/s RMSE, and the simulated wake is still too fast by 0.60 m/s. Standard k-epsilon on the same mesh scored 1.12 m/s (`turbine/results/lookup-L2G-U8.7`). The 6 and 11 m/s fields have no measurement check.
- **Rebuild:** run `turbine/scripts/prepare.py --level 2 --ground-band --closure realizableKE --roughness 0.011591889764160765 --uhub <V>`, then the `mesh`, `solve`, `sample` and `lookup` stages of `run.py`, then `export_lookup.py`.

**Energy comparison.** `planner/compare.py` plans three paths between fixed endpoints in a 3D grid around the turbine:

- the **shortest** path;
- a **still-air** plan, which is the cheapest path in still air and does not know the wind;
- a **wind-aware** plan, which is the cheapest path in the CFD wind.

All three are scored the same way with Henry's drone power and battery model (`planner/energy.py` and `battery.py`, copied unchanged), at 10 m/s ground speed.

The value of the wind map is the saving of the wind-aware plan over the still-air plan. Comparing against the shortest path mixes in the cost of climbing over the rotor.

```bash
.venv/bin/python scenes/planner/compare.py
```

| Saving of the wind-aware plan over the still-air plan (mean) | 6 m/s | 8.7 m/s | 11 m/s |
|---|---|---|---|
| Drone drag as modelled | 0.08% | 0.15% | 0.26% |
| Drag doubled | 0.94% | 1.72% | 3.19% |

- With the modelled drag, the wind map changes the route in only 6 of the 72 obstacle-free cases (22 with drag doubled).
- On the pair through the turbine, the wind-aware plan is worse than the still-air plan in 18 of 72 cases, by up to 1.8%. The planner is optimal only on its 10 m grid, with wind read at each edge midpoint, followed by greedy shortcuts. Scoring samples the wind every metre along the final path. Reading three points per edge still leaves 16 such cases, so the grid and the greedy shortcuts, not the wind sampling, are the likely cause; this has not been isolated.
- The standard k-epsilon field (1.12 m/s lidar error) gave nearly the same table, so the result does not hinge on the closure.
- A single wake covers a small part of a 500 m route, and these savings are smaller than the CFD error against the lidar.
- The benefit grows with wind speed and drag, which matches the trend Arthur's reference paper reports.
- The model assumes steady wind, steady level flight with no acceleration, and generic drone parameters.

Results are in `planner/results/`: one row per case in `comparison.csv`, the tables in `summary.json`, and one path figure in `paths.png`.

## Query a coupled wind field

Each compressed CSV holds steady mean wind at fixed positions, with inflow metadata and a valid-air column. Positions are local east and north coordinates in metres with height above flat ground. Velocity components point east, north and up, in m/s. Wind direction is the meteorological **from** angle. The grid covers east −200 to 200 m and north −450 to 200 m at 5 m spacing, at heights 5, 10, 20, 32.1, 40, 60 and 80 m. The inflow is 8.7 m/s at 32.1 m with roughness length 0.01158 m. See the [campaign settings](joint/lookup/campaign.json) and [field index](joint/lookup/index.json).

Run from the repository root. No OpenFOAM installation is needed.

```sh
python3 scenes/joint/lookup.py query N 0 -350 20
```

This north-wind wake point has velocity **(0.015, −4.839, 0.056) m/s**. An exact grid point without a CFD sample returns `masked`; a between-grid or outside position returns `unsampled`.

For a planner that receives an arbitrary heading, use `heading`. It never invents a field:

| Requested wind-from heading | What you get | `heading_basis` |
|---|---|---|
| 0° (N) or 45° (NE) | The checked CFD field | `released` |
| Strictly between 0° and 45° | The nearest released field, unrotated; 22.5° goes to N | `nearest_released_unvalidated` |
| Anything else | An error; no field is returned | — |

No accuracy has been measured between the released headings: treat a `nearest_released_unvalidated` value as a placeholder for testing a planner, not as wind for that heading.

```sh
python3 scenes/joint/lookup.py heading 30 0 -350 20
```

As an integration check, these are the velocities (east, north, up) at east −195 m, height 5 m:

| North coordinate (m) | North wind | Northeast wind |
|---:|---|---|
| 5 | (−0.085, −1.374, −0.172) | (−0.389, −0.137, −0.104) |
| 10 | masked | masked |
| 11 | unsampled | unsampled |
| 25 | (−1.030, −3.677, −0.295) | (−3.011, −0.857, −0.287) |

A grid lookup does not test whether a path between two points crosses a wall.

## Use the table in a drone simulation

Between grid nodes use `interpolate`, which blends the eight surrounding nodes linearly. The reader uses only the Python standard library (tested on 3.9.6, the project's AirSim setup). `enu_to_ned` reorders a velocity for AirSim's north-east-down axes.

```python
from scenes.joint.lookup import WindField, enu_to_ned

wind, basis = WindField.for_heading(0)        # load once per inflow heading
u_enu = wind.interpolate(12.3, -341.7, 27.4)  # east, north, height above ground (m)
u_ned = enu_to_ned(u_enu)                     # (north, east, down) in m/s
```

| Result | Meaning | What the simulator should do |
|---|---|---|
| A vector | Steady mean wind | Apply it |
| `None` | A contributing node has no CFD sample: inside a building or within one table cell of a wall | Treat as obstacle or no data; never as calm air |
| `KeyError` | Outside the table (height 5 to 80 m) | Decide explicitly, e.g. stop the episode |

The command-line equivalent is `python3 scenes/joint/lookup.py query N 12.3 -341.7 27.4 --interpolate`. A median interpolated query took 4.9 µs on a MacBook Pro under Python 3.9.6 (five batches of 10,000 positions); loading a field takes about 0.1 s.

**Accuracy between nodes.** Each CFD solution was sampled at 20,000 random positions in the table box and 20,000 in the flight volume. Values are vector RMSE / P95 as a percentage of 8.7 m/s, **in addition to** the field's error against its strict reference.

| Region | N | NE |
|---|---|---|
| Whole table | 2.9% / 5.2% | 2.9% / 5.4% |
| Flight volume (east ±50 m, north −450 to −220 m, 20–60 m high) | 2.5% / 4.8% | 2.2% / 3.6% |
| Rotor wake | 2.5% / 5.3% | 2.7% / 5.4% |
| City below 20 m | 5.6% / 11.5% | 5.7% / 11.5% |

The worst position, (−61, 16, 66) m in a roof shear layer, is 6.6 m/s off for N. About 2% of positions with CFD air return `None` near walls; no position inside a building returned air. The table has no gusts or turbulence. [North check](joint/lookup/N-offgrid-check.json) · [Northeast check](joint/lookup/NE-offgrid-check.json) · [Check script](joint/offgrid_check.py)

## Model choices

- **OpenFOAM v2306, steady RANS** with one realizableKE closure (the model of unresolved turbulent mixing), chosen from turbine development evidence; not shown to be best around buildings.
- **Geometry:** Niigata after-construction buildings scaled from the 1:250 experiment to full size, with a declared neutral atmospheric inflow. It does not recreate the tunnel experiment.
- **Turbine:** an actuator disk (27 m rotor, 32.1 m hub) slows the air without moving blades, using locked v3 rotor curves. Tower and nacelle drag, swirl and tilt are omitted. The hub sits at (0, −280, 32.1) m.
- **Coupling:** buildings and rotor share one velocity and pressure solve. Separate wind fields are never added.
- **Fair comparisons:** the same cells receive rotor force within each direction, and missing samples are not moved or filled.

## Turbine result

The cheap mesh uses about 6.75 m wake cells instead of 1.69 m (112,206 cells instead of 359,334). The 6,496 rotor-force cells and the near-ground band stay fine, and both recipes use the same residual stopping thresholds. Development timing was 131.10 s against 22.06 s. The recipe was frozen before three held-out conditions:

| Speed / roughness | Reference / cheap map time | Speedup | Wake RMSE / incoming speed |
|---|---|---|---|
| 8.0 m/s / 0.008 m | 130.82 / 21.47 s | 6.09× | 1.63% |
| 9.5 m/s / 0.015 m | 135.72 / 22.73 s | 5.97× | 1.38% |
| 8.7 m/s / 0.025 m | 140.82 / 23.38 s | 6.02× | 1.39% |

Each comparison has 19,800/19,800 common wake samples; P95 is 3.26–3.90%. An enlarged domain changes wake RMSE by 0.506% of incoming speed, which is limited sensitivity evidence, not mesh independence. Authoritative reports in [turbine results](turbine/results/) end in `verified-comparison.json`.

## Buildings result

Three strict-reference attempts missed convergence limits and two cheap meshes failed geometry checks. The final cheap solve has RMSE against the provisional reference of 6.42% (city), 7.24% (lower city) and 7.40% (downstream), with coverage 30,301/30,505. No city speedup is certified, and the unused direction holdouts remain untouched. [City summary](buildings/results/poc-study-summary.json)

## Coupled result

The production mesh merges groups of eight interior cells of the snapped reference mesh (27,428 groups for N), keeping boundaries and rotor cells unchanged.

| North-wind region | Common / reference-valid points | Vector RMSE | P95 vector error |
|---|---:|---:|---:|
| City | 30,504 / 30,504 | 0.194 m/s | 0.362 m/s |
| Building wake | 6,354 / 6,354 | 0.193 m/s | 0.391 m/s |
| Rotor wake | 24,200 / 24,200 | 0.117 m/s | 0.233 m/s |
| Flight region | 2,961 / 2,961 | 0.140 m/s | 0.293 m/s |

For NE the weakest region is the building wake at 4.56% of inflow (0.397 m/s, 5,069/5,069 points). The released NE field uses SIMPLEC with equations relaxed by 0.9. An earlier SIMPLEC session measured 2.02×, but the evaluator withheld it because host names differed; the back-to-back retime gave 1.99×. [North metrics](joint/results/poc-N-agglomerated-siblings/metrics.json) · [Strict reference](joint/results/poc-N-reference-tight-transport/metrics.json) · [NE same-session comparison](joint/results/table-NE-simplec-retimed/metrics.json) · [Experiment record](joint/results/optimization-summary.json) · [Trial summary](joint/results/poc-study-summary.json) · Grid checks: [N](joint/lookup/N-grid-check.json), [NE](joint/lookup/NE-grid-check.json)

## Estimating wind between two headings

`estimate` blends the N and NE vectors at each position (along and across the inflow) and rotates the result, for angles 0° to 45°. It has **no accuracy score**. The rotor force also falls on different cells by heading (2,184 for N, 1,810 for NE), which adds numerical uncertainty to comparisons between headings and to this blend.

```sh
python3 scenes/joint/lookup.py estimate scenes/joint/lookup/N.csv.gz scenes/joint/lookup/NE.csv.gz 22.5 0 -350 20
```

The reserved 22.5° (NNE) and 11.25° references never met the strict convergence limits, and **this line of work is closed**. Northwest (315°) also timed out: its solve stopped at 600 s after 975 iterations with residuals above the limits. A direct query took 0.14 µs and this estimate 0.71 µs on Studio ([timings](joint/lookup/query-timing.json)). Verdicts: [NNE SIMPLEC](joint/results/table-NNE-corners/solve-verdict.json), [NNE SIMPLE](joint/results/table-NNE-simple/solve-verdict.json), [11.25°](joint/results/table-NbE-corner/solve-verdict.json), [NW](joint/results/table-NW-oriented/solve-verdict.json).

The four NNE recovery trials and the checkpoint and residual diagnostics were removed from the working tree; their scripts, records and full write-up are in commit `8b3f155`. Among them, the pre-registered NNE run with SIMPLEC equations relaxed by 0.9 completed 936 iterations and failed: crosswind-velocity residual 2.67 × 10⁻⁴, 27 times its limit.

## Checks against measurements

- **Niigata tunnel, early north-wind pilot:** speed-ratio RMSE about 0.198 on 77/80 samples, with unresolved inlet and turbulence metadata. [Plot](buildings/check-niigata-tunnel.png) · [Metrics](buildings/results/baseline-metrics.json)
- **SWiFT lidar:** the initial standard-k–epsilon wake RMSE is about 1.11 m/s. Those periods were already used in development. [Plot](turbine/check-swift-wake.png)

There are no measurements of the combined scene, and no three-level mesh-refinement trend for the coupled study.

## Rebuild a field

Rebuilding needs the pinned raw inputs (not in Git) and the OpenFOAM Docker image. Run from the repository root with fresh case names.

```sh
set -e
study=scenes/joint/study.py
python3 "$study" build --case ne-reference --direction NE --recipe strict
for stage in mesh solve sample evaluate; do python3 "$study" "$stage" --case ne-reference; done
python3 "$study" build --case ne-candidate --direction NE --recipe production --simplec-relaxation 0.9
for stage in mesh solve sample evaluate; do
  python3 "$study" "$stage" --case ne-candidate --reference ne-reference
done
python3 scenes/joint/lookup.py export --case scenes/joint/runs/ne-candidate \
  --results scenes/joint/results/ne-candidate --output /tmp/NE.csv.gz
```

For N, omit `--direction` and `--simplec-relaxation`. Tests: `python3 -m unittest discover -s scenes/joint -p 'test_*.py'`.

## Open the results

```sh
scenes/review-export/Open3D.command turbine-reference
```

Without an argument it opens `joint-baseline` (buildings and turbine, the historical coupled baseline). `turbine-reference` is the isolated turbine on the finer wake mesh. Each scene is a `.vtu` (mesh and fields) plus a `.pvsm` (saved view); in ParaView, use **File → Load State**. All colours use 0–12 m/s. Opening a view runs no simulation.

Start with **Ground**, **Rotor source marker** and **Velocity at rotor height** visible (plus **Simulated building surfaces** for the coupled scene). Use **Vertical wake section** for a side view and **Flow paths** for mean-flow direction. Keep **Saved CFD volume** hidden. Slices and paths are views of one steady field, not extra simulations or drone routes. The coupled scene's wind flows toward negative y; the isolated turbine's x axis points downstream.
