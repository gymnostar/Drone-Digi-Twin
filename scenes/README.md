# Wind scenes

**Question:** can we generate wind maps cheaply enough for drone energy planning? The pipeline is geometry → mesh → solve → wind map → planner. There are two scenes: the isolated SWiFT V27 turbine, whose wake was measured by lidar, and Hamburg HafenCity, a real district measured in a wind tunnel. The plan is to place the validated turbine upstream of HafenCity, so a drone flies through buildings and a wake in one scene. The earlier Niigata scene was removed because its wind-tunnel data exists only at 2 m, well below flight height.

Errors compare calculations with lidar or wind-tunnel measurements, **not with real wind at flight height**. These are research results, not flight-safety or physical-validation claims.

## Turbine-only wind lookup and energy comparison

Drone energy work uses the isolated SWiFT turbine, whose inflow and wake are measured. On flat ground the rotor turns into the wind, so a single solved field covers every direction by rotation. Only hub speed needs separate runs.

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

## HafenCity building scene

The EWTL wind tunnel (Universität Hamburg) measured a 1:500 model of HafenCity: 173 points of horizontal wind speed and direction at 25 stations, 3–75 m above the quays, for wind from 110°. The inflow matches Hamburg's 280 m weather mast. Data: Gronemeier et al. 2021, GMD 14:3317, [doi:10.25835/0015082](https://doi.org/10.25835/0015082), CC BY 3.0. It is the only open dataset found with wind speed and direction inside a real district at drone heights.

- **Data:** download the wind-tunnel measurement and simulation-input zips into `hafencity/data/raw/`; the unzip commands are in `hafencity/scripts/prepare.py`. Both folders are ignored by Git.
- **Geometry:** built from the published PALM static driver, whose buildings match the tunnel model. Today's Hamburg city model would not, because the district has been rebuilt since.
- **Run:** `prepare.py`, then `run.py mesh|solve|sample --name <run>`, then `evaluate.py`, all in `hafencity/scripts/`. The coarse run `ref1` has 1.18 M cells and takes about 10 minutes on 8 CPUs.

| `ref1`, speed divided by the speed at 50 m upstream | RMSE | Bias | Hit rate | Mean direction error |
|---|---|---|---|---|
| All 173 points | 0.081 | −0.026 | 88% | 4.1° |
| Below 25 m (73) | 0.116 | −0.068 | 73% | 7.3° |
| 25 m and above (100) | 0.040 | +0.005 | 100% | 1.8° |

- Above the roofs the CFD matches the tunnel closely. At 3 and 10 m it is too slow by about 0.1 of the reference speed, because 4–8 m cells cannot resolve the street canyons.
- There is no mesh-independence study yet, and only one wind direction is published.
- Normalising by the tunnel's own reference (0.97 of the speed at 50 m) gives RMSE 0.087. Both are in `hafencity/results/ref1/metrics.json`, with `scatter.png` and `profiles.png`.

## Model choices

- **OpenFOAM v2306, steady RANS** with the realizable k-epsilon closure (the model of unresolved turbulent mixing) in both scenes.
- **Turbine:** an actuator disk (27 m rotor, 32.1 m hub) slows the air without moving blades, using locked v3 rotor curves. Tower and nacelle drag, swirl and tilt are omitted.
- **Turbine mesh:** an earlier three-mesh check (46k, 155k and 302k cells) changed the lidar wake error by about 0.01 m/s, so the level-2 wake cells (about 3.4 m) are kept.
