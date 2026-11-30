# Wind scenes

**Question:** can we generate wind maps cheaply enough for drone energy planning? The pipeline is geometry → mesh → solve → wind map → planner. There are two scenes: the isolated SWiFT V27 turbine, whose wake was measured by lidar, and Hamburg HafenCity, a real district measured in a wind tunnel. The plan is to place the validated turbine upstream of HafenCity, so a drone flies through buildings and a wake in one scene. The earlier Niigata scene was removed because its wind-tunnel data exists only at 2 m, well below flight height.

Errors compare calculations with lidar or wind-tunnel measurements, **not with real wind at flight height**. These are research results, not flight-safety or physical-validation claims.

## Design decisions

The goal is a method a drone operator could actually use to cut a multirotor's battery use in a city, using CFD wind maps, with results that hold up against measurements. Every choice below serves that goal; where it departs from the original plan, the reason is given. Status: **done**, **in progress** or **open**.

| # | Decision | Why | Evidence and limits |
|---|---|---|---|
| 1 | **Choose the scene by its measurements first.** Hamburg HafenCity, a 1:500 wind-tunnel model of a real district (EWTL, Universität Hamburg). **Done.** | A wind map is only as trustworthy as the wind measured inside it at drone height. HafenCity is the only open dataset found with wind speed *and* direction at 173 points, 3–75 m above the quays, inside a real district. | Rejected: Niigata (data only at 2 m, speed only), Fröttmaning–Freimann (nearest station 7.5 km away), Berlin urbisphere (lidar data locked until April 2027), Salt Lake City (sloping valley, mostly night-time), DLR campus (no in-canopy measurements at flight height). Limits: wind tunnel, not field; one measured direction (110°). |
| 2 | **Build the city from the published model input, not today's city model.** **Done.** | The wind-tunnel model shows the district as it was; HafenCity has been rebuilt since. | Geometry from the PALM static driver of Gronemeier et al. (2021), resampled to 2 m. |
| 3 | **Replace the tunnel's 3.5 km rough fetch with a fitted inflow profile.** **Done.** | Same incoming wind at a fraction of the cost. | Log-law fit to the measured approach flow (z0 0.66 m, d 5.9 m), error 1.3% of the reference speed. Below 5.9 m the profile is set to zero wind (needed on the finest mesh). |
| 4 | **Steady RANS with the realizable k-epsilon model.** **Done.** | The drone energy model assumes steady wind, and a wind map needs one run per direction; time-resolved LES would cost 100× more per run. Realizable k-epsilon was picked on measurements, not taste. | On the SWiFT turbine it cut the lidar wake error from 1.12 to 0.86 m/s. In HafenCity: error 0.04 of the reference speed at 25 m and above (drone cruise heights), about 0.13 at 3–10 m (street canyons, a known RANS limit). No gusts or turbulence in the planner. |
| 5 | **Three-mesh independence study** (Arthur's requirement), refined uniformly by 1.3×, with rules fixed in advance: stop iterating when the 173 points change by < 0.005 of the reference speed; accept a mesh when the next finer one changes them by < 0.02 (RMS). **In progress.** | Shows the answer does not depend on the grid. The stopping rules were written before the results so they cannot be tuned. | Coarse→medium: 0.033 (coarse rejected). Accuracy against the tunnel is unchanged between meshes (RMSE 0.081 → 0.083): refinement moves individual points, not the overall error. |
| 6 | **Check the mesh against the goal as well:** does the *energy result* change between meshes? **Open.** | For a planning tool, the decision matters more than a 2% wind difference. | — |
| 7 | **Do not resolve the flow at drone scale (1 × 1 m).** Departs from Arthur's early advice. | At district scale that means hundreds of millions of cells, and steady RANS cannot be trusted at that scale anyway (point 4). | Cells are 2.4–4 m at building walls. |
| 8 | **Drop the wind turbine.** Departs from the original coupled scene. **Done.** | Its effect on drone energy is too small to justify its cost. | On the isolated SWiFT turbine, knowing the wind saved 0.1–0.3% of battery energy (PR 10). Placed upstream of HafenCity (tested on the coarse mesh), its wake was half as deep as on open ground because city air is twice as turbulent (about 16% vs 8%; an analytic wake model predicts the same ratio), and it changed only 1 of 25 stations. Its thrust depends on wind speed, so every direction would need a run per speed. The work stays in Git history. |
| 9 | **One CFD run per wind direction, scaled to any speed.** **In progress.** | Flow around sharp-edged buildings barely depends on wind speed (Reynolds-number independence), so speed costs nothing extra. Directions and speeds come from Hamburg's real wind climate. | DWD Hamburg-Fuhlsbüttel hourly wind, 2006–2025 (CC BY 4.0). South-west to north-west winds dominate (210–300°: 51% of hours). All 12 sectors are kept because the 4 least frequent still hold 17% of hours. Speeds at the 54.75 m reference: quartiles 3.5 / 5.5 / 7.5 m/s, converted from 10 m with the tunnel's power law (an approximation). Hamburg's winds are moderate, which limits how much wind can matter. Only 110° is checked against measurements; other directions reuse the same model. |
| 10 | **The planner uses only what an operator has before take-off:** the forecast or airport wind, mapped onto the nearest precomputed CFD direction and scaled to the forecast speed. It is scored in the "true" CFD wind, including forecast errors (±20% speed). **In progress.** | A planner that assumes perfect knowledge of the local wind cannot be deployed. | A planner that knows the CFD field exactly is reported only as an upper bound. |
| 11 | **Compare a ladder of wind knowledge**, from shortest path to full CFD, separating the effects of route and speed. **In progress.** | Answers the practical question: is CFD worth it, or does a weather station plus speed adaptation give most of the saving? It also answers the original question of how cheap the CFD can be. | Rungs: shortest path; still-air energy route; still-air route with forecast-based speeds; forecast-wind route; coarse CFD; fine CFD; perfect knowledge. |
| 12 | **Let the drone choose its speed per segment.** | With wind, most of the saving comes from speed: slower with a tailwind, faster into a headwind. | Fixing a flaw in the earlier SWiFT test: its "wind-unaware" baseline was allowed to adapt speed to the true wind, so it understated the value of knowing the wind. |
| 13 | **Real operating limits:** at most 120 m above ground (EU rule), at least 10 m from buildings, airspeed at most 20 m/s, the drone holds its commanded ground speed (as autopilots do), and missions keep a 20% battery reserve. Planning time is measured. **In progress.** | Results must apply to a flight that could happen. | Take-off and landing climbs are the same for every planner and are excluded. |
| 14 | **Graph search with per-segment speed optimisation first; smooth trajectories later.** Departs from Arthur's planner order (Bézier minimum-snap with a thrust cost). | A graph handles building obstacles exactly and finds the true optimum on the grid quickly. A smooth trajectory can be fitted to the route afterwards. | Arthur's Bézier planner and the wind-along-path fit are open. |
| 15 | **Use Henry's drone energy and battery model unchanged** (Zeng et al. 2019), guarded by a hash test. | Both team prototypes score energy the same way. | Generic drone parameters; drag uncertain (doubled-drag case reported). Arthur's drag calibration is open. |
| 16 | **Pre-register the evaluation and report every case.** | Endpoints, conditions and headline metric are committed before any result, so they cannot be chosen to flatter the method. | Cases where wind-aware planning loses are reported too. |
| 17 | **Keep the repository minimal.** | Only what the current pipeline uses; older work stays in Git history (Niigata, the turbine, superseded runs). | — |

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
