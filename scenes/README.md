# Wind scenes

**Question:** can CFD wind maps cut a multirotor's battery use in a real city, cheaply enough to use, and by how much compared with simpler methods? The pipeline is city geometry → mesh → solve → wind map (`hafencity/`) → route and speed planner, scored in a reference wind (`planner/`). The scene is Hamburg HafenCity, a real district measured in a wind tunnel. The earlier SWiFT turbine and Niigata scenes were removed; they stay in Git history (decisions 1 and 8).

Errors compare calculations with wind-tunnel measurements, **not with real wind at flight height**, and the energy results come from a generic drone model. These are research results, not flight-safety claims.

## Design decisions

The goal is a method a drone operator could actually use to cut a multirotor's battery use in a city, using CFD wind maps, with results that hold up against measurements. Every choice below serves that goal; where it departs from the original plan, the reason is given. Status: **done**, **in progress** or **open**.

| # | Decision | Why | Evidence and limits |
|---|---|---|---|
| 1 | **Choose the scene by its measurements first.** Hamburg HafenCity, a 1:500 wind-tunnel model of a real district (EWTL, Universität Hamburg). **Done.** | A wind map is only as trustworthy as the wind measured inside it at drone height. HafenCity is the only open dataset found with wind speed *and* direction at 173 points, 3–75 m above the quays, inside a real district. | Rejected: Niigata (data only at 2 m, speed only), Fröttmaning–Freimann (nearest station 7.5 km away), Berlin urbisphere (lidar data locked until April 2027), Salt Lake City (sloping valley, mostly night-time), DLR campus (no in-canopy measurements at flight height). Limits: wind tunnel, not field; one measured direction (110°). |
| 2 | **Build the city from the published model input, not today's city model.** **Done.** | The wind-tunnel model shows the district as it was; HafenCity has been rebuilt since. | Geometry from the PALM static driver of Gronemeier et al. (2021), resampled to 2 m. |
| 3 | **Replace the tunnel's 3.5 km rough fetch with a fitted inflow profile.** **Done.** | Same incoming wind at a fraction of the cost. | Log-law fit to the measured approach flow (z0 0.66 m, d 5.9 m), error 1.3% of the reference speed. Below 5.9 m the profile is set to zero wind (needed on the finest mesh). |
| 4 | **Steady RANS with the realizable k-epsilon model.** **Done.** | The drone energy model assumes steady wind, and a wind map needs one run per direction; time-resolved LES would cost 100× more per run. Realizable k-epsilon was picked on measurements, not taste. | On the SWiFT turbine it cut the lidar wake error from 1.12 to 0.86 m/s. In HafenCity: error 0.04 of the reference speed at 25 m and above (drone cruise heights), about 0.13 at 3–10 m (street canyons, a known RANS limit). No gusts or turbulence in the planner. |
| 5 | **Three-mesh independence study** (Arthur's requirement), refined uniformly by 1.3×, with rules fixed in advance: a run is finished when the 173 points change by < 0.005 of the reference speed over its last 250 iterations; a mesh is accepted when the next finer one changes them by < 0.02 (RMS). **Done.** | Shows whether the answer depends on the grid. The rules were written before the results so they cannot be tuned. | M1→M2 0.033, M2→M3 0.024: by the rule no mesh is accepted yet. The change shrinks by 28% per step, so a fourth mesh (about 10 M cells) would likely pass (about 0.017). Accuracy against the tunnel does not improve with refinement (RMSE 0.081, 0.083, 0.079), so the remaining error is the model, not the grid. All runs converge 10× below the 0.005 limit. |
| 6 | **Check the mesh against the goal as well:** does the *energy result* change between meshes? **Done.** | For a planning tool, the decision matters more than a 2% wind difference. | Scored in the finest mesh (M3), planning on the coarse M1 map saves 1.15%, on the M2 map 1.14%, with perfect knowledge 1.18%. The coarse mesh (1.2 M cells, about 18 min on 8 cores) is enough for planning, so the atlas uses it. |
| 7 | **Do not resolve the flow at drone scale (1 × 1 m).** Departs from Arthur's early advice. | At district scale that means hundreds of millions of cells, steady RANS cannot be trusted at that scale anyway (decision 4), and decision 6 shows the planner's choices do not change between 4 m and 2.4 m wall cells. | Cells are 2.4–4 m at building walls. |
| 8 | **Drop the wind turbine.** Departs from the original coupled scene. **Done.** | Its effect on drone energy is too small to justify its cost. | On the isolated SWiFT turbine, knowing the wind saved 0.1–0.3% of battery energy. Placed upstream of HafenCity (tested on the coarse mesh), its wake was half as deep as on open ground because city air is twice as turbulent (about 16% vs 8%; an analytic wake model predicts the same ratio), and it changed only 1 of 25 stations. Its thrust depends on wind speed, so every direction would need a run per speed. The work stays in Git history. |
| 9 | **One CFD run per wind direction, scaled to any speed.** **In progress** (12-direction atlas `at-m1` running). | Flow around sharp-edged buildings barely depends on wind speed (Reynolds-number independence), so speed costs nothing extra. Directions and speeds come from Hamburg's real wind climate. | DWD Hamburg-Fuhlsbüttel hourly wind, 2006–2025 (CC BY 4.0). South-west to north-west winds dominate (210–300°: 52% of hours). All 12 sectors are kept because the 4 least frequent still hold 17% of hours. Speeds at the 54.75 m reference: quartiles 3.5 / 5.5 / 7.5 m/s, converted from 10 m with the tunnel's power law (an approximation). The atlas rotates the city on a turntable disc (radius 880 m) so every run keeps the validated inflow; outside the disc an atlas lookup has no value. Only 110° is checked against measurements. |
| 10 | **The planner uses only what an operator has before take-off:** the forecast speed and direction, and the precomputed CFD map for that direction scaled to the forecast speed. It is scored in the finest CFD wind, including forecast errors (±20% speed, ±30° direction). **Done.** | A planner that assumes perfect knowledge of the local wind cannot be deployed. | A planner that knows the scoring wind exactly (P6) is reported only as an upper bound. With ±20% speed error the CFD planner still saves 1.11% / 0.98% (perfect forecast 1.14%). |
| 11 | **Compare a ladder of wind knowledge**, from shortest path to full CFD, separating the effects of route and speed. **Done.** | Answers the practical question: is CFD worth it, or does a weather forecast plus speed adaptation give most of the saving? | At 110°: route only (P7) 0.39%; forecast speeds on the still-air route (P2) 0.71%; forecast-wind route (P3) 0.86%; CFD map (P5) 1.14%; perfect knowledge 1.18%. CFD adds 0.44% over P2 on average (median 0.04%) and is worse than P2 in 18% of flights. |
| 12 | **Let the drone choose its speed per segment.** **Done.** | With wind, most of the saving comes from speed: slower with a tailwind, faster into a headwind. | Fixes a flaw in the earlier SWiFT test, whose "wind-unaware" baseline was allowed to adapt speed to the true wind and so understated the value of knowing the wind. |
| 13 | **Real operating limits:** at most 120 m above ground (EU rule), at least 10 m from buildings, airspeed at most 20 m/s, the drone holds its commanded ground speed (as autopilots do), and missions keep a 20% battery reserve. Planning time is measured. **Done.** | Results must apply to a flight that could happen. | Take-off and landing climbs are the same for every planner and are excluded. The drone's most economical speed (18.3 m/s) is close to the 20 m/s limit, so a still-air plan breaks it in a headwind (decision 18). Planning: 0.14 s per route after a 20 s preparation per wind condition. |
| 14 | **Graph search with per-segment speed optimisation first; smooth trajectories later.** Departs from Arthur's planner order (Bézier minimum-snap with a thrust cost). | A graph handles building obstacles exactly and finds the true optimum on the grid quickly. A smooth trajectory can be fitted to the route afterwards. | Arthur's Bézier planner and the wind-along-path fit are open. |
| 15 | **Use Henry's drone energy and battery model unchanged** (Zeng et al. 2019), guarded by a hash test. | Both team prototypes score energy the same way. | Generic drone parameters; savings double with twice the drag (2.44%) and reach 3.52% for the lighter AirSim quadcopter. Drag calibration is open and is now the largest uncertainty. |
| 16 | **Pre-register the evaluation and report every case.** **Done.** | Endpoints, conditions and headline metric are committed before any result, so they cannot be chosen to flatter the method. | `planner/protocol.json`. Later additions are marked as amendments and reported next to the original. Cases where wind-aware planning loses are reported too. |
| 17 | **Keep the repository minimal.** | Only what the current pipeline uses; older work stays in Git history (Niigata, the turbine, superseded runs). | — |
| 18 | **Amendment 1: the autopilot saturates instead of aborting.** Added after the first evaluation. **Done.** | The pre-registered rule declared a flight failed at any point needing more than 20 m/s airspeed; that excluded 44 of 120 headline cases, mostly still-air flights. Real autopilots slow down on the same track. | Both rules are reported. Under the strict rule 43/120 still-air flights break the limit, against 16 CFD-planned ones (from the M2-vs-M3 difference). Under saturation the still-air plan flies 30% of its path slower than planned. |
| 19 | **A second baseline: forecast speed adaptation on the still-air route (P2).** Added with amendment 1. **Done.** | The fair question for an operator is what CFD adds over a weather app, not over ignoring the wind. | See decision 11. |
| 20 | **Judge convergence at probe points and always run 4000 iterations.** **Done.** | Residual-based stopping ended the finest mesh at 453 iterations while the points were still moving (0.0067 > 0.005). | The finished runs change by < 0.0006 of the reference speed over their last 250 iterations. |
| 21 | **Amendment 2: evaluate every direction, weighted by the climate.** Pre-registered before any atlas result. **In progress.** | An operator meets every wind direction, and Hamburg's common ones are not the measured one. | The atlas is both map and scoring wind there (an upper bound); decision 6 shows the coarse map loses almost nothing against a finer scoring wind. |

## HafenCity wind maps

The EWTL wind tunnel (Universität Hamburg) measured a 1:500 model of HafenCity: 173 points of horizontal wind speed and direction at 25 stations, 3–75 m above the quays, for wind from 110°. The inflow matches Hamburg's 280 m weather mast. Data: Gronemeier et al. 2021, GMD 14:3317, [doi:10.25835/0015082](https://doi.org/10.25835/0015082), CC BY 3.0.

- **Data:** download the wind-tunnel measurement and simulation-input zips into `hafencity/data/raw/`; the unzip commands are in `hafencity/scripts/prepare.py`. Both folders are ignored by Git.
- **One run:** `prepare.py --base <cell m> [--from-deg THETA]`, then `run.py mesh|solve|sample --name <run>`, then `evaluate.py` (accuracy against the tunnel, 110° only) and `export_lookup.py` (wind map), all in `hafencity/scripts/`. `meshstudy.py` builds the three-mesh table, `atlas.py --prefix at-m1 --base 16` runs every direction in turn, and `wind_climate.py` derives the directions and speeds from the DWD record.
- **Wind maps** are written to `hafencity/lookup/<run>/D<THETA>.npz` (ignored by Git, about 22 MB each) and read by `hafencity/lookup.py`:

```bash
.venv/bin/python scenes/hafencity/lookup.py query 110 4300 1200 40 --u-ref 5.5 --directory scenes/hafencity/lookup/ms-m3
```

This returns the wind at x 4300, y 1200 (city frame: +x points to bearing 290°, +y to 200°), 40 m above the water, for wind from 110° at 5.5 m/s reference speed: about 4.7 m/s, status 0 (CFD value).

| Mesh | Base cell | Cells | RMSE all | RMSE ≥ 25 m | RMSE 3 m | Change to next mesh |
|---|---|---|---|---|---|---|
| `ms-m1` | 16 m | 1.20 M | 0.081 | 0.040 | 0.140 | 0.033 |
| `ms-m2` | 12.31 m | 2.22 M | 0.083 | 0.043 | 0.139 | 0.024 |
| `ms-m3` | 9.47 m | 4.62 M | 0.079 | 0.041 | 0.128 | — |

Errors are wind speed divided by the speed 50 m upstream. Per-run metrics, scatter and profile plots are in `hafencity/results/ms-m*/`; the mesh table is in `hafencity/results/meshstudy/`; the climate is in `hafencity/results/wind-climate.json`.

## City planner comparison

`planner/city.py` runs the pre-registered comparison in `planner/protocol.json`: 40 origin–destination pairs (600–1400 m, quays and flat roofs, fixed seed), three reference wind speeds, two drones, two drag factors, forecast errors, and the planner ladder P0–P7 (shortest path; still-air plan; still-air route with forecast speeds; forecast-wind route; coarse CFD map; medium CFD map; perfect knowledge; CFD route at fixed speed). Every flight is scored in the finest CFD wind with Henry's energy and battery model (`planner/energy.py`, `battery.py`, unchanged) under both execution rules.

```bash
.venv/bin/python scenes/planner/city.py                  # wind from 110 deg, about 11 min on 6 cores
.venv/bin/python scenes/planner/city.py --atlas at-m1    # every atlas direction, climate-weighted
.venv/bin/python -m unittest discover -s scenes/planner
```

Headline at 110° (amendment 1, generic drone, perfect forecast, 120 flights): planning on the CFD map saves **1.14%** of propulsion energy on average against the still-air plan (median 0.61%; 0.55% at 3.5 m/s to 1.82% at 7.5 m/s) and 0.44% against forecast speed adaptation (median 0.04%). Results are in `planner/results/city/` (`summary.json`, one row per flight in `comparison.csv`, `ladder.png`, `paths.png`) and, for all directions, `planner/results/atlas/`.

## Model choices

- **OpenFOAM v2306, steady RANS** with the realizable k-epsilon closure (the model of unresolved turbulent mixing), run in Docker (image pinned by digest in `hafencity/scripts/run.py`).
- **Planner graph:** 10 m horizontal and 5 m vertical spacing, 26 neighbours plus horizontal knight moves, exact Dijkstra search, then line-of-sight shortcuts and per-segment speed choice (2–20 m/s ground speed).
- **Wind along an edge:** the mean of the two ends and the midpoint for planning; the scoring wind is sampled every 2 m.
