# Wind along a path: Bezier regression

Step 3 of the Huang et al. (ACC 2024) pipeline. This folder converts dense wind lookup queries along a fixed
trajectory into a compact, differentiable, piecewise Bezier curve `W(t)`.

## Method

For sample times `t_k`, query the existing DLR atlas at the spatial trajectory `B(t_k)` and solve

```text
minimise  sum_k || W(t_k) - wind(B(t_k)) ||^2
```

The Bezier control points enter linearly, so this is least squares. Adjacent segments are constrained in a
null-space solve to have matching value and time derivative (C1 for degree 3 and above). The derivative
constraint uses each segment duration; matching derivatives in the local `[0, 1]` coordinate would be wrong
when segment durations differ.

`bezier_wind.py` is the reusable library. `run_study.py` evaluates degrees 1/3/5/7 and 1/2/4/6/8 segments,
writes the error table, exports the selected control points, and builds the figures and HTML report.

## Run

```sh
.venv/bin/python -m pytest reference/dlr/wind_regression/test_bezier_wind.py -q
.venv/bin/python reference/dlr/wind_regression/run_study.py
```

Optional path input is JSON containing either an array of `[x, y, z]` waypoints or
`{"waypoints": [[...], ...]}`. Coordinates use the DLR atlas frame in metres.

## Outputs

- `results/fit_sweep.csv`: error versus degree and number of segments.
- `results/selected_wind_curve.npz`: documented `W(t)` control points and scenario metadata.
- `results/summary.json`: headline experiment metadata and metrics.
- `fig/` (not in Git): path, time-series fit, model sweep, complexity, and residual figures.
- `report.html` (not in Git): browser report with an interactive degree/segment metric selector.
- `report/wind-along-path-regression.pdf`: written report with the same figures.

This step compresses the wind along a **given** path. It does not yet change the path. The step-5 optimiser
will use `W(t)` inside the thrust objective and compare minimum snap against minimum snap plus thrust.
