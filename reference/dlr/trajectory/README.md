# Wind-aware Bezier trajectory planner (steps 4-6)

Huang et al. (ACC 2024) Sec. V on the DLR Oberpfaffenhofen CFD atlas: minimum snap vs minimum snap + thrust
with the CFD wind, time-scaled Bezier curves, a box corridor and hover at both ends.

| File | What |
|---|---|
| `bezier.py` | Piecewise time-scaled Bezier algebra: Bernstein basis, derivative maps, quadrature, continuity rows. Everything is a linear map of the control points. |
| `corridor.py` | Safe flight corridor: axis-aligned boxes grown in the atlas grid (>= 5 m clearance). Convex hull property => box bounds on control points. |
| `wind_planner.py` | `Problem.min_snap()` (one QP), `Problem.wind_aware()` (block coordinate descent: Bezier wind regression -> QP -> Newton on time scale). `mode="paper"` freezes W(t) in the QP (Algorithm 1). `mode="sqp"` also linearises the wind with the CFD gradient dU/dx and adds a trust region (Gauss-Newton on the true objective). `metrics()`: thrust-energy integral, Zeng-2019 energy, time, snap, length, clearance, compute time. |
| `run_demo.py` | Scenario (NE->SW across the campus, 12 segments, degree 7, C4, T = 80.5 s), controls, sweeps over direction/speed/drag/weight, time scaling, figures. |
| `drag_calibration.py` | Step 4: slow-flight drag regression (linear vs quadratic, residuals, BIC) and thrust sensitivity to CdA. |
| `tests/` | Derivative maps, C4 + hover, convex hull containment, time-scaling continuity, monotone SQP descent. |

```sh
.venv/bin/python -m pytest reference/dlr/trajectory/tests -q
.venv/bin/python reference/dlr/trajectory/run_demo.py          # ~4 min, writes results/ and fig/ (Git keeps the JSON summaries)
.venv/bin/python reference/dlr/trajectory/drag_calibration.py
```

Needs `cvxpy` (Clarabel QP solver): `.venv/bin/pip install cvxpy`.

## Design decisions

- **Every planner is evaluated in the true CFD wind**, with two energy metrics: the paper's thrust-energy
  integral `∫||f||² dt` and the Zeng 2019 rotor-power model with quadratic drag (Joules, the realistic one).
- **Controls isolate the value of the CFD map.** `thrust, no wind` (W = 0) and `thrust, uniform wind`. With
  linear drag and fixed T, a uniform wind cannot change the optimum: `∫K v·W dt = K W·Δr` is constant.
  Only the spatial structure of the wind moves the path, and that is what the CFD provides.
  `map_value_pct` = saving of the CFD planner over the no-wind thrust planner.
- **Linear drag K** is the secant of the quadratic law at 10 m/s (`Vehicle.K`), and the weight `lam` is
  normalised by the nominal drag force, so a draggier drone feels the wind more (the paper's Fig. 5 trend).
- **Fixed flight time** for the comparison (as in the paper). The Newton time step is shown separately:
  with a free T, the `∫(mg)² dt` hover term pushes the drone to fly fast.
