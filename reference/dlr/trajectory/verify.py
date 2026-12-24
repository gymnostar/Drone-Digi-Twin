#!/usr/bin/env python3
"""Independent checks of the step-5 claims. Each check recomputes something without trusting the planner's
own bookkeeping. Writes results/verify.json.  Usage: .venv/bin/python reference/dlr/trajectory/verify.py"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "atlas"), str(HERE.parent / "planner")]
import run_demo as rd  # noqa: E402
import energy  # noqa: E402
from wind_planner import G0, Problem, Vehicle, Weights, metrics  # noqa: E402

out = {}
atlas, env, boxes, durations = rd.build_scene()
winds = rd.WindCache(atlas)
prob = Problem(boxes, rd.START, rd.GOAL, durations)
base = prob.min_snap()
veh = Vehicle()
wind = winds(rd.THETA, rd.SPEED)
case = rd.run_case(prob, base, veh, wind, env=env, controls=True)

# A. safety: dense samples, clearance from the distance field AND the raw solid mask; box containment
A = {}
for name, (r, _) in case.items():
    t = np.linspace(0, r.pb.total_time, 20001)
    p = r.evaluate(t)
    ijk = np.rint(env.index(p)).astype(int).T
    solid_hit = int((~env.valid[ijk[:, 0], ijk[:, 1], ijk[:, 2]]).sum())
    seg = np.minimum(np.searchsorted(r.pb.tau[1:], t, side="right"), r.pb.m - 1)
    inside = all(boxes[j].contains(p[seg == j]).all() for j in range(r.pb.m))
    A[name] = {"min_clearance_m": float(env.clearance(p).min()), "nearest_node_solid_hits": solid_hit,
               "all_samples_in_their_box": bool(inside),
               "min_height_agl_m": float(env.height_above_terrain(p).min())}
out["A_safety"] = A

# B. constraints: hover at both ends, C4 jumps at junctions
B = {}
for name, (r, _) in case.items():
    T = r.pb.total_time
    hover = max(float(np.abs(r.evaluate([0.0, T], k)).max()) for k in (1, 2, 3))
    jumps = [float(np.abs(r.evaluate(tj - 1e-9, k) - r.evaluate(tj + 1e-9, k)).max())
             for tj in r.pb.tau[1:-1] for k in range(5)]
    B[name] = {"max_end_derivative": hover, "max_junction_jump_d0_to_d4": max(jumps),
               "start_error_m": float(np.abs(r.evaluate(0.0)[0] - rd.START).max()),
               "goal_error_m": float(np.abs(r.evaluate(T)[0] - rd.GOAL).max())}
out["B_constraints"] = B

# C. uniform-wind theorem: identical trajectories, and int K v.W dt equal for two different paths
Xn, Xu = case["thrust, no wind"][0].X, case["thrust, uniform wind"][0].X
Wu = np.array([3.0, -2.0, 0.5])
def coupling(r):
    pb = r.pb
    v = pb.S[1] @ r.X
    return float(veh.K * pb.w_t @ (v @ Wu))
out["C_uniform_theorem"] = {
    "max_controlpoint_diff_nowind_vs_uniform_m": float(np.abs(Xn - Xu).max()),
    "coupling_minsnap": coupling(base), "coupling_sqp": coupling(case["SQP (ours)"][0]),
    "K_W_dot_displacement": float(veh.K * Wu @ (rd.GOAL - rd.START)),
}

# D. two independent wind interpolators agree along the SQP path
r = case["SQP (ours)"][0]
p = r.evaluate(np.linspace(0, r.pb.total_time, 2000))
a = wind(p)
b = atlas.query(p, rd.THETA, rd.SPEED)
ok = np.isfinite(b).all(1)
out["D_interpolators"] = {"max_abs_diff_mps": float(np.abs(a[ok] - b[ok]).max()), "points_compared": int(ok.sum())}

# E. energy integral converged in dt; F. second, independent power model (momentum theory)
E, F = {}, {}
for name, (rr, m) in case.items():
    E[name] = {"dt_0.05": m["energy_J"], "dt_0.005": metrics(rr, veh, wind, dt=0.005)["energy_J"]}
    t = np.linspace(0, rr.pb.total_time, 8001)
    pp, vv = rr.evaluate(t), rr.evaluate(t, 1)
    va = vv - wind(pp)
    P = energy.power_momentum(va, veh.drone) + veh.drone.W * np.maximum(va[:, 2], 0)
    F[name] = float(np.trapezoid(P, t))
out["E_dt_convergence"] = E
out["F_momentum_model_J"] = F
out["F_momentum_saving_pct"] = {k: 100 * (1 - v / F["min-snap"]) for k, v in F.items()}

# G. W(t) Bezier fit used inside the planner vs the raw CFD samples at the quadrature points
W_fit = prob._wind_model(r.X, r.pb, wind, "bezier")
W_raw = wind(r.pb.S[0] @ r.X)
out["G_wind_fit_in_loop"] = {"rmse_mps": float(np.sqrt(np.mean(np.sum((W_fit - W_raw) ** 2, 1)))),
                             "max_mps": float(np.linalg.norm(W_fit - W_raw, axis=1).max())}

# H. robustness of the CFD-map share to arbitrary scenario choices (segments, seed altitude)
H = []
for n_seg in (10, 12, 14):
    for seed_z in (45.0, 47.5, 50.0):
        rd.N_SEG, rd.SEED_Z = n_seg, seed_z
        try:
            _, _, bx, du = rd.build_scene()
            pr = Problem(bx, rd.START, rd.GOAL, du)
            bs = pr.min_snap()
            c = rd.run_case(pr, bs, veh, wind, modes=("paper", "sqp"), controls=True)
            H.append({"segments": n_seg, "seed_z": seed_z, "total_pct": rd.saving(c),
                      "nowind_pct": rd.saving(c, "thrust, no wind"), "paper_pct": rd.saving(c, "paper BCD"),
                      "map_share_pct": 100 * (1 - c["SQP (ours)"][1]["energy_J"] / c["thrust, no wind"][1]["energy_J"])})
        except Exception as e:  # infeasible corridor etc.
            H.append({"segments": n_seg, "seed_z": seed_z, "error": str(e)[:120]})
        print(H[-1])
out["H_robustness"] = H

# I. sanity of the power model numbers
d = veh.drone
out["I_power_sanity"] = {"hover_W": float(energy.power(0.0, 0.0, d)), "mass_kg": veh.mass, "CdA_m2": d.drag_area,
                         "K_Ns_per_m": veh.K, "power_at_10mps_W": float(energy.power(10.0, 0.0, d)),
                         "min_power_speed_mps": float(energy.max_endurance_speed(d)),
                         "max_range_speed_mps": float(energy.max_range_speed(d)),
                         "drag_force_at_10mps_N": float(0.5 * d.rho * d.drag_area * 100), "weight_N": d.W}

# J. did the paper mode actually descend on the true objective?
out["J_paper_mode_history"] = [round(h["J"], 5) for h in case["paper BCD"][0].history]
out["J_sqp_history"] = [round(h["J"], 5) for h in case["SQP (ours)"][0].history if h["accepted"]]

(HERE / "results" / "verify.json").write_text(json.dumps(out, indent=2))
print(json.dumps({k: v for k, v in out.items() if k != "H_robustness"}, indent=1))
