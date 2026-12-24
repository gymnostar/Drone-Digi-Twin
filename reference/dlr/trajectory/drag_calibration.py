#!/usr/bin/env python3
"""Step 4: drag calibration from simulated slow flights + sensitivity of the thrust estimate to Cd.

Method (Huang et al. eq. 14-16): fly in still air (u = 0), log a, v and thrust f R e3; the residual force
    y = m a - f R e3 + m g e3 = f_d(-v)
is the drag. Regress y on the airspeed with (i) the paper's LINEAR model y = -K v and (ii) the quadratic
law y = -1/2 rho CdA |v| v. The 'truth' simulator uses the quadratic law of the Zeng 2019 drone
(CdA = 0.0151 m^2) plus IMU/thrust noise; slow flights (<= 6 m/s) like the paper's Crazyflie tests.

Literature anchors for CdA of a ~2 kg quad: 0.01-0.03 m^2 (frontal area ~0.03-0.05 m^2, Cd ~ 0.5-1).

Usage: .venv/bin/python reference/dlr/trajectory/drag_calibration.py  -> fig/drag-calibration.png, results/drag.json
"""
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "drone-digi-twin-matplotlib"))
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from wind_planner import Vehicle  # noqa: E402


def simulate(veh, v_max, n_flights=10, dt=0.02, T=20.0, noise_N=0.05, seed=0):
    """Random smooth slow flights; returns airspeed v (N,3) and measured drag force y (N,3)."""
    rng = np.random.default_rng(seed)
    t = np.arange(0, T, dt)
    vs, ys = [], []
    for _ in range(n_flights):
        freq = rng.uniform(0.05, 0.3, 3)
        phase = rng.uniform(0, 2 * np.pi, 3)
        amp = rng.uniform(0.3, 1.0, 3) * v_max * np.array([1, 1, 0.3])
        v = amp * np.sin(2 * np.pi * freq * t[:, None] + phase)
        f_true = -0.5 * veh.drone.rho * veh.cda * np.linalg.norm(v, axis=1, keepdims=True) * v
        vs.append(v)
        ys.append(f_true + rng.normal(0, noise_N, v.shape))   # thrust/IMU noise propagates to y
    return np.vstack(vs), np.vstack(ys)


def fit(v, y):
    K = -np.sum(v * y) / np.sum(v * v)                              # y = -K v
    q = -(np.linalg.norm(v, axis=1, keepdims=True) * v)
    c = np.sum(q * y) / np.sum(q * q)                                # y = c * (-|v| v), c = 1/2 rho CdA
    return K, c


def main():
    veh = Vehicle()
    rho = veh.drone.rho
    rows = {}
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.3))
    for v_max, col in ((2.0, "#8a8f98"), (6.0, "#2f6fdf")):
        v, y = simulate(veh, v_max)
        K, c = fit(v, y)
        x = v[:, 0]
        res_lin = y + K * v
        res_quad = y + c * np.linalg.norm(v, axis=1, keepdims=True) * v
        bic = {}
        for name, r in (("linear", res_lin), ("quadratic", res_quad)):
            n = r.size
            bic[name] = float(n * np.log(np.mean(r**2)) + np.log(n))
        rows[f"vmax_{v_max:g}"] = {"K_Ns_per_m": K, "CdA_m2": 2 * c / rho, "rmse_linear_N": float(np.sqrt(np.mean(res_lin**2))),
                                   "rmse_quadratic_N": float(np.sqrt(np.mean(res_quad**2))), "BIC": bic}
        sel = slice(None, None, 25)
        axes[0].plot(x[sel], y[sel, 0], ".", ms=2, color=col, alpha=0.5, label=f"samples, |v| ≤ {v_max:g} m/s")
        xx = np.linspace(-v_max, v_max, 50)
        axes[0].plot(xx, -K * xx, "--", color=col, lw=1.5, label=f"linear K = {K:.3f}")
        axes[1].hist(np.linalg.norm(res_lin, axis=1), 60, histtype="step", color=col, label=f"linear, {v_max:g} m/s")
        axes[1].hist(np.linalg.norm(res_quad, axis=1), 60, histtype="step", color=col, ls=":", label=f"quadratic, {v_max:g} m/s")
    xx = np.linspace(-6, 6, 100)
    axes[0].plot(xx, -0.5 * rho * veh.cda * np.abs(xx) * xx, "k", lw=1, label="true quadratic")
    axes[0].set_xlabel("airspeed v_x [m/s]"), axes[0].set_ylabel("drag force y_x [N]"), axes[0].legend(fontsize=7)
    axes[0].set_title("Slow-flight drag regression (still air)")
    axes[1].set_xlabel("|residual| [N]"), axes[1].set_title("Fit residuals"), axes[1].legend(fontsize=7)

    # sensitivity: hover-relative thrust at cruise vs CdA scale, and the secant K used by the planner
    scales = np.array([0.5, 1, 2, 4, 8])
    V = np.linspace(0, 20, 81)
    for s in scales:
        cda = veh.cda * s
        D = 0.5 * rho * cda * V**2
        axes[2].plot(V, np.hypot(veh.drone.W, D) / veh.drone.W, label=f"{s:g}× CdA")
    axes[2].set_xlabel("airspeed [m/s]"), axes[2].set_ylabel("thrust / weight")
    axes[2].set_title("Thrust sensitivity to the drag coefficient"), axes[2].legend(fontsize=7)
    for a in axes:
        a.grid(alpha=0.3)
    fig.tight_layout()
    (HERE / "fig").mkdir(exist_ok=True), (HERE / "results").mkdir(exist_ok=True)
    fig.savefig(HERE / "fig" / "drag-calibration.png", dpi=160)
    rows["true_CdA_m2"] = veh.cda
    rows["planner_secant_K_Ns_per_m"] = veh.K
    rows["note"] = ("Linear K depends on the speed range flown: it is the secant of a quadratic law. The planner "
                    "uses K = 1/2 rho CdA v_ref at v_ref = 10 m/s; slow-flight K underestimates cruise drag.")
    (HERE / "results" / "drag.json").write_text(json.dumps(rows, indent=2))
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
