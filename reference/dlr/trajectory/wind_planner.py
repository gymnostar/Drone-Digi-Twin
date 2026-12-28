"""Time-scaled Bezier planner: minimum snap, and minimum snap + thrust with CFD wind (Huang et al. 2024, Sec. V).

Decision variables: control points X (m(n+1) per axis), stacked per axis as [x; y; z]. Durations T_j.

Costs (all integrals by Gauss-Legendre quadrature, exact for the snap term):
    J_S = int ||B''''(t)||^2 dt                                  (18) minimum snap
    J_W = int ||m B'' + K B' + m g e3 - K W(t)||^2 dt            (20) squared thrust, linear drag K
    J   = kS J_S + kW J_W + kT T                                 (17)

The thrust vector comes from the translational dynamics with Newtonian drag (13):
    m v' = f R e3 - m g e3 + K (u(r) - v)   =>   f R e3 = m a + m g e3 + K (v - u(r)).

Constraints: hover at both ends (v = a = jerk = 0), C^k continuity at junctions, and control points of
segment j inside box j (convex hull property => the whole segment is inside, eq. 23).

Solvers
-------
min_snap()        one QP (kW = 0).
wind_aware()      block coordinate descent (Algorithm 1):
                    1. sample the wind along the current path and regress W(t) (step 3, bezier_wind.py),
                    2. solve the QP for X with W(t) fixed,
                    3. Newton step on the time scale (optional),
                  repeat until the control points stop moving.
  mode="paper"    exactly that: W(t) is frozen during the QP, so the QP cannot "see" that moving the
                  path changes the wind; the path only reacts to the wind at the OLD positions.
  mode="sqp"      (our extension) also linearises the wind around the current path,
                  W(B) ~ W(B0) + G (B - B0), G = dU/dx from the CFD field, and adds a proximal term with
                  accept/reject (Levenberg-Marquardt). This is a Gauss-Newton step on the true objective,
                  so the path is pulled towards calmer/tailwind air, and the true cost never increases.
"""
from dataclasses import dataclass, field, replace
import sys
import time
from pathlib import Path

import cvxpy as cp
import numpy as np

from bezier import PiecewiseBezier

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "wind_regression"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "planner"))
from bezier_wind import fit_piecewise_bezier  # noqa: E402
import energy  # noqa: E402

G0 = 9.81


@dataclass(frozen=True)
class Vehicle:
    """Zeng et al. (2019) 2 kg quadrotor (energy.ZENG2019) with drag scaled by `drag_scale`.

    The planner needs a LINEAR drag K (eq. 13, convex QP); the energy evaluation uses the real QUADRATIC
    drag 1/2 rho CdA |v| v. K is the secant of the quadratic law at airspeed v_ref: same force at v_ref."""
    drag_scale: float = 1.0
    v_ref: float = 10.0

    @property
    def drone(self):
        d0 = energy.ZENG2019
        return replace(d0, d0=d0.d0 * self.drag_scale)

    @property
    def mass(self):
        return self.drone.W / G0

    @property
    def cda(self):
        return self.drone.drag_area

    @property
    def K(self):   # N s/m, isotropic
        return 0.5 * self.drone.rho * self.cda * self.v_ref


@dataclass
class Weights:
    lam: float = 1.0          # wind/thrust weight relative to snap (dimensionless, see normalise())
    kT: float = 0.0           # time weight; 0 = fixed flight time (paper's fair comparison)
    kS: float = 1.0
    kW: float = 0.0

    def normalise(self, js0, T, k_ref=Vehicle().K, v_ref=10.0):
        """kS = 1 / J_S(min snap): doubling the snap costs 1.
        kW = lam / (F_ref^2 T), F_ref = drag force of the NOMINAL drone at v_ref: a change of the mean
        squared thrust equal to F_ref^2 over the whole flight costs lam. Kept fixed when the drag is
        scaled, so a draggier drone feels the wind more (the paper's Fig. 5 trend)."""
        self.kS = 1.0 / js0
        self.kW = self.lam / ((k_ref * v_ref) ** 2 * T)
        return self


@dataclass
class Result:
    X: np.ndarray
    pb: PiecewiseBezier
    history: list = field(default_factory=list)
    solve_time: float = 0.0
    iterations: int = 0
    converged: bool = False

    def evaluate(self, t, k=0):
        return self.pb.evaluate(self.X, t, k)


class Problem:
    def __init__(self, boxes, start, goal, durations, n=7, continuity=4, hover_order=3, n_quad=16):
        self.boxes = boxes
        self.start, self.goal = np.asarray(start, float), np.asarray(goal, float)
        self.n, self.continuity, self.hover_order = n, continuity, hover_order
        self.pb = PiecewiseBezier(len(boxes), n, durations, n_quad)
        for b, p in ((boxes[0], self.start), (boxes[-1], self.goal)):
            if not b.contains(p)[0]:
                raise ValueError(f"endpoint {p} outside its box {b}")

    # ---- constraints --------------------------------------------------------------------
    def constraints(self, pb, x):
        """cvxpy constraints for stacked variable x (3 nv)."""
        nv = pb.nv
        C = pb.continuity_rows(self.continuity)
        S0, S1 = pb.endpoint_rows(False, self.hover_order), pb.endpoint_rows(True, self.hover_order)
        lo = np.concatenate([np.repeat([b.lo[a] for b in self.boxes], self.n + 1) for a in range(3)])
        hi = np.concatenate([np.repeat([b.hi[a] for b in self.boxes], self.n + 1) for a in range(3)])
        cons = [x >= lo, x <= hi]
        for a in range(3):
            xa = x[a * nv:(a + 1) * nv]
            if len(C):
                cons.append(C @ xa == 0)
            rhs0 = np.r_[self.start[a], np.zeros(self.hover_order)]
            rhs1 = np.r_[self.goal[a], np.zeros(self.hover_order)]
            cons += [S0 @ xa == rhs0, S1 @ xa == rhs1]
        return cons

    # ---- cost pieces --------------------------------------------------------------------
    @staticmethod
    def _blk(M):
        return np.kron(np.eye(3), M)

    def snap_operator(self, pb):
        """Residual r = A x whose weighted squared norm is J_S."""
        sw = np.sqrt(pb.w_t)[:, None]
        return self._blk(sw * pb.S[4])

    def thrust_operator(self, pb, veh, W0, G=None, B0=None):
        """Affine residual A x + c whose squared norm is J_W, wind W0 (Nq,3) at the quadrature points.
        With G (Nq,3,3) and B0 (Nq,3), the wind is linearised: W = W0 + G (B - B0)."""
        m, K = veh.mass, veh.K
        S0, S1, S2 = pb.S[0], pb.S[1], pb.S[2]
        nq, nv = S0.shape
        A = np.zeros((3 * nq, 3 * nv))
        c = np.zeros(3 * nq)
        for a in range(3):
            A[a * nq:(a + 1) * nq, a * nv:(a + 1) * nv] += m * S2 + K * S1
            c[a * nq:(a + 1) * nq] = (m * G0 if a == 2 else 0.0) - K * W0[:, a]
            if G is not None:
                for b in range(3):
                    A[a * nq:(a + 1) * nq, b * nv:(b + 1) * nv] -= K * G[:, a, b][:, None] * S0
                c[a * nq:(a + 1) * nq] += K * np.einsum("qb,qb->q", G[:, a, :], B0)
        sw = np.tile(np.sqrt(pb.w_t), 3)
        return sw[:, None] * A, sw * c

    # ---- evaluation of the TRUE objective (wind sampled at the actual path) ----------------
    def costs(self, X, pb, veh, wind_fn):
        pos = pb.S[0] @ X
        vel, acc, snap = pb.S[1] @ X, pb.S[2] @ X, pb.S[4] @ X
        W = wind_fn(pos)
        f = veh.mass * acc + veh.K * (vel - W)
        f[:, 2] += veh.mass * G0
        return {"JS": float(pb.w_t @ np.sum(snap**2, 1)), "JW": float(pb.w_t @ np.sum(f**2, 1)), "T": pb.total_time}

    @staticmethod
    def total(c, w):
        return w.kS * c["JS"] + w.kW * c["JW"] + w.kT * c["T"]

    # ---- solvers ------------------------------------------------------------------------
    def _solve_qp(self, pb, A, c, x_ref=None, rho=0.0):
        x = cp.Variable(3 * pb.nv)
        obj = cp.sum_squares(A @ x + c)
        if rho > 0:
            obj = obj + rho * cp.sum_squares(x - x_ref)
        prob = cp.Problem(cp.Minimize(obj), self.constraints(pb, x))
        prob.solve(solver=cp.CLARABEL)
        if prob.status not in ("optimal", "optimal_inaccurate"):
            raise RuntimeError(f"QP {prob.status}")
        return x.value.reshape(3, pb.nv).T.copy()       # (nv, 3)

    def min_snap(self):
        t0 = time.perf_counter()
        pb = self.pb
        A = self.snap_operator(pb)
        scale = 1.0 / max(np.abs(A).max(), 1e-12)        # keep the QP well scaled
        X = self._solve_qp(pb, A * scale, np.zeros(A.shape[0]))
        return Result(X, pb, solve_time=time.perf_counter() - t0, converged=True)

    def _wind_model(self, X, pb, wind_fn, representation):
        """Wind at the quadrature points for the QP: the paper's Bezier regression W(t) (eq. 8-11),
        or the raw CFD samples."""
        if representation == "direct":
            return wind_fn(pb.S[0] @ X)
        n_s = 3 * (self.n + 1)
        lam = np.linspace(0, 1, n_s, endpoint=False)
        t_s = np.unique(np.r_[(pb.tau[:-1, None] + pb.T[:, None] * lam).ravel(), pb.total_time])
        w_s = wind_fn(pb.evaluate(X, t_s))
        fit = fit_piecewise_bezier(t_s, w_s, self.n, breakpoints=pb.tau, continuity=1)
        return fit.evaluate(np.clip(pb.t_q, 0, pb.total_time))

    @staticmethod
    def _jacobian(wind_fn, pos, h=2.5):
        G = np.zeros((len(pos), 3, 3))
        for b in range(3):
            d = np.zeros(3)
            d[b] = h
            G[:, :, b] = (wind_fn(pos + d) - wind_fn(pos - d)) / (2 * h)
        return G

    def _newton_time(self, X, pb, veh, wind_fn, w, iters=8):
        """1-D Newton on log(s), all durations scaled by s (keeps continuity and hover constraints)."""
        pos = pb.S[0] @ X
        W = wind_fn(pos)
        v1, a1, s1 = pb.S[1] @ X, pb.S[2] @ X, pb.S[4] @ X
        JS1, T1 = float(pb.w_t @ np.sum(s1**2, 1)), pb.total_time

        def J(ls):
            s = np.exp(ls)
            f = veh.mass * a1 / s**2 + veh.K * (v1 / s - W)
            f[:, 2] += veh.mass * G0
            return w.kS * JS1 * s**-7 + w.kW * s * float(pb.w_t @ np.sum(f**2, 1)) + w.kT * T1 * s

        ls, h = 0.0, 1e-3
        for _ in range(iters):
            j0, jp, jm = J(ls), J(ls + h), J(ls - h)
            g, H = (jp - jm) / (2 * h), (jp - 2 * j0 + jm) / h**2
            step = -g / H if H > 0 else -np.sign(g) * 0.1
            step = float(np.clip(step, -0.3, 0.3))
            while J(ls + step) > j0 and abs(step) > 1e-6:
                step *= 0.5
            ls += step
            if abs(step) < 1e-5:
                break
        return float(np.exp(ls))

    def wind_aware(self, veh, w, wind_fn, X0, mode="sqp", representation="bezier", optimize_time=False,
                   max_iter=40, tol=0.05, rho0=1e-3):
        """Block coordinate descent. Returns Result; history holds the true cost after every iteration."""
        t0 = time.perf_counter()
        pb, X = self.pb, X0.copy()
        c = self.costs(X, pb, veh, wind_fn)
        J = self.total(c, w)
        hist = [dict(c, J=J, accepted=True)]
        A_s = self.snap_operator(pb)
        rho = rho0 if mode == "sqp" else 0.0
        converged, it = False, 0
        for it in range(1, max_iter + 1):
            W0 = self._wind_model(X, pb, wind_fn, representation)
            G = B0 = None
            if mode == "sqp":
                B0 = pb.S[0] @ X
                G = self._jacobian(wind_fn, B0)
            A_w, c_w = self.thrust_operator(pb, veh, W0, G, B0)
            A = np.vstack([np.sqrt(w.kS) * A_s, np.sqrt(w.kW) * A_w])
            cc = np.r_[np.zeros(A_s.shape[0]), np.sqrt(w.kW) * c_w]
            x_ref = X.T.ravel()
            Xn = self._solve_qp(pb, A, cc, x_ref, rho)
            pbn = pb
            if optimize_time:
                s = self._newton_time(Xn, pb, veh, wind_fn, w)
                pbn = pb.scaled(s)
                A_s = self.snap_operator(pbn) if pbn is not pb else A_s
            cn = self.costs(Xn, pbn, veh, wind_fn)
            Jn = self.total(cn, w)
            step = float(np.abs(Xn - X).max())
            accept = mode == "paper" or Jn <= J + 1e-12
            hist.append(dict(cn, J=Jn, accepted=accept, step=step, rho=rho))
            if accept:
                X, pb, J = Xn, pbn, Jn
                if mode == "sqp":
                    rho = max(rho / 3, 1e-6)
                if step < tol:
                    converged = True
                    break
            else:
                rho *= 10
                A_s = self.snap_operator(pb)
                if rho > 1e4:
                    converged = True     # no descent direction left at this resolution
                    break
        return Result(X, pb, hist, time.perf_counter() - t0, it, converged)


# --------------------------------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------------------------------
def metrics(res, veh, wind_fn, env=None, dt=0.05):
    """Brief's metrics on a dense time grid with the TRUE wind at the path:
    thrust-energy integral (paper's J_W), electrical-model energy (Zeng 2019, quadratic drag),
    flight time, max snap, path length, min obstacle clearance."""
    pb, X = res.pb, res.X
    t = np.linspace(0, pb.total_time, int(np.ceil(pb.total_time / dt)) + 1)
    p, v, a, s = (pb.evaluate(X, t, k) for k in (0, 1, 2, 4))
    W = wind_fn(p)
    f = veh.mass * a + veh.K * (v - W)
    f[:, 2] += veh.mass * G0
    va = v - W
    P = energy.power(np.hypot(va[:, 0], va[:, 1]), va[:, 2], veh.drone)
    out = {
        "thrust_energy_N2s": float(np.trapezoid(np.sum(f**2, 1), t)),
        "energy_J": float(np.trapezoid(P, t)),
        "flight_time_s": float(pb.total_time),
        "max_snap": float(np.linalg.norm(s, axis=1).max()),
        "snap_integral": float(np.trapezoid(np.sum(s**2, 1), t)),
        "path_length_m": float(np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1))),
        "mean_airspeed_mps": float(np.mean(np.linalg.norm(va, axis=1))),
        "mean_wind_along_path_mps": float(np.mean(np.linalg.norm(W, axis=1))),
        "max_speed_mps": float(np.linalg.norm(v, axis=1).max()),
        "compute_time_s": float(res.solve_time),
        "iterations": int(res.iterations),
    }
    if env is not None:
        out["min_clearance_m"] = float(env.clearance(p).min())
    return out
