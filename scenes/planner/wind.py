"""Wind around the SWiFT V27 turbine for the planner: the CFD lookup if present, else an analytic stand-in.

Both sources share one interface:

    wind.velocity(points_enu (N, 3), hub_speed, from_deg) -> (U_enu (N, 3) m/s, status (N,) int8)

status 0 = inside the CFD box, 1 = outside it (undisturbed inflow profile), 2 = no value (NaN, below
ground or inside a solid). `from_deg` is the meteorological FROM direction: 0 = wind from north,
blowing toward -north. The rotor yaws into the wind, so the turbine frame is

    x = downstream (the direction the wind blows TO), y = x rotated +90 deg about up, z = up,

with the tower base at the origin. The CFD box in that frame is x -135..405, |y| <= 135, z 0..~80+.

`AnalyticTurbineWind` is for tests and development only. Any number made with it must be labelled
"stand-in wind", never presented as a CFD result.
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np

HUB_HEIGHT = 32.1          # m, SWiFT V27
ROTOR_DIAMETER = 27.0      # m
BOX_X = (-135.0, 405.0)    # CFD box in the turbine frame, m
BOX_Y = (-135.0, 135.0)
BOX_Z = (0.0, 80.0)

LOOKUP_PATH = Path(__file__).resolve().parents[1] / "turbine" / "lookup.py"


def downstream_unit(from_deg):
    """Unit vector (east, north) the wind blows TOWARD for a meteorological FROM direction."""
    t = np.radians(from_deg)
    return np.array([-np.sin(t), -np.cos(t)])


def to_turbine_frame(points_enu, from_deg):
    """ENU points (N, 3) -> turbine-frame points (N, 3): x downstream, y lateral, z up."""
    p = np.atleast_2d(np.asarray(points_enu, dtype=float))
    ex = downstream_unit(from_deg)
    ey = np.array([-ex[1], ex[0]])
    return np.stack([p[:, :2] @ ex, p[:, :2] @ ey, p[:, 2]], axis=1)


class AnalyticTurbineWind:
    """Stand-in field: power-law shear plus a Gaussian self-similar wake.

    Inflow  U(z) = hub_speed (z / hub)^alpha, alpha = 0.14 (neutral, flat open terrain).
    Wake    Bastankhah & Porte-Agel (2014), J. Renew. Sust. Energy / Renew. Energy 70:
            sigma/D = k* x/D + eps,  eps = 0.2 sqrt(beta),  beta = (1 + sqrt(1 - Ct)) / (2 sqrt(1 - Ct)),
            deficit/U = (1 - sqrt(1 - Ct / (8 (sigma/D)^2))) exp(-r^2 / (2 sigma^2)), x > 0 only.
            The square-root argument is clipped at 0 in the near wake, where the model is not valid.
    The flow is purely along the wind direction (no veer, no vertical component, no upstream induction).
    """

    hub_enu = (0.0, 0.0, HUB_HEIGHT)
    speeds = (6.0, 8.7, 11.0)
    source = "stand-in (analytic shear + Bastankhah-Porte-Agel wake)"

    def __init__(self, alpha=0.14, ct=0.8, k_star=0.04):
        self.alpha, self.ct, self.k_star = alpha, ct, k_star

    @classmethod
    def load(cls, directory=None):
        return cls()

    def velocity(self, points_enu, hub_speed, from_deg):
        p = to_turbine_frame(points_enu, from_deg)
        x, y, z = p[:, 0], p[:, 1], p[:, 2]
        status = np.zeros(len(p), dtype=np.int8)
        outside = ((x < BOX_X[0]) | (x > BOX_X[1]) | (y < BOX_Y[0]) | (y > BOX_Y[1]) | (z > BOX_Z[1]))
        status[outside] = 1
        below = z <= 0.0
        status[below] = 2

        zc = np.maximum(z, 1e-6)
        u = hub_speed * (zc / HUB_HEIGHT) ** self.alpha
        D = ROTOR_DIAMETER
        root = np.sqrt(1.0 - self.ct)
        eps = 0.2 * np.sqrt(0.5 * (1.0 + root) / root)
        sigma = self.k_star * np.maximum(x, 0.0) / D + eps                    # sigma / D
        c = 1.0 - np.sqrt(np.clip(1.0 - self.ct / (8.0 * sigma**2), 0.0, None))
        r2 = (y**2 + (z - HUB_HEIGHT) ** 2) / D**2
        deficit = np.where((x > 0.0) & (status == 0), c * np.exp(-r2 / (2.0 * sigma**2)), 0.0)
        speed = u * (1.0 - deficit)

        ex = downstream_unit(from_deg)
        U = np.zeros_like(p)
        U[:, 0], U[:, 1] = speed * ex[0], speed * ex[1]
        U[below] = np.nan
        return U, status


def load_wind(source="auto"):
    """Return (wind, label). source: 'cfd' (must load scenes/turbine/lookup.py), 'standin', or 'auto'
    (CFD when the lookup module exists, otherwise the stand-in)."""
    if source in ("cfd", "auto") and LOOKUP_PATH.exists():
        sys.path.insert(0, str(LOOKUP_PATH.parent))
        try:
            spec = importlib.util.spec_from_file_location("swift_lookup", LOOKUP_PATH)
            module = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = module
            spec.loader.exec_module(module)
            return module.SwiftWind.load(), "CFD (scenes/turbine/lookup.py SwiftWind)"
        finally:
            sys.path.remove(str(LOOKUP_PATH.parent))
    if source == "cfd":
        raise FileNotFoundError(f"CFD lookup not found at {LOOKUP_PATH}")
    return AnalyticTurbineWind(), "STAND-IN wind (analytic, for development only; not CFD)"
