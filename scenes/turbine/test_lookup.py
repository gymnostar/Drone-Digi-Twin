"""Checks for the SWiFT wind lookup: python -m unittest scenes/turbine/test_lookup.py"""
import json
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lookup import CFD, INFLOW, NO_VALUE, SwiftWind  # noqa: E402


class SwiftWindTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.wind = SwiftWind.load()
        cls.stored = {}
        for path in (Path(__file__).resolve().parent/'lookup').glob('U*.npz'):
            with np.load(path) as data:
                cls.stored[path.name] = {key: data[key] for key in ('x', 'y', 'z', 'U')}

    def test_speeds_ascending(self):
        self.assertEqual(list(self.wind.speeds), sorted(self.wind.speeds))
        self.assertGreaterEqual(len(self.wind.speeds), 2)

    def test_north_wind_far_upstream_blows_south(self):
        U, status = self.wind.velocity([[0., 120., 32.1]], 8.7, 0.)
        self.assertEqual(status[0], CFD)
        self.assertAlmostEqual(U[0, 0], 0., delta=.1)
        self.assertAlmostEqual(U[0, 1], -8.7, delta=.25)
        self.assertAlmostEqual(U[0, 2], 0., delta=.1)

    def test_north_wind_wake_lies_south(self):
        U, _ = self.wind.velocity([[0., -81., 32.1], [0., 81., 32.1]], 8.7, 0.)
        downstream, upstream = -U[:, 1]
        self.assertLess(downstream, .9*upstream)

    def test_rotation_preserves_speed(self):
        # Wind from the west makes the turbine frame equal to ENU; local point (80, 10, 25)
        # must give the same turbine-frame velocity for every other direction.
        ref, _ = self.wind.velocity([[80., 10., 25.]], 8.7, 270.)
        for from_deg in (0., 37., 90., 180., 305.):
            t = np.radians(from_deg)
            ex = np.array([-np.sin(t), -np.cos(t)])
            ey = np.array([-ex[1], ex[0]])
            U, status = self.wind.velocity([[*(80.*ex + 10.*ey), 25.]], 8.7, from_deg)
            self.assertEqual(status[0], CFD)
            np.testing.assert_allclose([U[0, :2] @ ex, U[0, :2] @ ey, U[0, 2]], ref[0], atol=1e-9)

    def test_available_speed_matches_stored_grid_node(self):
        for name, data in self.stored.items():
            speed = float(name[1:5])
            i, j, k = 70, 27, 13
            node = [data['x'][i], data['y'][j], data['z'][k]]
            U, status = self.wind.velocity([node], speed, 270.)    # from west: turbine frame == ENU
            self.assertEqual(status[0], CFD)
            np.testing.assert_allclose(U[0], data['U'][i, j, k], rtol=0, atol=1e-6)

    def test_speed_interpolation_between_runs(self):
        low, high = self.wind.speeds[:2]
        point = [[100., 0., 32.1]]
        a, _ = self.wind.velocity(point, low, 90.)
        b, _ = self.wind.velocity(point, high, 90.)
        mid, _ = self.wind.velocity(point, (low+high)/2, 90.)
        np.testing.assert_allclose(mid, (a+b)/2, atol=1e-12)

    def test_out_of_range_speed_raises(self):
        for speed in (self.wind.speeds[0]-.5, self.wind.speeds[-1]+.5, float('nan')):
            with self.assertRaises(ValueError):
                self.wind.velocity([[0., -100., 30.]], speed, 0.)

    def test_status_codes(self):
        points = [[-100., 0., 32.1],      # upstream, inside the CFD box
                  [-500., 0., 32.1],      # beyond the inlet
                  [0., 0., 300.],         # above the box
                  [-50., 0., -1.],        # below ground
                  [0., 0., 10.],          # inside the tower
                  [0., 5., 32.1]]         # inside the actuator-disk region
        U, status = self.wind.velocity(points, 8.7, 270.)
        self.assertEqual(status.tolist(), [CFD, INFLOW, INFLOW, NO_VALUE, NO_VALUE, NO_VALUE])
        self.assertTrue(np.isfinite(U[:3]).all())
        self.assertTrue(np.isnan(U[3:]).all())
        self.assertEqual(status.dtype, np.int8)
        self.assertEqual(U.dtype, np.float64)

    def test_upstream_profile_follows_log_law(self):
        # Undisturbed air near the ground must not be falsely slow: within 3% of u*/kappa ln(z/z0).
        for name in self.stored:
            with np.load(Path(__file__).resolve().parent/'lookup'/name) as data:
                meta = json.loads(str(data['meta']))
                x, y, z, U = data['x'], data['y'], data['z'], data['U']
                inflow_z, inflow_U = data['inflow_z'], data['inflow_U']
            i, j = np.argmin(abs(x+102.5)), np.argmin(abs(y-2.5))
            for height in (5., 10., 20.):
                log = meta['ustar_m_s']/.41*np.log(height/meta['roughness_z0_m'])
                k = np.argmin(abs(z-height))
                self.assertAlmostEqual(z[k], height)
                self.assertLess(abs(U[i, j, k, 0]/log-1), .03, (name, height))
                self.assertLess(abs(np.interp(height, inflow_z, inflow_U[:, 0])/log-1), .03, (name, height))

    def test_inflow_profile_continuous_at_inlet(self):
        # Just inside and just outside the upstream face give nearly the same wind.
        U, status = self.wind.velocity([[-132., 0., 40.], [-134., 0., 40.]], 8.7, 270.)
        self.assertEqual(status.tolist(), [CFD, INFLOW])
        self.assertLess(np.linalg.norm(U[0]-U[1]), .2)


if __name__ == '__main__':
    unittest.main()
