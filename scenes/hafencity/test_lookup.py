import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / 'scripts'))
import lookup  # noqa: E402
import export_lookup as ex  # noqa: E402

INFLOW = HERE / 'data/raw/wind_tunnel/inflow_profile.txt'
needs_inflow = unittest.skipUnless(INFLOW.exists(), 'wind-tunnel data not downloaded (see scripts/prepare.py)')


def synthetic_dir(tmp):
    import json
    x, y, z = np.arange(0., 21, 5), np.arange(0., 21, 5), np.arange(0., 21, 5)
    U = np.zeros((5, 5, 5, 3), np.float32)
    U[..., 0] = 2.0 + 0.1 * x[:, None, None]
    U[..., 2] = 0.5
    U[1, 1, 1] = np.nan
    meta = dict(from_deg=110, U_ref=10.0)
    np.savez(Path(tmp) / 'D110.npz', x=x, y=y, z=z, U=U, solid=np.zeros((5, 5, 5), bool), meta=json.dumps(meta))


class FrameTest(unittest.TestCase):
    def test_wind_vectors(self):
        for deg, exp in [(110, (1, 0)), (200, (0, -1)), (290, (-1, 0)), (20, (0, 1))]:
            np.testing.assert_allclose(lookup.wind_unit_vector(deg), exp, atol=1e-12, err_msg=str(deg))

    def test_rotation_round_trip(self):
        rng = np.random.default_rng(0)
        p = rng.uniform(0, 100, (20, 3))
        c = (50., 40.)
        for phi in (0, 30, -75, 180):
            back = ex.run_to_city_vectors(ex.city_to_run_points(p, phi, c) - np.array([*c, 0]), phi) + np.array([*c, 0])
            np.testing.assert_allclose(back, p, atol=1e-9)
            np.testing.assert_allclose(ex.run_to_city_vectors([[1., 0, 2]], 90), [[0., -1, 2]], atol=1e-12)
        self.assertTrue(np.allclose(ex.city_to_run_points([[53., 40., 1.]], 90, c), [[50., 43., 1.]]))

    def test_solid_mask(self):
        h = np.zeros((10, 10))
        h[2, 3] = 20.0                                   # y index 2, x index 3 -> x 3306-3308, y 404-406
        m = ex.solid_mask(h, np.array([3307.]), np.array([405., 450.]), np.array([10., 30.]))
        self.assertTrue(m[0, 0, 0] and not m[0, 0, 1] and not m[0, 1, 0])


class StationTest(unittest.TestCase):
    @needs_inflow
    def test_reference_speed_and_direction(self):
        w = lookup.StationWind()
        u, s = w.velocity([[0, 0, 54.75], [0, 0, 3.0]], 7.0, 200.0)
        self.assertAlmostEqual(float(np.linalg.norm(u[0])), 7.0, places=9)
        np.testing.assert_allclose(u[0, :2] / 7.0, [0, -1], atol=1e-12)
        self.assertEqual(np.linalg.norm(u[1]), 0.0)
        self.assertTrue((s == 0).all())

    def test_zero(self):
        u, s = lookup.ZeroWind().velocity([[1, 2, 3]], 5, 110)
        self.assertTrue((u == 0).all() and (s == 0).all())


@needs_inflow
class CityTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        synthetic_dir(self.tmp.name)
        self.w = lookup.CityWind.load(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_interpolation_scaling_status(self):
        self.assertEqual(self.w.directions, (110.0,))
        u, s = self.w.velocity([[12.5, 17.5, 17.5]], 10, 110)
        self.assertEqual(s[0], 0)
        np.testing.assert_allclose(u[0], [2.0 + 1.25, 0, 0.5], atol=1e-6)
        u7, _ = self.w.velocity([[12.5, 17.5, 17.5]], 7, 110)
        np.testing.assert_allclose(u7, 0.7 * u, atol=1e-6)
        u, s = self.w.velocity([[7.0, 7.0, 7.0], [100, 5, 5], [5, 5, -1], [5, 5, 50]], 10, 110)
        self.assertEqual(list(s), [2, 1, 2, 1])
        self.assertTrue(np.isnan(u[0]).all() and np.isnan(u[2]).all())
        st, _ = lookup.StationWind().velocity([[100, 5, 5], [5, 5, 50]], 10, 110)
        np.testing.assert_allclose(u[[1, 3]], st)

    def test_unknown_direction(self):
        with self.assertRaises(ValueError):
            self.w.velocity([[5, 5, 5]], 10, 111)

    def test_atlas_disc(self):
        """Atlas lookups simulate the city only inside the turntable disc: outside it there is no value."""
        f = self.w.fields[110.0]
        f['meta'] = dict(f['meta'], turntable=dict(centre_xy=[10., 10.], radius_m=6.))
        u, s = self.w.velocity([[12.5, 12.5, 12.5], [19., 19., 12.5], [100., 10., 5.]], 10, 110)
        self.assertEqual(list(s), [0, 2, 2])
        self.assertTrue(np.isnan(u[1:]).all())


@unittest.skipUnless((lookup.DEFAULT_DIRECTORY / 'D110.npz').exists(), 'CFD lookup not exported')
class RealFieldTest(unittest.TestCase):
    def test_upstream_matches_station(self):
        pt = [[3650., 1250., 120.]]
        u, s = lookup.CityWind.load(lookup.DEFAULT_DIRECTORY).velocity(pt, 10, 110)
        ref, _ = lookup.StationWind().velocity(pt, 10, 110)
        self.assertEqual(s[0], 0)
        self.assertLess(abs(np.linalg.norm(u[0]) - np.linalg.norm(ref[0])) / np.linalg.norm(ref[0]), 0.05)


if __name__ == '__main__':
    unittest.main()
