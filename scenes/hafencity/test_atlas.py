import math
import sys
import unittest
from pathlib import Path

import json
import shutil

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / 'scripts'))
import lookup  # noqa: E402
import export_lookup as ex  # noqa: E402
import geometry  # noqa: E402
import prepare  # noqa: E402

CENTRE = (4350., 1400.)


def alpha(theta):
    return 110. - theta          # counter-clockwise degrees; the run rotation is -alpha


class AtlasRotationTest(unittest.TestCase):
    def test_point_round_trip(self):
        rng = np.random.default_rng(1)
        p = np.column_stack([rng.uniform(3500, 5200, 30), rng.uniform(600, 2200, 30), rng.uniform(0, 100, 30)])
        for theta in range(0, 360, 30):
            phi = -alpha(theta)
            run = ex.city_to_run_points(p, phi, CENTRE)
            back = ex.city_to_run_points(run, -phi, CENTRE)
            np.testing.assert_allclose(back, p, atol=1e-9)
            np.testing.assert_allclose(run[:, 2], p[:, 2])
            # rotation about the centre keeps the distance to it
            np.testing.assert_allclose(np.hypot(*(run[:, :2] - CENTRE).T), np.hypot(*(p[:, :2] - CENTRE).T), atol=1e-9)

    def test_vector_round_trip(self):
        v = np.array([[3., -2., 1.], [0., 5., -4.]])
        for theta in range(0, 360, 30):
            phi = -alpha(theta)
            run = ex.city_to_run_points(v + np.array([*CENTRE, 0]), phi, CENTRE)[:, :2] - CENTRE   # rotate as a point about the centre
            np.testing.assert_allclose(ex.run_to_city_vectors(np.column_stack([run, v[:, 2]]), phi), v, atol=1e-9)

    def test_wind_maps_to_plus_x(self):
        for theta in range(0, 360, 30):
            w_city = lookup.wind_unit_vector(theta)
            ang = math.radians(alpha(theta))                     # unit vector at 110 - theta degrees from city +x
            np.testing.assert_allclose(w_city, [math.cos(ang), math.sin(ang)], atol=1e-12, err_msg=str(theta))
            run = ex.city_to_run_points([[CENTRE[0] + w_city[0], CENTRE[1] + w_city[1], 0.]], -alpha(theta), CENTRE)[0, :2] - CENTRE
            np.testing.assert_allclose(run, [1., 0.], atol=1e-12, err_msg=str(theta))
            # and the exported velocity (run-frame +x) is the city-frame wind direction again
            np.testing.assert_allclose(ex.run_to_city_vectors([[1., 0., 0.]], -alpha(theta))[0, :2], w_city, atol=1e-12)

    def test_rotation_from_params(self):
        t = dict(centre_xy=[4350., 1400.], city_to_run_rotation_deg=-90., from_deg=200.)
        self.assertEqual(ex.rotation_from_params(dict(turntable=t)), (-90., (4350., 1400.)))
        self.assertEqual(ex.rotation_from_params({}), (0.0, None))
        self.assertEqual(ex.rotation_from_params(dict(turntable=t), 30., (1., 2.)), (30., (1., 2.)))

    def test_solid_mask_in_run_frame(self):
        # a 20 m tall block in the run frame at x 4400-4402, y 1400-1402; city -> run rotation 90 deg about (4350, 1400)
        h = np.zeros((875, 1150))
        h[(1400 - 400) // 2, (4400 - 3300) // 2] = 20.
        run_pt = np.array([[4401., 1401., 0.]])
        city_pt = ex.city_to_run_points(run_pt, -90., CENTRE)[0]     # inverse of the 90 degree rotation
        m = ex.solid_mask(h, np.array([city_pt[0]]), np.array([city_pt[1]]), np.array([10., 30.]), 90., CENTRE)
        self.assertTrue(m[0, 0, 0] and not m[0, 0, 1])


@unittest.skipUnless(geometry.STATIC.exists(), 'PALM static driver not extracted (see scripts/prepare.py)')
class AtlasDomainTest(unittest.TestCase):
    def test_no_solids_clipped_for_any_direction(self):
        for theta in range(0, 360, 30):
            h2, info = geometry.load_heights_turntable(float(theta))
            self.assertEqual(info['solid_cells_clipped_at_domain_margins'], 0, theta)
            self.assertEqual(h2.shape, (1000, 1150))

    def test_prepared_case_domain_box_and_stopping(self):
        name = 'unittest-atlas-tmp'
        case = HERE / 'runs' / name
        try:
            prepare.main(name, 16., 200.)
            p = json.loads((case / 'parameters.json').read_text())
            self.assertEqual(p['domain']['y'], [400., 2400.])
            self.assertEqual(p['stopping']['residualControl'], 1e-7)
            self.assertEqual(p['turntable']['solid_cells_clipped_at_domain_margins'], 0)
            self.assertEqual(p['base_cells'], [144, 125, 25])
            self.assertIn('(3296 400 0)', (case / 'system/blockMeshDict').read_text())
            self.assertIn('(5600 2400 400)', (case / 'system/blockMeshDict').read_text())
            snappy = (case / 'system/snappyHexMeshDict').read_text()
            self.assertIn('min (3450 500 -1); max (5250 2300 90);', snappy)
            self.assertNotIn('turbine', snappy)
            self.assertIn('residualControl {p 1e-7; U 1e-7;', (case / 'system/fvSolution').read_text())
            probes = (case / 'system/sampleProbes').read_text()
            self.assertTrue(all(f'z{z} ' in probes for z in (20, 40, 80)))
        finally:
            shutil.rmtree(case, ignore_errors=True)


if __name__ == '__main__':
    unittest.main()
