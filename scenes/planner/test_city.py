"""Unit tests for the city planner.  Run: .venv/bin/python -m unittest discover -s scenes/planner"""
import hashlib
import importlib.util
import subprocess
import unittest
from pathlib import Path

import numpy as np

import energy
import flight
from airspace import AGL_MAX, CLEARANCE_H, CLEARANCE_V, GROUND_LEVEL, Airspace

HERE = Path(__file__).resolve().parent
HAFENCITY = HERE.parent / 'hafencity'
HEIGHTS = HAFENCITY / 'lookup' / 'height2m.npy'                   # cached by city.load_heights
HENRY = 'ee810008240097652c107579d5f7162ed1e1c189'
SMALL = dict(x=(4200.0, 4500.0), y=(1000.0, 1250.0), z=(15.0, 125.0))   # a built-up block, for fast tests


class UniformWind:
    def __init__(self, w):
        self.w = np.asarray(w, float)

    def velocity(self, points, u_ref, from_deg):
        p = np.atleast_2d(points)
        return np.tile(self.w, (len(p), 1)), np.zeros(len(p), dtype=np.int8)


def load_lookup_module():
    spec = importlib.util.spec_from_file_location('hafencity_lookup', HAFENCITY / 'lookup.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestCopiedModels(unittest.TestCase):
    def test_energy_and_battery_are_byte_identical_to_henrys_commit(self):
        for name in ('energy.py', 'battery.py'):
            blob = subprocess.run(['git', 'cat-file', 'blob', f'{HENRY}:DLR/planner/{name}'], cwd=HERE,
                                  capture_output=True, check=True).stdout
            local = (HERE / name).read_bytes()
            self.assertEqual(hashlib.sha256(local).hexdigest(), hashlib.sha256(blob).hexdigest(), name)


@unittest.skipUnless(HEIGHTS.exists(), 'height map missing')
class TestGraph(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.h = np.load(HEIGHTS)
        cls.air = Airspace(cls.h, region=SMALL)

    def test_nodes_respect_clearance_and_altitude(self):
        air, h = self.air, self.h
        self.assertGreater(air.n_nodes, 1000)
        z = air.xyz[:, 2]
        self.assertTrue(np.all((z >= 15) & (z <= 125)))
        # brute force: every 2 m cell within 10 m horizontally must be at least 10 m below the node
        r = int(CLEARANCE_H / 2)
        yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
        disc = (xx**2 + yy**2) <= r * r
        for k in np.random.default_rng(0).choice(air.n_nodes, 500, replace=False):
            x, y, zk = air.xyz[k]
            i, j = int((y - 400) // 2), int((x - 3300) // 2)
            window = h[i - r:i + r + 1, j - r:j + r + 1]
            self.assertGreaterEqual(zk, window[disc].max() + CLEARANCE_V - 1e-6)
            self.assertLessEqual(zk, min(h[i, j], GROUND_LEVEL) + AGL_MAX + 1e-6)

    def test_no_node_or_edge_inside_a_building(self):
        air = self.air
        top = self.h[air.clear.cells(air.xyz[:, 0], air.xyz[:, 1])]
        self.assertTrue(np.all(air.xyz[:, 2] > top))
        self.assertTrue(air.clear.segments_free(air.xyz[air.src], air.xyz[air.dst]).all())
        # a point inside a building is not free
        i, j = np.unravel_index(np.argmax(self.h[300:425, 450:600]), (125, 150))
        x, y = 3300 + 2 * (450 + j) + 1, 400 + 2 * (300 + i) + 1
        self.assertFalse(air.clear.free(np.array([[x, y, self.h[300 + i, 450 + j] - 1]]))[0])

    def test_dijkstra_cost_equals_sum_of_edge_costs(self):
        air = self.air
        w = np.tile([3.0, -2.0, 0.0], (len(air.src), 1))
        cost = flight.edge_costs(air.direction, air.length, w, energy.ZENG2019, [0.0])[0.0]
        o, d = 0, air.n_nodes - 1
        (nodes, total), = flight.routes(air, cost, [(o, d)])
        edge = {(a, b): c for a, b, c in zip(air.src, air.dst, cost)}
        self.assertAlmostEqual(total, sum(edge[a, b] for a, b in zip(nodes[:-1], nodes[1:])), places=6)
        self.assertEqual((nodes[0], nodes[-1]), (o, d))

    @unittest.skipUnless((HAFENCITY / 'lookup' / 'ms-m1' / 'D110.npz').exists(), 'CFD lookup missing')
    def test_zero_wind_gives_identical_routes(self):
        lk = load_lookup_module()
        air = self.air
        cfd, station = lk.CityWind.load(HAFENCITY / 'lookup' / 'ms-m1'), lk.StationWind()
        pairs = [(0, air.n_nodes - 1), (air.n_nodes // 3, 2 * air.n_nodes // 3)]
        paths = []
        for wind in (None, station, cfd):
            m = flight.Model(wind, 0.0, 110.0, energy.ZENG2019)
            if wind is None:
                w = np.zeros((len(air.src), 3))
            else:
                node, mid = m.velocity(air.xyz), m.velocity(air.mid)
                w = (node[air.src] + node[air.dst] + mid[air.und]) / 3
            cost = flight.edge_costs(air.direction, air.length, w, energy.ZENG2019, [0.0])[0.0]
            found = flight.routes(air, cost, pairs)
            paths.append([flight.shortcut(air.xyz[n], m, air.clear) for n, _ in found])
        for other in paths[1:]:
            for a, b in zip(paths[0], other):
                np.testing.assert_array_equal(a, b)


class TestExecution(unittest.TestCase):
    def test_straight_path_in_uniform_wind_matches_analytic_energy(self):
        d = energy.ZENG2019
        wind = UniformWind([4.0, -1.0, 0.0])
        pts = np.array([[0.0, 0, 50], [300.0, 0, 50], [300.0, 400, 50]])
        v = np.array([12.0, 9.0])
        r = flight.fly(pts, v, wind, 1.0, 0.0, d)
        exact = (energy.power_level(np.hypot(12 - 4, 1), d) * 300 / 12
                 + energy.power_level(np.hypot(4, 9 + 1), d) * 400 / 9)
        self.assertAlmostEqual(r['energy_J'], float(exact), places=6)
        self.assertAlmostEqual(r['time_s'], 300 / 12 + 400 / 9, places=9)
        self.assertTrue(r['feasible'])
        soc, _, ok = flight.battery_check(r['power'], r['dt'], flight.battery.PACK_6S_5000)
        self.assertTrue(ok)
        self.assertLess(soc, 1.0)

    def test_infeasible_when_airspeed_exceeds_limit(self):
        pts = np.array([[0.0, 0, 50], [200.0, 0, 50]])
        r = flight.fly(pts, [10.0], UniformWind([-12.0, 0, 0]), 1.0, 0.0, energy.ZENG2019)   # 22 m/s airspeed
        self.assertFalse(r['feasible'])
        self.assertGreater(r['n_over_airspeed'], 0)
        r = flight.fly(pts, [10.0], UniformWind([-8.0, 0, 0]), 1.0, 0.0, energy.ZENG2019)
        self.assertTrue(r['feasible'])
        # the planner never picks a speed that would exceed the limit
        e = flight.speed_energy(np.array([[1.0, 0, 0]]), np.array([[-12.0, 0, 0]]), energy.ZENG2019)[0]
        self.assertTrue(np.all(np.isinf(e[flight.SPEEDS > 8.0])))
        self.assertTrue(np.all(np.isfinite(e[flight.SPEEDS <= 8.0])))

    def test_amendment_1_saturates_at_the_airspeed_limit(self):
        d = energy.ZENG2019
        pts = np.array([[0.0, 0, 50], [200.0, 0, 50]])
        # headwind 12 m/s, commanded 10 m/s -> saturated ground speed 8 m/s (airspeed exactly 20)
        r = flight.fly(pts, [10.0], UniformWind([-12.0, 0, 0]), 1.0, 0.0, d, saturate=True)
        self.assertTrue(r['feasible'])
        self.assertAlmostEqual(r['saturated_fraction'], 1.0)
        self.assertAlmostEqual(r['time_s'], 200 / 8, places=9)
        self.assertAlmostEqual(r['extra_time_s'], 200 / 8 - 200 / 10, places=9)
        self.assertAlmostEqual(r['energy_J'], float(energy.power_level(20.0, d)) * 200 / 8, places=6)
        # crosswind 12 m/s: g = sqrt(20^2 - 12^2) = 16 m/s
        g, bad = flight.saturated_speed(np.array([[1.0, 0, 0]]), np.array([18.0]), np.array([[0.0, 12.0, 0]]))
        self.assertAlmostEqual(g[0], 16.0)
        self.assertFalse(bad[0])
        # below the limit nothing changes
        r = flight.fly(pts, [10.0], UniformWind([-8.0, 0, 0]), 1.0, 0.0, d, saturate=True)
        self.assertEqual(r['saturated_fraction'], 0.0)
        self.assertAlmostEqual(r['extra_time_s'], 0.0)
        # headwind stronger than the limit: no forward progress -> truly infeasible
        r = flight.fly(pts, [10.0], UniformWind([-21.0, 0, 0]), 1.0, 0.0, d, saturate=True)
        self.assertFalse(r['feasible'])
        self.assertGreater(r['n_truly_infeasible'], 0)

    def test_shortcut_never_raises_the_planners_cost(self):
        class Open:
            def segments_free(self, a, b):
                return np.ones(len(a), bool)
        pts = np.array([[0.0, 0, 50], [10, 10, 50], [20, 0, 50], [30, 10, 50], [40, 0, 50]])
        m = flight.Model(UniformWind([2.0, 0, 0]), 1.0, 0.0, energy.ZENG2019)
        out = flight.shortcut(pts, m, Open())
        np.testing.assert_array_equal(out, pts[[0, -1]])
        before = flight.segment_cost(m, pts[:-1], pts[1:])[0].sum()
        after = flight.segment_cost(m, out[:-1], out[1:])[0].sum()
        self.assertLessEqual(after, before)


if __name__ == '__main__':
    unittest.main()
