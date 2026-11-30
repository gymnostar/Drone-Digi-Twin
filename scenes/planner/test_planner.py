"""Unit tests for the turbine planner.  Run: .venv/bin/python -m unittest discover -s scenes/planner"""
import hashlib
import inspect
import subprocess
import unittest
from pathlib import Path

import numpy as np

from energy import energy_per_metre
from planner import V_GROUND, Lattice, World, shortcut
from score import score_path, segment_energies
from wind import HUB_HEIGHT, LOOKUP_PATH, AnalyticTurbineWind, load_wind

HERE = Path(__file__).resolve().parent
HENRY = "ee810008240097652c107579d5f7162ed1e1c189"


class TestCopiedModels(unittest.TestCase):
    def test_energy_and_battery_are_byte_identical_to_henrys_commit(self):
        for name in ("energy.py", "battery.py"):
            blob = subprocess.run(["git", "cat-file", "blob", f"{HENRY}:DLR/planner/{name}"], cwd=HERE,
                                  capture_output=True, check=True).stdout
            local = (HERE / name).read_bytes()
            self.assertEqual(hashlib.sha256(local).hexdigest(), hashlib.sha256(blob).hexdigest(), name)
            obj = subprocess.run(["git", "hash-object", str(HERE / name)], capture_output=True, text=True).stdout
            ref = subprocess.run(["git", "rev-parse", f"{HENRY}:DLR/planner/{name}"], cwd=HERE,
                                 capture_output=True, text=True).stdout
            self.assertEqual(obj.strip(), ref.strip(), name)


class TestWind(unittest.TestCase):
    def test_wind_from_north_blows_toward_minus_north(self):
        U, status = AnalyticTurbineWind().velocity(np.array([[0.0, 300.0, HUB_HEIGHT]]), 8.0, 0.0)
        self.assertAlmostEqual(U[0, 1], -8.0, places=9)
        self.assertAlmostEqual(U[0, 0], 0.0, places=9)
        self.assertEqual(status[0], 1)            # 300 m upstream: outside the CFD box

    def test_wake_is_downstream(self):
        w = AnalyticTurbineWind()
        # from west (270): wind blows east, wake at +east
        U, status = w.velocity(np.array([[100.0, 0, HUB_HEIGHT], [-100.0, 0, HUB_HEIGHT]]), 8.0, 270.0)
        self.assertTrue(np.all(status == 0))
        self.assertLess(U[0, 0], 0.8 * 8.0)
        self.assertAlmostEqual(U[1, 0], 8.0)

    def test_below_ground_is_nan(self):
        U, status = AnalyticTurbineWind().velocity(np.array([[0.0, 50.0, -1.0]]), 8.0, 0.0)
        self.assertEqual(status[0], 2)
        self.assertTrue(np.isnan(U).all())


class TestCfdLookup(unittest.TestCase):
    def test_load_cfd_returns_swiftwind_with_downstream_deficit(self):
        wind, label = load_wind("cfd")
        self.assertEqual(type(wind).__name__, "SwiftWind")
        self.assertEqual(Path(inspect.getfile(type(wind))).resolve(), LOOKUP_PATH)
        self.assertIn("CFD", label)
        # wind from north: (0, -100) is 100 m downstream (south), (0, +100) is 100 m upstream
        U, status = wind.velocity(np.array([[0.0, -100.0, HUB_HEIGHT], [0.0, 100.0, HUB_HEIGHT]]), 8.7, 0.0)
        self.assertTrue(np.all(status == 0))
        self.assertLess(U[0, 1], 0.0)                                   # blowing south
        self.assertGreater(abs(U[0, 1]), 5 * abs(U[0, 0]))
        self.assertLess(np.linalg.norm(U[0]), 0.95 * np.linalg.norm(U[1]))   # wake deficit


class TestEnergy(unittest.TestCase):
    def test_zero_wind_level_flight_is_symmetric(self):
        w = AnalyticTurbineWind()
        p = np.array([[-250.0, 0, 30], [-50, -60, 30], [80, 40, 30], [250, 0, 30]])
        e_ab = score_path(p, w, 0.0, 270.0)["battery_Wh"]
        e_ba = score_path(p[::-1], w, 0.0, 270.0)["battery_Wh"]
        self.assertAlmostEqual(e_ab, e_ba, places=9)

    def test_headwind_gives_higher_airspeed_than_tailwind(self):
        d, wind = np.array([1.0, 0, 0]), np.array([5.0, 0, 0])
        v_air_tail = np.linalg.norm(V_GROUND * d - wind)
        v_air_head = np.linalg.norm(V_GROUND * d + wind)
        self.assertGreater(v_air_head, v_air_tail)
        # and the energy model sees the same airspeed: J/m equals the still-air value at that airspeed
        self.assertAlmostEqual(float(energy_per_metre(d, V_GROUND, -wind)),
                               float(energy_per_metre(d, v_air_head, np.zeros(3))) * v_air_head / V_GROUND)


class TestPlanner(unittest.TestCase):
    def test_segment_check_catches_rotor_crossing_between_clear_endpoints(self):
        world = World(270.0)                      # rotor disc in the north-up plane at east = 0
        a, b = np.array([-40.0, 0, HUB_HEIGHT]), np.array([40.0, 0, HUB_HEIGHT])
        self.assertTrue(world.clear(np.array([a, b])).all())
        self.assertFalse(world.segments_clear(a, b)[0])
        self.assertTrue(world.segments_clear(a + [0, 60, 0], b + [0, 60, 0])[0])

    def test_rotor_follows_wind_direction(self):
        p = np.array([[0.0, 20.0, HUB_HEIGHT]])   # 20 m north of the hub
        self.assertTrue(World(270.0).hits_obstacle(p)[0])    # rotor plane north-south
        self.assertFalse(World(0.0).hits_obstacle(p)[0])     # rotor plane east-west, 20 m > axial extent 13 m

    def test_zero_wind_paths_have_equal_energy(self):
        # Level endpoints with an unobstructed straight line. (Where the turbine blocks the line the
        # shortest path may climb over it, which costs W*climb, so zero-wind energies then differ;
        # compare.py reports that zero-wind control separately.)
        w = AnalyticTurbineWind()
        world = World(270.0)
        lat = Lattice(world)
        s, g = lat.node((-250.0, 100, 30)), lat.node((250.0, 60, 30))
        short, L = lat.shortest(s, g)
        cost = lat.energy_costs(lat.edge_wind(w, 0.0))
        aware, E = lat.cheapest(cost, s, g)
        short = shortcut(short, world)
        aware = shortcut(aware, world, lambda a, b: segment_energies(a, b, w, 0.0, 270.0))
        e_s = score_path(short, w, 0.0, 270.0)["battery_Wh"]
        e_a = score_path(aware, w, 0.0, 270.0)["battery_Wh"]
        self.assertAlmostEqual(e_a / e_s, 1.0, delta=1e-3)

    def test_astar_energy_never_beats_bound(self):
        w = AnalyticTurbineWind()
        lat = Lattice(World(0.0))
        s, g = lat.node((0.0, -250, 30)), lat.node((0.0, 250, 30))
        cost = lat.energy_costs(lat.edge_wind(w, 8.7))
        _, E = lat.cheapest(cost, s, g)
        short, _ = lat.shortest(s, g)
        idx = [lat.node(p) for p in short]
        e_short = sum(cost[lat.indptr[i] + np.flatnonzero(lat.dst[lat.indptr[i]:lat.indptr[i + 1]] == j)[0]]
                      for i, j in zip(idx[:-1], idx[1:]))
        self.assertLessEqual(E, e_short + 1e-9)


if __name__ == "__main__":
    unittest.main()
