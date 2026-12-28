import copy
import itertools
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import drop_stops
import fields
import locate
import mission
import planners
import react
import run
import tiles
try:
    import policy
except ImportError:
    policy = None


def city(seed=3, walls=6):
    """A small made-up tile: flat ground, box buildings 20 m tall, sources 2 m above the streets."""
    rng = np.random.default_rng(seed)
    surface = np.zeros((128, 128))
    for _ in range(walls):
        r, c = rng.integers(15, 95, 2)
        surface[r:r + rng.integers(12, 25), c:c + rng.integers(12, 25)] = 20.0
    street = np.argwhere(surface == 0)
    rc = street[rng.choice(len(street), 24, replace=False)]
    sources = np.column_stack([rc[:, 1] - 63.5, rc[:, 0] - 63.5, np.full(24, 2.0)])
    return tiles.Tile('made_up', surface, surface > 0, sources)


class Rules(unittest.TestCase):
    def test_localisable(self):
        self.assertTrue(mission.localisable([(0, 0), (20, 0), (10, 18)]))
        self.assertFalse(mission.localisable([(0, 0), (30, 0)]))                           # two points
        self.assertFalse(mission.localisable([(0, 0), (30, 0), (60, 0), (90, 0)]))         # on one line
        self.assertFalse(mission.localisable([(0, 0), (19, 0), (10, 17), (5, 5)]))         # too close together
        self.assertTrue(mission.localisable([(0, 0), (1, 0), (30, 0), (60, 0), (30, 25)])) # one good triple is enough

    def test_triangles_agree_with_localisable(self):
        rng = np.random.default_rng(0)
        for _ in range(50):
            xy = rng.uniform(0, 40, (6, 2))
            self.assertEqual(bool(mission.triples(xy).any()), mission.localisable(xy))

    def test_airspace_is_legal_and_connected(self):
        tile = city()
        air = mission.Airspace(tile, 15.0)
        wall = np.argwhere(tile.building) - 63.5                                           # (y, x) of building cells
        points = np.random.default_rng(0).uniform(-64, 64, (4000, 2))                      # anywhere, not only centres
        points = points[air.legal[tiles.cell(points[:, 0]), tiles.cell(points[:, 1])]]
        to_wall = np.maximum(np.abs(points[:, None] - wall[None]) - 0.5, 0)                # to the edge of each cell
        self.assertGreaterEqual(np.linalg.norm(to_wall, axis=2).min(), mission.CLEARANCE)
        self.assertTrue(np.isfinite(planners.Belief(air).cost).all())

    def test_segment_check_agrees_with_dense_sampling(self):
        air = mission.Airspace(city(), 15.0)
        rng = np.random.default_rng(0)
        a, b = (air.xyz[rng.integers(0, len(air.xyz), 400)] for _ in 'ab')
        p = a[:, None] + np.linspace(0, 1, 20001)[None, :, None] * (b - a)[:, None]
        dense = air.legal[tiles.cell(p[..., 1]), tiles.cell(p[..., 0])].all(1)
        free = air.segments_free(a, b)
        self.assertTrue(0 < free.sum() < 400)
        self.assertLessEqual((free != dense).sum(), 4)                                     # only grazes at a cell corner
        one_by_one = [air.segments_free(a[k:k + 1], b[k:k + 1])[0] for k in range(400)]
        np.testing.assert_array_equal(free, one_by_one)

    def test_no_flight_over_low_roofs(self):
        tile = city()
        air = mission.Airspace(tile, 30.0)                                                 # buildings are only 20 m tall
        self.assertFalse((air.legal & tile.building).any())


class Maps(unittest.TestCase):
    def test_line_of_sight(self):
        surface = np.zeros((128, 128))
        surface[:, 60:68] = 20.0                                                           # a wall across the tile
        tile = tiles.Tile('wall', surface, surface > 0, np.array([[-30.5, 0.5, 2.0]]))
        _, gain = fields.line_of_sight(tile, 15.0)
        self.assertTrue(mission.heard(gain[0, 64, 20]))
        self.assertFalse(mission.heard(gain[0, 64, 100]))
        self.assertAlmostEqual(gain[0, 64, 33], -fields.FSPL_1M_DB - 20 * np.log10(13), places=6)

    def test_network_maps_are_kept(self):
        calls = []

        def predict(surface, sources, altitude, model):
            calls.append(altitude)
            return np.full((len(sources), 128, 128), -altitude, np.float32)
        with tempfile.TemporaryDirectory() as d, mock.patch.object(tiles, 'DATA', Path(d)), \
                mock.patch.object(fields, '_network', lambda: (predict, None)):
            for altitude in (15.0, 30.0, 15.0):
                self.assertEqual(fields.network(city(), altitude)[1][3, 5, 9], -altitude)
            fields.network(city(seed=4), 15.0)                                             # another tile of the same name
        self.assertEqual(calls, [15.0, 30.0, 15.0])

    def test_cfd_file_is_read_as_henry_writes_it(self):
        tile = city()
        wind = np.zeros((4, 128, 128, 3), np.float32)
        wind[1, 5, 9] = (0.5, -0.25, 0.1)
        with tempfile.TemporaryDirectory() as d:
            np.savez(Path(d) / 'dev_made_up_r2.npz', wind=wind, planes_m=np.array([15., 30., 45., 60.]), rot=2)
            w = fields.cfd(tile, 30.0, 2, u_ref=8.0, folder=d, prefix='dev_')
            for converged in (True, False):
                (Path(d) / 'dev_made_up_r2.json').write_text(json.dumps(dict(convergence=dict(converged=converged))))
                self.assertEqual(fields.settled('made_up', 2, folder=d, prefix='dev_'), converged)
        np.testing.assert_allclose(w[5, 9], (4.0, -2.0, 0.8), rtol=1e-6)
        point = np.array([[9 - 63.5, 5 - 63.5, 30.0]])
        np.testing.assert_allclose(fields.WindMap(w).velocity(point)[0][0], w[5, 9])


class Turns(unittest.TestCase):
    def fly(self, path, speed, wind=(0, 0, 0)):
        path = np.array(path, float)
        return mission.fly_with_turns(path, [speed] * (len(path) - 1), lambda pts: np.tile(np.array(wind, float), (len(pts), 1)))

    def test_straight_flight_from_rest_to_rest(self):
        f = self.fly([(0, 0, 0), (200, 0, 0)], 12.0)
        self.assertAlmostEqual(f['time_s'], 200 / 12 + 12 / mission.ACCELERATION, delta=0.1)
        self.assertAlmostEqual(self.fly([(0, 0, 0), (12, 0, 0)], 20.0)['time_s'], 2 * (12 / mission.ACCELERATION) ** 0.5, places=6)

    def test_long_flight_costs_the_same_as_cruise(self):
        cruise = mission.energy.energy_per_metre(np.array([1.0, 0, 0]), 12.0, np.array([4.0, 0, 0]), mission.DRONE)
        self.assertAlmostEqual(self.fly([(0, 0, 0), (50000, 0, 0)], 12.0, (4, 0, 0))['energy_J'] / (50000 * cruise), 1, places=2)

    def test_sharper_turns_cost_more(self):
        cost = [self.fly([(0, 0, 0), (60, 0, 0), (60 + 60 * np.cos(t), 60 * np.sin(t), 0)], 12.0)['energy_J'] for t in (0, 0.5, 1.6, 3.1)]
        self.assertEqual(cost, sorted(cost))
        self.assertGreater(cost[2], 1.1 * cost[0])


    def test_planners_reckon_with_turns(self):
        tile = city()
        air, wind = mission.Airspace(tile, 15.0), fields.WindMap(fields.log_law(tile, 15.0, 0))
        hears = mission.heard(fields.line_of_sight(tile, 15.0)[1])
        problem, belief = planners.Problem(air, hears), planners.Belief(air, wind)
        start = planners.cover_tour(problem, belief)[0]
        with mock.patch.object(planners, 'SEARCH_ROUNDS', 10):
            found = planners.energy_search(problem, belief, start)
        flown = mission.score(*planners.build(belief, found), hears, wind)
        self.assertTrue(flown['ok'][problem.targets].all())
        self.assertAlmostEqual(flown['energy_J'], planners.planned_cost(belief, found), places=6)     # true wind = planned wind
        self.assertLessEqual(flown['energy_J'], planners.planned_cost(belief, start) + 1e-6)

    def test_plans_keep_a_margin_to_the_top_airspeed(self):
        tile = city()
        air, wind = mission.Airspace(tile, 15.0), fields.WindMap(fields.log_law(tile, 15.0, 0, u_ref=14.0))
        corners = [int(np.argmin(np.hypot(*(air.xyz[:, :2] - p).T))) for p in ((60, -62), (60, 60), (-62, 60))]
        for margin, kept in ((0.0, False), (mission.AIRSPEED_MARGIN, True)):
            with mock.patch.object(mission, 'AIRSPEED_MARGIN', margin):
                path, speeds = planners.build(planners.Belief(air, wind), corners)
            slower = mission.fly_with_turns(path, speeds, lambda pts: wind.velocity(pts)[0], top=mission.flight.V_AIR_MAX - 1.0)
            self.assertEqual(slower['over_airspeed'], not kept)

    def test_strong_wind_lowers_the_planned_airspeed_on_the_predicted_wind_only(self):
        with mock.patch.object(mission, 'AIRSPEED_MARGIN', 1.0), mock.patch.object(fields, 'U_REF', 8.0):
            for speed, plan_wind, margin in ((8.0, 'network', 1.0), (11.0, 'network', 1.0), (14.0, 'network', 3.0), (14.0, 'cfd', 1.0)):
                for _ in range(2):                                       # the main process and then its workers
                    run.set_flight(True, speed, plan_wind)
                self.assertAlmostEqual(mission.AIRSPEED_MARGIN, margin)

    def test_stops_that_listening_on_the_way_makes_needless_are_dropped(self):
        air = mission.Airspace(city(), 15.0)
        problem, belief = planners.Problem(air, np.ones((1, 128, 128), bool)), planners.Belief(air)
        far = [int(np.argmin(np.hypot(*(air.xyz[:, :2] - p).T))) for p in ((-62, 20), (20, 20), (20, -62))]
        order, cost = planners.trim(problem, belief, far)
        self.assertLess(len(order), 3)
        self.assertLess(cost, planners.planned_cost(belief, far))
        self.assertTrue(planners.heard_on_the_way(problem, planners.build(belief, order)[0]))
        self.assertEqual(planners.trim(problem, belief, [])[1], np.inf)                    # nothing heard at the launch point


class Edges(unittest.TestCase):
    def test_wind_too_strong_to_fly_back(self):
        """A street where the headwind is stronger than the drone: planners that know it stay out, and none crashes or hangs."""
        tile = city()
        air = mission.Airspace(tile, 15.0)
        hears = mission.heard(fields.line_of_sight(tile, 15.0)[1])
        field = fields.log_law(tile, 15.0, 0)
        field[:, 84:] = (21.0, 0.0, 0.0)                                                   # faster than the drone can fly
        wind = fields.WindMap(field)
        problem, plans = run.plan_all(air, hears, wind)
        reachable = plans['energy_search'][0].reachable
        self.assertTrue(0 < reachable.sum() < len(reachable))
        self.assertLess(air.xyz[problem.sites, 0].max(), 24)
        self.assertGreater(len(problem.targets), 0)
        for name, (belief, order, *_) in plans.items():
            flown = mission.score(*planners.build(belief, order), hears, wind)
            if belief.wind is not None:
                self.assertTrue(flown['flyable'], name)
            if 'lawnmower' not in name:
                self.assertTrue(flown['ok'][problem.targets].all(), name)

        field[:] = (21.0, 0.0, 0.0)                                                        # nowhere to go at all
        problem, plans = run.plan_all(air, hears, fields.WindMap(field))
        self.assertEqual(len(problem.targets), 0)
        self.assertEqual(len(plans['energy_search'][1]), 0)

    def test_flight_that_never_leaves_the_launch_point(self):
        tile = city()
        air = mission.Airspace(tile, 15.0)
        hears = mission.heard(fields.line_of_sight(tile, 15.0)[1])
        flown = mission.score(*planners.build(planners.Belief(air), []), hears, fields.WindMap(fields.log_law(tile, 15.0, 0)))
        self.assertEqual((flown['localised'], flown['energy_J'], flown['length_m']), (0, 0.0, 0.0))

    def test_finished_cases_are_kept(self):
        job = ('main', (-84.0, 'network'), 'made_up', 15.0, 0)
        with (tempfile.TemporaryDirectory() as d, mock.patch.object(run, 'policy', None),
              mock.patch.object(run, 'case', return_value=dict(x=np.float64(1.5))) as case):
            for _ in range(2):
                self.assertEqual(run.kept_case(job, Path(d), dict(a=1)), dict(x=1.5))
            case.assert_called_once()
            with self.assertRaises(SystemExit):
                run.kept_case(job, Path(d), dict(a=2))

    def test_dropping_stops_never_costs_energy(self):
        tile = city()
        air, wind = mission.Airspace(tile, 15.0), fields.WindMap(fields.log_law(tile, 15.0, 0))
        hears = mission.heard(fields.line_of_sight(tile, 15.0)[1])
        belief = planners.Belief(air, wind)
        before = mission.score(*planners.build(belief, planners.greedy(planners.Problem(air, hears, belief.reachable), belief)), hears, wind)
        energy, _, complete = drop_stops.shortened(air, hears, wind)['greedy_dropped']
        self.assertLessEqual(energy, before['energy_J'] + 1)
        self.assertTrue(complete)

    def test_empty_radio_check(self):
        self.assertIsNone(run.spread([]))
        self.assertIsNone(run.share(0, 0))


class Planners(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.enterClassContext(mock.patch.object(mission, 'TURN_COST', False))              # route costs are exact only then
        cls.tile = city()
        cls.hears = mission.heard(fields.line_of_sight(cls.tile, 15.0)[1])
        cls.air = mission.Airspace(cls.tile, 15.0)
        cls.wind = fields.WindMap(fields.log_law(cls.tile, 15.0, 0))
        cls.problem = planners.Problem(cls.air, cls.hears)
        cls.blind, cls.aware = planners.Belief(cls.air), planners.Belief(cls.air, cls.wind)
        cls.cover, cls.proven = planners.cover_tour(cls.problem, cls.aware)
        cls.search = planners.energy_search(cls.problem, cls.aware, cls.cover)
        cls.plans = dict(blind=(cls.blind, planners.greedy(cls.problem, cls.blind)),
                         aware=(cls.aware, planners.greedy(cls.problem, cls.aware)),
                         cover=(cls.aware, cls.cover), search=(cls.aware, cls.search))

    def test_every_plan_localises_its_targets(self):
        self.assertGreater(len(self.problem.targets), 15)
        site = {int(n): i for i, n in enumerate(self.problem.sites)}
        for name, (belief, order) in self.plans.items():
            chosen = [site[int(n)] for n in order]
            if name != 'search':                                                           # it counts on what is heard on the way
                self.assertTrue(all(self.problem.solved(k, chosen) for k in self.problem.targets), name)
            flown = mission.score(*planners.build(belief, order), self.hears, self.wind)
            self.assertTrue(flown['ok'][self.problem.targets].all(), name)

    def test_paths_are_legal_closed_and_visit_their_waypoints(self):
        for name, (belief, order) in self.plans.items():
            path, speeds = planners.build(belief, order)
            self.assertEqual(len(speeds), len(path) - 1)
            self.assertTrue(self.air.segments_free(path[:-1], path[1:]).all(), name)
            for end in (path[0], path[-1]):
                np.testing.assert_allclose(end, self.air.xyz[self.air.launch])
            for node in order:
                self.assertLess(np.linalg.norm(path - self.air.xyz[node], axis=1).min(), 1e-9, name)

    def test_flight_costs_no_more_than_the_plan_claims(self):
        """True wind = planned wind here, so the energy flown must not exceed the sum of the planner's route costs."""
        for order in (self.cover, self.search):
            stops = np.r_[self.air.launch, order, self.air.launch].astype(int)
            claim = self.aware.cost[stops[:-1], stops[1:]].sum()
            flown = mission.score(*planners.build(self.aware, order), self.hears, self.wind)['energy_J']
            self.assertLessEqual(flown, claim * (1 + 1e-6))

    def test_wind_aware_costs_are_asymmetric(self):
        a, b = np.argmin(self.air.xyz[:, 0]), np.argmax(self.air.xyz[:, 0])
        self.assertLess(self.aware.cost[a, b], self.aware.cost[b, a])                      # wind blows along +x

    def test_search_is_not_worse_than_the_cover_it_starts_from(self):
        def cost(order):
            stops = np.r_[self.air.launch, order, self.air.launch].astype(int)
            return self.aware.cost[stops[:-1], stops[1:]].sum()
        self.assertLessEqual(cost(self.search), cost(self.cover) + 1e-6)

    def test_small_problem_against_brute_force(self):
        """On 11 sites every subset can be tried: the integer program finds the fewest, the search the cheapest."""
        rng = np.random.default_rng(1)
        for _ in range(4):
            p = planners.Problem(self.air, self.hears)
            pick = np.sort(rng.choice(len(p.sites), 11, replace=False))
            p.sites, p.hears, p.T = p.sites[pick], rng.random((4, 11)) < 0.7, p.T[np.ix_(pick, pick, pick)]
            p.far = p.T.any(2)
            p.targets = np.array([k for k in range(4) if p.solved(k, range(11))], int)
            fewest, cheapest = 99, np.inf
            for size in range(1, 12):
                for s in itertools.combinations(range(11), size):
                    if all(p.solved(k, s) for k in p.targets):
                        fewest = min(fewest, size)
                        cheapest = min(cheapest, planners.ordered(p, self.aware, list(s))[1])
            cover, proven = planners.cover_tour(p, self.aware)
            self.assertTrue(proven)
            self.assertEqual(len(cover), fewest)
            found = planners.energy_search(p, self.aware, cover, trimming=False)
            stops = np.r_[self.air.launch, found, self.air.launch].astype(int)
            self.assertAlmostEqual(self.aware.cost[stops[:-1], stops[1:]].sum(), cheapest, places=4)

    def test_exact_tour_against_all_orders(self):
        cost = np.random.default_rng(2).uniform(1, 9, (7, 7))
        best = min(planners.tour_cost(cost, t) for t in itertools.permutations(range(1, 7)))
        self.assertAlmostEqual(planners.tour_cost(cost, planners.exact_tour(cost)), best)
        self.assertGreaterEqual(planners.tour_cost(cost, planners.improved_tour(cost, list(range(1, 7)))), best - 1e-9)


class Locate(unittest.TestCase):
    def test_true_position_fits_best_at_any_power(self):
        """With perfect predictions the best fit is the transmitter itself, also when its power is wrong by 10 dB."""
        tile = city()
        maps = fields.shadow_loss(tile, 15.0)[1]
        path = np.array([(-60, -60, 15), (0, -60, 15), (0, 0, 15), (40, 40, 15)], float)
        pts = mission.listen(path, np.zeros((1, 128, 128), bool))[0]
        predicted = locate.along(maps, pts)
        level = locate.measure(predicted[7], np.random.default_rng(0), noise=0.0)
        self.assertGreater((~np.isnan(level)).sum(), 3)
        self.assertEqual(int(locate.misfit(level, predicted).argmin()), 7)
        self.assertAlmostEqual(float(locate.misfit(level, predicted)[7]), 0.0)
        self.assertEqual(int(locate.misfit(level, predicted - 10, locate.ANY_POWER).argmin()), 7)

    def test_silence_only_counts_against_loud_predictions(self):
        silent = np.array([np.nan, np.nan])
        predicted = np.array([[-120.0, -90.0], [-74.0, -90.0]])
        np.testing.assert_allclose(locate.misfit(silent, predicted), [0.0, 5.0])

    def test_possible_positions_are_on_open_ground(self):
        tile = city()
        tile = tiles.Tile(tile.name, tile.surface, tile.building, tile.sources, np.zeros((128, 128)))
        grid = locate.possible_positions(tile)
        self.assertFalse(tile.building[tiles.cell(grid[:, 1]), tiles.cell(grid[:, 0])].any())


class React(unittest.TestCase):
    def setUp(self):
        tile = city()
        self.air = mission.Airspace(tile, 15.0)
        self.belief = planners.Belief(self.air)
        self.maps = fields.shadow_loss(tile, 15.0)[1]
        self.sources = tile.sources

    def test_certainty_grows_and_finds_the_transmitter(self):
        """With perfect maps the drone is unsure before take-off and right after the route, and flies the route's energy."""
        problem = planners.Problem(self.air, mission.heard(self.maps), self.belief.reachable)
        route = planners.build(self.belief, planners.greedy(problem, self.belief))
        wind = fields.WindMap(np.zeros((128, 128, 3)))
        tracker = react.Tracker(self.sources, self.maps)
        self.assertLess(tracker.guess()[1], 0.5)
        k = int(problem.targets[0])
        rows = react.fly(self.belief, wind, self.maps[k], tracker, route, np.inf, np.random.default_rng(0), False)
        self.assertGreater(rows[-1][1], 0.9)
        self.assertEqual(rows[-1][2], k)
        self.assertAlmostEqual(rows[-1][0], mission.fly_with_turns(*route, mission.still_air)['energy_J'], places=4)

    def test_hear_once_needs_less_than_three_points(self):
        every = planners.Problem(self.air, mission.heard(self.maps), self.belief.reachable)
        once = react.HearOnce(self.air, mission.heard(self.maps), self.belief.reachable)
        chosen = planners.greedy_set(once, self.belief)
        self.assertTrue(all(once.hears[k, chosen].any() for k in once.targets))
        self.assertLess(len(chosen), len(planners.greedy_set(every, self.belief)))


@unittest.skipUnless(policy, 'needs torch and numba')
class Policy(unittest.TestCase):
    """The rules must hold for any weights, so an untrained network flies here."""
    @classmethod
    def setUpClass(cls):
        cls.tile = city()
        cls.hears = mission.heard(fields.line_of_sight(cls.tile, 15.0)[1])
        cls.wind = fields.WindMap(fields.log_law(cls.tile, 15.0, 0))
        cls.belief = planners.Belief(mission.Airspace(cls.tile, 15.0), cls.wind)
        cls.city = policy.City(cls.belief, cls.hears, cls.tile.sources)
        policy.torch.manual_seed(0)
        cls.network = policy.Policy()

    def test_targets_agree_with_the_other_planners(self):
        targets = planners.Problem(self.belief.air, self.hears).targets
        self.assertGreater(len(targets), 15)
        self.assertEqual(self.city.targets, sum(1 << int(k) for k in targets))

    def test_a_finished_flight_has_heard_enough(self):
        for f in policy.finish(self.network, self.city, [policy.Flight(self.city) for _ in range(8)], None):
            stops = [0, *f.order, 0]
            path = np.concatenate([self.city.leg(a, b)[0] for a, b in zip(stops[:-1], stops[1:])])
            points, heard = mission.listen(path, self.hears)
            self.assertTrue(all(mission.localisable(points[h]) for k, h in enumerate(heard) if self.city.targets >> k & 1))

    def test_plan_localises_every_target_and_does_not_get_worse_with_more_routes(self):
        energy = []
        for routes in (1, 16):
            order = policy.plan(self.network, self.belief, self.hears, self.tile.sources, routes)
            flown = mission.score(*planners.build(self.belief, order), self.hears, self.wind)
            self.assertTrue(flown['ok'][[k for k in range(24) if self.city.targets >> k & 1]].all())
            energy.append(flown['energy_J'])
        self.assertLess(energy[1], energy[0])

    def test_mirrored_cities_look_the_same(self):
        """A city seen in a mirror gives the same scores once the network is told to mirror it back."""
        flip = np.diag([-1.0, 1.0])
        other = copy.copy(self.city)
        other.xy, other.wind = self.city.xy @ flip, self.city.wind @ flip
        other.sources = self.city.sources * (-1, 1, 1)
        view = policy.view_tensors([policy.Flight(self.city).view()], len(self.city.nodes))
        with policy.torch.no_grad():
            scores = [self.network(c, self.network.look(c), policy.torch.zeros(1, dtype=int), view)[0].numpy()
                      for c in (policy.city_tensors([self.city]), policy.city_tensors([other], flip[None]))]
        np.testing.assert_allclose(*scores, atol=1e-4)


if __name__ == '__main__':
    unittest.main()
