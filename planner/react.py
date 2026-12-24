"""A drone that reacts to what it hears: find one hidden transmitter of unknown power, then fly home. Writes
results/react.json.

    .venv/bin/python planner/react.py              # all test tiles at 15 and 30 m (about 7 hours on 4 cores)
    .venv/bin/python planner/react.py --tiles 5    # pilot, saves nothing unless --out is given

After every measurement the drone scores each possible position as in locate.py and turns the scores into probabilities.
Its certainty is the probability that the transmitter is within NEAR_M of the best guess. It keeps listening on the way
home, and answers after landing. Two search routes, both from the energy search:
    listed   from which the other 21 candidates of the tile can be located (the route of locate.py)
    wide     on which a transmitter anywhere on the open ground is heard at least once
and three ways to use them:
    fixed    fly the route to its end
    stop     go home as soon as the certainty reaches a limit
    replan   once the signal is heard, choose each next stop by the certainty it should add per joule, then as `stop`
The limits and MISFIT_SCALE were chosen on 15 validation tiles.
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import fields
import flight
import locate
import mission
import planners
import tiles
from run import OUT, make_wind, spread

NEAR_M = 10.0                    # m, a guess this close counts as found
MISFIT_SCALE = 15.0              # dB of summed misfit that make a position e times less likely
HEARD_MARGIN = 3.0               # dB above the limit that the wide route asks for, because the predicted maps are not exact
WIDE_BUDGET = 1.8                # the replanning drone turns home at this many times the energy of the listed route
METHODS = {                      # name: (route, replan, certainty limit; above 1 = never stop early)
    'fixed listed': ('listed', False, 1.1),
    'stop listed': ('listed', False, 0.9),
    'fixed wide': ('wide', False, 1.1),
    'stop wide': ('wide', False, 0.95),
    'replan wide': ('wide', True, 0.85),
}
SAMPLES = 80                     # likely positions and powers that the next stop has to tell apart
REACH = 60                       # nearest stops compared at each decision
RETHINK_M = 20.0                 # m flown before the drone chooses again


class Tracker:
    """Probability of every possible position and power, given the measurements so far."""

    def __init__(self, grid, maps, scale=MISFIT_SCALE):
        self.maps, self.scale = maps, scale
        self.near = np.linalg.norm(grid[:, None, :2] - grid[None, :, :2], axis=2) <= NEAR_M
        self.loss = np.zeros((len(grid), len(locate.ANY_POWER)))
        self.heard = 0

    def update(self, pts, level):
        """Summed misfit of new measurements (m,) at pts, for every position and power."""
        expected = locate.along(self.maps, pts)[:, None] + locate.ANY_POWER[None, :, None].astype(np.float32)
        got = ~np.isnan(level)
        wrong = np.minimum(np.abs(level[got].astype(np.float32) - expected[..., got]), locate.WORST_MISFIT).sum(2)
        return wrong + np.clip(expected[..., ~got] - mission.HEARD_DB, 0, locate.WORST_MISFIT).sum(2)

    def add(self, pts, level):
        self.loss += self.update(pts, level)
        self.heard += int((~np.isnan(level)).sum())

    def chances(self):
        p = np.exp((self.loss.min() - self.loss) / self.scale)
        return p / p.sum()

    def guess(self):
        """Index of the most likely position and the certainty that it is within NEAR_M."""
        p = self.chances().sum(1)
        best = int(np.argmin(self.loss.min(1)))
        return best, float(self.near[best] @ p)


class HearOnce(planners.Problem):
    """The search phase: every target must be heard somewhere on the way, one point is enough."""
    enough = staticmethod(lambda xy: len(xy) > 0)

    def __init__(self, airspace, heard_map, reachable):
        super().__init__(airspace, heard_map, reachable)
        self.targets = np.flatnonzero(self.hears.any(1))
        self.far = np.zeros_like(self.far)

    def solved(self, k, chosen):
        return bool(self.hears[k, list(chosen)].any())

    def completing(self, k, chosen):
        return self.hears[k]


def best_speeds(belief, path):
    """Speed per segment of one leg, with the cheapest top speed (as planners.build does for a whole route)."""
    speeds = flight.plan_speeds(belief.model, path)
    return min((np.minimum(speeds, top) for top in planners.TOP_SPEEDS), key=lambda v: planners._energy(belief, path, v))


def nearest_node(belief, at):
    """The route node to join from any point of a flight, or None."""
    air = belief.air
    away = np.linalg.norm(air.xyz - at, axis=1)
    near = np.flatnonzero((away <= 2 * mission.ROUTE_GRID) & belief.reachable)
    near = near[air.segments_free(np.repeat(at[None], len(near), 0), air.xyz[near])]
    return int(near[np.argmin(away[near])]) if len(near) else None


def leg_from(belief, at, node, goal):
    """Path and speeds from the point `at`, beside `node`, to the node `goal`."""
    path = np.concatenate([at[None], belief.leg(node, goal) if node != goal else belief.air.xyz[[goal]]])
    path = path[np.r_[True, np.linalg.norm(np.diff(path, axis=0), axis=1) > 1e-6]]
    if len(path) < 2:
        return path, np.zeros(0)
    path = flight.shortcut(path, planners.STRAIGHTEN, belief.air)
    return path, best_speeds(belief, path)


def points(path):
    legs = [flight.segment_samples(a, b, mission.LISTEN_STEP)[1:] for a, b in zip(path[:-1], path[1:])]
    return np.concatenate(legs) if legs else np.zeros((0, 3))


def next_stop(belief, sites, tracker, node, rng):
    """The site with the most certainty gained per extra joule, compared with going home now. The drone also listens on
    the way home, so both plans are judged to the end."""
    cost, home = belief.cost, belief.air.launch
    sites = sites[sites != node]
    sites = sites[np.argsort(cost[node, sites] + cost[sites, home])[:REACH]]
    chances = tracker.chances()
    where, power = np.unravel_index(rng.choice(chances.size, SAMPLES, p=chances.ravel()), chances.shape)
    near = tracker.near[np.ix_(where, where)]
    plans = [points(belief.leg(node, home)) if node != home else belief.air.xyz[[home]]]
    plans += [np.concatenate([points(belief.leg(node, int(s))), points(belief.leg(int(s), home)) if s != home else np.zeros((0, 3))]) for s in sites]
    pts = np.concatenate(plans)
    level = tracker.maps[where][:, tiles.cell(pts[:, 1]), tiles.cell(pts[:, 0])] + locate.ANY_POWER[power, None]
    level = np.maximum(level, mission.HEARD_DB).astype(np.float32)
    ends = np.r_[0, np.cumsum([len(p) for p in plans])]
    certainty = np.empty(len(plans))
    for k, (a, b) in enumerate(zip(ends[:-1], ends[1:])):
        apart = np.abs(level[:, None, a:b] - level[None, :, a:b])
        apart = np.minimum(np.sqrt(apart ** 2 + locate.NOISE_DB ** 2) - locate.NOISE_DB, locate.WORST_MISFIT)     # below the noise tells little
        left = np.exp(-apart.sum(2) / tracker.scale)
        certainty[k] = ((left * near).sum(1) / left.sum(1)).mean()
    extra = cost[node, sites] + cost[sites, home] - cost[node, home] + planners.FREE_STOP_M * belief.per_metre
    return int(sites[np.argmax((certainty[1:] - certainty[0]) / extra)])


def fly(belief, wind, gain, tracker, route, budget, rng, replan):
    """One flight that never stops early: at every measurement, what happens if the drone goes home now.
    gain (128, 128): the true map. Returns rows of (energy of the whole flight, certainty now, guess after landing, heard
    anything), up to the budget. The guess also uses what is heard on the way home."""
    rng, home_rng = rng.spawn(2)
    path, speeds, rows = [belief.air.xyz[belief.air.launch]], [], []
    sites = np.flatnonzero((belief.air.ij % planners.WAYPOINT_EVERY == 0).all(1) & belief.reachable)

    def energy(more, their_speeds):
        whole = np.array(path + list(more[1:]))
        if len(whole) < 2:
            return 0.0
        return mission.fly_with_turns(whole, np.array(speeds + list(their_speeds)), lambda p: wind.velocity(p)[0])['energy_J']

    def advance(leg, leg_speeds, reacting):
        """Fly a leg. False = the budget is spent, True = time to choose again."""
        flown = 0.0
        for a, b, v in zip(leg[:-1], leg[1:], leg_speeds):
            start = a
            for at in flight.segment_samples(a, b, mission.LISTEN_STEP)[1:]:
                silent = tracker.heard == 0
                tracker.add(at[None, :2], locate.measure(locate.along(gain[None], at[None, :2])[0], rng))
                path.append(at), speeds.append(v)                        # as if the leg ended here
                node = nearest_node(belief, at)
                if node is not None:
                    back = leg_from(belief, at, node, belief.air.launch)
                    used = energy(*back)
                    if used > budget:
                        return False
                    rest = points(back[0])
                    level = locate.measure(locate.along(gain[None], rest)[0], home_rng)
                    after = tracker.loss + tracker.update(rest, level) if len(rest) else tracker.loss
                    rows.append((used, tracker.guess()[1] if tracker.heard else 0.0, int(np.argmin(after.min(1))),
                                 bool(tracker.heard or (~np.isnan(level)).any())))
                flown += np.linalg.norm(at - start)
                start = at
                if replan and node is not None and ((silent and tracker.heard) or (reacting and flown >= RETHINK_M)):
                    return True
                if not np.array_equal(at, b):
                    path.pop(), speeds.pop()
        return True
    going = advance(*route, reacting=False)
    if replan and going and tracker.heard:
        while going:
            node = nearest_node(belief, path[-1])
            goal = next_stop(belief, sites, tracker, node, rng)
            going = advance(*leg_from(belief, path[-1], node, goal), reacting=True)
    return rows


def case(job):
    """Every method on one tile at one altitude: one row per transmitter and method."""
    name, altitude = job
    tile = tiles.load(name)
    air = mission.Airspace(tile, altitude)
    wind = make_wind('cfd', 'dev_', tile, altitude, 0)
    truth, traced = fields.ray_traced(tile, altitude)
    grid = locate.possible_positions(tile)
    maps = locate.predictions(tile, altitude, np.concatenate([tile.sources, grid]))
    candidate, maps = maps[:len(tile.sources)], maps[len(tile.sources):]
    others = np.linalg.norm(tile.sources[None] - truth[:, None], axis=2).min(0) > 1e-3
    belief = planners.Belief(air, wind)
    every_8_m = (np.floor(grid[:, :2] / locate.SEARCH_GRID) % 2 == 0).all(1)

    def route(problem):
        return planners.build(belief, planners.energy_search(problem, belief, planners.greedy(problem, belief)))
    routes = dict(listed=route(planners.Problem(air, mission.heard(candidate[others]), belief.reachable)),
                  wide=route(HearOnce(air, mission.heard(maps[every_8_m] - HEARD_MARGIN), belief.reachable)))
    listed = mission.fly_with_turns(*routes['listed'], lambda p: wind.velocity(p)[0])['energy_J']
    out = []
    for k, source in enumerate(truth):
        for key, replan in {(key, replan) for key, replan, _ in METHODS.values()}:
            rng = np.random.default_rng([k, int(altitude)])
            rows = fly(belief, wind, traced[k], Tracker(grid, maps), routes[key], WIDE_BUDGET * listed if replan else np.inf, rng, replan)
            for method, (its_key, its_replan, limit) in METHODS.items():
                if (its_key, its_replan) == (key, replan):
                    out.append(dict(tile=name, altitude=altitude, source=k, method=method, listed_J=round(listed),
                                    **ending([(e, c, float(np.hypot(*(grid[g] - source)[:2])), h) for e, c, g, h in rows], limit)))
    return out


def ending(rows, limit):
    """The flight that turns home at the first measurement with enough certainty, or at the last one."""
    stop = next((r for r in rows if r[1] >= limit), None)
    energy, _, error, heard = stop or rows[-1]
    return dict(energy_J=round(energy), error_m=round(error, 1) if heard else None, stopped=stop is not None)


def summarise(rows):
    out = {}
    for altitude in sorted({r['altitude'] for r in rows}):
        table = out[f'{altitude:g} m'] = {}
        for method in METHODS:
            rs = [r for r in rows if r['altitude'] == altitude and r['method'] == method]
            found = [r['error_m'] is not None and r['error_m'] <= NEAR_M for r in rs]
            table[method] = dict(flights=len(rs), within_10_m=round(float(np.mean(found)), 4), energy_J=spread([r['energy_J'] for r in rs]),
                                 energy_to_listed_route=round(float(np.mean([r['energy_J'] / r['listed_J'] for r in rs])), 4),
                                 error_m=spread([r['error_m'] for r in rs if r['error_m'] is not None]), heard=sum(r['error_m'] is not None for r in rs),
                                 stopped_early=sum(r['stopped'] for r in rs), stopped_but_wrong=sum(r['stopped'] and not f for r, f in zip(rs, found)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--tiles', type=int, help='only N tiles, taken evenly over the test tiles')
    ap.add_argument('--jobs', type=int, default=4)
    ap.add_argument('--out', type=Path)
    a = ap.parse_args()
    out = a.out or (None if a.tiles else OUT)
    names = [n for n in tiles.names() if fields.settled(n, 0, prefix='dev_')]
    if a.tiles:
        names = [names[i] for i in np.linspace(0, len(names) - 1, a.tiles).round().astype(int)]
    start = time.time()
    with ProcessPoolExecutor(a.jobs) as pool:
        rows = [r for part in pool.map(case, [(n, h) for n in names for h in mission.ALTITUDES]) for r in part]
    print(f'{len(rows)} flights in {time.time() - start:.0f} s')
    results = summarise(rows)
    for h, table in results.items():
        for method, t in table.items():
            print(f"{h:5s} {method:13s} {t['within_10_m']:.1%} within 10 m, median error {t['error_m']['median']:.1f} m, {t['energy_J']['mean'] / 1000:.2f} kJ "
                  f"(x{t['energy_to_listed_route']:.2f}), stopped early {t['stopped_early']}, of these wrong {t['stopped_but_wrong']}")
    if out:
        out.mkdir(parents=True, exist_ok=True)
        rules = {k: globals()[k] for k in ('NEAR_M', 'MISFIT_SCALE', 'SAMPLES', 'REACH', 'RETHINK_M', 'HEARD_MARGIN', 'WIDE_BUDGET', 'METHODS')}
        (out / 'react.json').write_text(json.dumps(dict(settings=rules, tiles=len(names), results=results), indent=1) + '\n')


if __name__ == '__main__':
    main()
