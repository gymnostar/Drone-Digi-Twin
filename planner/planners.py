"""The baseline planners. Each one chooses waypoints (where to listen) and their order (how to fly).

A planner sees a Problem: the airspace, what is heard at each lattice node, and the wind it believes. It returns an
ordered list of waypoints; build() turns any such list into a path and a speed per segment. Planners choose waypoints by
what is heard AT them; the score also counts what is heard between them, so a plan can only do better than it claims.
Only the energy search uses that: it drops the waypoints that the flight does not need. A planner that knows the wind
uses it for routes, order and speeds. A wind-blind planner minimises distance and flies at the most economical still-air
speed.
"""
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse.csgraph import dijkstra

import energy
import flight
import mission
import tiles
from mission import DRONE, triples

WAYPOINT_EVERY = 2               # waypoints sit on every 2nd route node in x and y (8 m apart)
LANE_EVERY = 4                   # lawnmower lanes sit on every 4th route row (16 m apart). Wider lanes miss sources: with
                                 # 32 m lanes at 15 m, 28 % of the test tiles stay incomplete (16 m: 6 %)
EXACT_TOUR_MAX = 12              # waypoints: exact tour up to here, 2-opt and Or-opt above
CUTS_PER_ROUND = 4               # cutting planes added per unsolved source and round
MILP_SECONDS = 10.0              # time limit of one integer program
SEARCH_ROUNDS = 100              # remove-and-rebuild rounds of the energy search
SEARCH_NOISE = 0.2               # relative noise on the choices of the energy search
TOP_SPEEDS = (6.0, 8.0, 10.0, 12.0, 15.0, 20.0)  # m/s, one is chosen per flight when turns cost energy
FREE_STOP_M = 2.0                # m of flight added to each detour, so that stops that lie on the route stay finite
STRAIGHTEN = flight.Model(None, None, None, DRONE, fixed_speed=1.0, kind='length')   # shortcuts by distance only
NEAR_LAUNCH = 1e-3               # tie-break of the integer program: prefer waypoints near the launch point


class Problem:
    """One tile and altitude, and `heard_map` (n, 128, 128) bool: where each source is heard. sites = node indices where a waypoint may sit; hears[k, i] = source k is heard
    at site i; T = valid measurement triangles between sites; targets = sources that the sites can localise at all.
    `reachable` (Belief.reachable) keeps only the nodes the drone can fly to and back from in the wind."""

    def __init__(self, airspace, heard_map, reachable=None):
        self.air, self.heard_map = airspace, heard_map
        on_grid = (airspace.ij % WAYPOINT_EVERY == 0).all(1)
        x, y = airspace.xyz[:, 0], airspace.xyz[:, 1]
        self.sites = np.flatnonzero(on_grid if reachable is None else on_grid & reachable)
        self.hears = heard_map[:, tiles.cell(y), tiles.cell(x)][:, self.sites]
        self.T = triples(airspace.xyz[self.sites, :2])
        self.far = self.T.any(2)                               # pairs that can be part of a valid triangle
        self.targets = np.array([k for k, h in enumerate(self.hears) if self._triangle(np.flatnonzero(h))], int)

    def _triangle(self, s):
        return bool(self.T[np.ix_(s, s, s)].any())

    enough = staticmethod(mission.localisable)                 # the same question for any points, not only sites

    def solved(self, k, chosen):
        """Source k is localisable from the chosen sites."""
        return self._triangle([i for i in chosen if self.hears[k, i]])

    def completing(self, k, chosen):
        """Mask over sites: adding this one site to the chosen ones makes source k localisable."""
        s = [i for i in chosen if self.hears[k, i]]
        return self.T[np.ix_(s, s)].any((0, 1)) & self.hears[k] if len(s) > 1 else np.zeros(len(self.sites), bool)


class Belief:
    """What a planner knows about the wind (None = nothing), and the cheapest lattice routes that follow from it."""

    def __init__(self, airspace, wind=None):
        self.air, self.wind, self.legs = airspace, wind, {}
        if wind is None:
            self.model = flight.Model(None, None, None, DRONE, fixed_speed=energy.max_range_speed(DRONE), kind='length')
            edge = airspace.length
        else:
            self.model = flight.Model(wind, None, None, DRONE, top=flight.V_AIR_MAX - mission.AIRSPEED_MARGIN)
            mid = 0.5 * (airspace.xyz[airspace.src] + airspace.xyz[airspace.dst])
            edge = flight.edge_costs(airspace.direction, airspace.length, self.model.velocity(mid), DRONE, [0.0],
                                     top=self.model.top)[0.0]
        n = len(airspace.xyz)
        ok = np.isfinite(edge)
        graph = np.full((n, n), np.inf)
        graph[airspace.src[ok], airspace.dst[ok]] = edge[ok]
        self.per_metre = float(np.median(edge[ok] / airspace.length[ok]))         # typical cost of one metre
        self.cost, self.before = dijkstra(graph, return_predecessors=True)        # between all nodes
        # a strong local headwind can close an edge in one direction; between reachable nodes there is always a route
        self.reachable = np.isfinite(self.cost[airspace.launch]) & np.isfinite(self.cost[:, airspace.launch])
        if mission.TURN_COST:                                                     # a rough price of one more stop
            self.cost += mission.turn_metres() * self.per_metre * (1 - np.eye(n))
            graph[airspace.src[ok], airspace.dst[ok]] = airspace.length[ok]
            self.shortest = dijkstra(graph, return_predecessors=True)[1]

    def route(self, a, b, before):
        path = [b]
        while path[-1] != a:
            path.append(before[a, path[-1]])
        return self.air.xyz[path[::-1]]

    def leg(self, a, b, straight=False):
        """The route from a to b with its needless bends cut: cheapest in the believed wind, or the shortest one."""
        if (a, b, straight) not in self.legs:
            before, model = (self.shortest, STRAIGHTEN) if straight else (self.before, self.model)
            self.legs[a, b, straight] = flight.shortcut(self.route(a, b, before), model, self.air)
        return self.legs[a, b, straight]


def build(belief, order):
    """Path points and commanded speeds for: launch -> waypoints (node indices) in order -> launch."""
    stops = [belief.air.launch, *order, belief.air.launch]
    hops = [(a, b) for a, b in zip(stops[:-1], stops[1:]) if a != b]
    legs = [belief.leg(*hop) for hop in hops]
    if not mission.TURN_COST or not legs:
        path = _join(belief, legs)
        return path, flight.plan_speeds(belief.model, path)

    def fastest_worth(legs):
        """Path, speeds, energy: between close stops a lower top speed is cheaper."""
        path = _join(belief, legs)
        speeds = flight.plan_speeds(belief.model, path)
        return min(((path, v, _energy(belief, path, v)) for v in (np.minimum(speeds, top) for top in TOP_SPEEDS)),
                   key=lambda plan: plan[2])
    best = fastest_worth(legs)
    if belief.wind is not None:                                                   # bends that use the wind also cost turns
        straight = [belief.leg(*hop, straight=True) for hop in hops]
        for k in range(len(legs)):
            if len(straight[k]) != len(legs[k]) or not np.array_equal(straight[k], legs[k]):
                other = fastest_worth(legs[:k] + [straight[k]] + legs[k + 1:])
                if other[2] < best[2]:
                    best, legs[k] = other, straight[k]
    return best[:2]


def _join(belief, legs):
    return np.concatenate([belief.air.xyz[belief.air.launch][None], *(leg[1:] for leg in legs)])


def _energy(belief, path, speeds):
    """Energy of a flight in the wind the planner believes in, turns included."""
    return mission.fly_with_turns(path, speeds, belief.model.velocity, belief.model.top)['energy_J']


# --- 1. lawnmower -----------------------------------------------------------------------------------------------------

def lawnmower(belief, along):
    """Parallel lanes over the legal lattice, every second lane reversed. Waypoints are the ends of each free stretch."""
    air = belief.air
    across, pos = (0, 1) if along == 'x' else (1, 0)
    order = []
    for n, lane in enumerate(range(LANE_EVERY // 2, air.ij.max() + 1, LANE_EVERY)):
        nodes = np.flatnonzero((air.ij[:, across] == lane) & belief.reachable)
        nodes = nodes[np.argsort(air.ij[nodes, pos])]
        if not len(nodes):
            continue
        cut = np.flatnonzero((np.diff(air.ij[nodes, pos]) > 1) | ~air.segments_free(air.xyz[nodes[:-1]], air.xyz[nodes[1:]]))
        ends = [e for part in np.split(nodes, cut + 1) for e in dict.fromkeys((part[0], part[-1]))]
        order += ends[::-1] if n % 2 else ends
    return order


def best_lawnmower(belief):
    """The cheaper of the two lane directions under the planner's own wind."""
    plans = [lawnmower(belief, along) for along in 'xy']
    return min(plans, key=lambda order: planned_cost(belief, order))


def planned_cost(belief, order):
    return _price(belief, *build(belief, order))


def _price(belief, path, speeds):
    if mission.TURN_COST:
        return _energy(belief, path, speeds) if len(path) > 1 else 0.0
    return flight.segment_cost(belief.model, path[:-1], path[1:])[0].sum()


# --- 2 and 3. greedy waypoints, nearest-neighbour tour ----------------------------------------------------------------

def progress(problem, chosen, todo):
    """For each site: how many sources in `todo` it brings one step closer to their 3 valid measurement points."""
    hears, far = problem.hears, problem.far
    gain = np.zeros(len(problem.sites))
    for k in todo:
        s = [i for i in chosen if hears[k, i]]
        if not s:
            gain += hears[k]
        elif not far[np.ix_(s, s)].any():
            gain += hears[k] & far[s].any(0)
        else:
            gain += problem.completing(k, chosen)
    gain[chosen] = 0
    if not gain.any():                                      # no single site helps: open a new triangle for one source
        h = np.flatnonzero(hears[todo[0]])
        gain[h[problem.T[np.ix_(h, h, h)].any((1, 2))]] = 1
        gain[chosen] = 0
    return gain


def greedy_set(problem, belief):
    """Repeat: go to the site with the most progress per unit of cost from the current position."""
    chosen, at, todo = [], belief.air.launch, list(problem.targets)
    while todo:
        new = int(np.argmax(progress(problem, chosen, todo) / np.maximum(belief.cost[at, problem.sites], 1e-9)))
        chosen.append(new)
        at = problem.sites[new]
        todo = [k for k in todo if not problem.solved(k, chosen)]
    return chosen


def nearest_neighbour(cost):
    """Visiting order of stops 1..n-1 from stop 0, always to the cheapest next stop."""
    left, tour = set(range(1, len(cost))), [0]
    while left:
        tour.append(min(left, key=lambda j: cost[tour[-1], j]))
        left.remove(tour[-1])
    return tour[1:]


def greedy(problem, belief):
    sites = problem.sites[greedy_set(problem, belief)]
    stops = np.r_[belief.air.launch, sites]
    return [stops[j] for j in nearest_neighbour(belief.cost[np.ix_(stops, stops)])]


# --- 4. integer program for the waypoints, best tour -------------------------------------------------------------------

def smallest_cover(problem, belief, rng):
    """Fewest sites that make every target localisable. Returns (sites, proven optimal).

    The spread rule does not fit a plain set cover, so it enters as cuts. Solve; for each source still not localisable,
    grow the chosen sites that hear it into a largest possible set that still fails; every valid answer must contain a
    site outside that set. Add that as a constraint and solve again. When nothing fails, the answer is optimal."""
    if not len(problem.targets):
        return [], True
    n = len(problem.sites)
    launch = belief.air.launch
    trip = belief.cost[launch, problem.sites] + belief.cost[problem.sites, launch]
    weight = 1 + NEAR_LAUNCH * trip / max(trip.max(), 1e-9)
    rows = [problem.hears[k].astype(float) for k in problem.targets]
    least = [3.0] * len(rows)
    proven = True
    while rows:
        res = milp(weight, integrality=np.ones(n), bounds=Bounds(0, 1),
                   constraints=LinearConstraint(np.array(rows), lb=np.array(least)),
                   options=dict(time_limit=MILP_SECONDS, mip_rel_gap=1e-3))
        if res.x is None:
            return greedy_set(problem, belief), False
        proven &= res.status == 0
        chosen = np.flatnonzero(res.x > 0.5)
        failed = [k for k in problem.targets if not problem.solved(k, chosen)]
        if not failed:
            return list(chosen), proven
        for k in failed:
            for _ in range(CUTS_PER_ROUND):
                rows.append(_cut(problem, k, chosen, rng))
                least.append(1.0)
    return [], True


def _cut(problem, k, chosen, rng):
    """Sites that hear source k and lie outside one maximal failing set that contains the chosen sites."""
    inside = [i for i in chosen if problem.hears[k, i]]
    allowed = problem.hears[k] & ~problem.completing(k, inside)
    allowed[inside] = False
    while allowed.any():
        new = rng.choice(np.flatnonzero(allowed))
        allowed[new] = False
        if inside:
            allowed &= ~problem.T[new][inside].any(0)
        inside.append(new)
    row = problem.hears[k].astype(float)
    row[inside] = 0
    return row


def tour_cost(cost, tour):
    t = np.r_[0, tour, 0].astype(int)
    return cost[t[:-1], t[1:]].sum()


def exact_tour(cost):
    """Held-Karp dynamic programme: the cheapest round trip from stop 0 through all others (costs may be asymmetric)."""
    n = len(cost) - 1
    if n < 1:
        return []
    c = cost[1:, 1:]
    best = np.full((1 << n, n), np.inf)                     # best[visited set, last stop]
    came = np.zeros((1 << n, n), int)
    best[1 << np.arange(n), np.arange(n)] = cost[0, 1:]
    sets = np.arange(1 << n)
    for size in range(2, n + 1):
        group = sets[np.bitwise_count(sets) == size]
        for last in range(n):
            s = group[(group >> last) & 1 == 1]
            via = best[s ^ (1 << last)] + c[:, last]
            came[s, last] = via.argmin(1)
            best[s, last] = via.min(1)
    s = (1 << n) - 1
    last = int(np.argmin(best[s] + cost[1:, 0]))
    tour = []
    while s:
        tour.append(last + 1)
        s, last = s ^ (1 << last), int(came[s, last])
    return tour[::-1]


def improved_tour(cost, tour):
    """2-opt (reverse a stretch) and Or-opt (move a stretch of 1 to 3 stops), from a given tour. Never gets worse."""
    value, better = tour_cost(cost, tour), True
    while better:
        better = False
        n = len(tour)
        moves = [tour[:i] + tour[i:j][::-1] + tour[j:] for i in range(n) for j in range(i + 2, n + 1)]
        for size in (1, 2, 3):
            for i in range(n - size + 1):
                rest, part = tour[:i] + tour[i + size:], tour[i:i + size]
                moves += [rest[:j] + part + rest[j:] for j in range(len(rest) + 1) if j != i]
        if not moves:
            break
        t = np.array(moves)
        values = cost[0, t[:, 0]] + cost[t[:, :-1], t[:, 1:]].sum(1) + cost[t[:, -1], 0]
        if values.min() < value - 1e-9:
            tour, value, better = moves[int(values.argmin())], values.min(), True
    return tour


def best_tour(cost):
    """Best order of stops 1..n-1; the stops must already come in a sensible order (the start of the local search)."""
    n = len(cost) - 1
    return exact_tour(cost) if n <= EXACT_TOUR_MAX else improved_tour(cost, list(range(1, n + 1)))


def ordered(problem, belief, chosen):
    """Best order of the chosen sites, and its cost under the planner's own wind."""
    if not chosen:
        return [], 0.0
    stops = np.r_[belief.air.launch, problem.sites[chosen]]
    cost = belief.cost[np.ix_(stops, stops)]
    tour = best_tour(cost)
    return [chosen[j - 1] for j in tour], tour_cost(cost, tour)


def cover_tour(problem, belief):
    """Planner 4. Returns (order, proven): proven = no smaller NUMBER of waypoints on this grid localises every target,
    when only what is heard at the waypoints counts. It says nothing about the energy."""
    cover, proven = smallest_cover(problem, belief, np.random.default_rng(0))
    stops = np.r_[belief.air.launch, problem.sites[cover]].astype(int)
    start = [cover[j - 1] for j in nearest_neighbour(belief.cost[np.ix_(stops, stops)])]
    return problem.sites[ordered(problem, belief, start)[0]], proven


# --- 5. search on energy ----------------------------------------------------------------------------------------------

def detours(problem, belief, tour):
    """added[p, i] = extra cost of visiting site i between stops p and p + 1 of the round trip."""
    sites, cost = problem.sites, belief.cost
    stops = np.r_[belief.air.launch, sites[tour], belief.air.launch].astype(int)
    return cost[np.ix_(stops[:-1], sites)] + cost[np.ix_(sites, stops[1:])].T - cost[stops[:-1], stops[1:]][:, None]


def rebuild(problem, belief, tour, rng):
    """Insert sites into the tour until every target is localisable: most progress per joule of detour first."""
    tour = list(tour)
    todo = [k for k in problem.targets if not problem.solved(k, tour)]
    while todo:
        added = detours(problem, belief, tour)
        rate = progress(problem, tour, todo) / (added.min(0) + FREE_STOP_M * belief.per_metre)
        new = int(np.argmax(rate * rng.uniform(1 - SEARCH_NOISE, 1 + SEARCH_NOISE, len(rate))))
        tour.insert(int(added[:, new].argmin()), new)
        todo = [k for k in todo if not problem.solved(k, tour)]
    return tour


def polish(problem, belief, tour):
    """Remove or swap one waypoint at a time while the round trip gets cheaper and every target stays localisable."""
    tour, value = ordered(problem, belief, tour)
    while tour:
        options = []
        for out in tour:
            rest = [i for i in tour if i != out]
            base = _round_trip(problem, belief, rest)
            broken = [k for k in problem.targets if problem.hears[k, out] and not problem.solved(k, rest)]
            if not broken:
                options.append((base, rest))
                continue
            added = detours(problem, belief, rest)
            added[:, ~np.all([problem.completing(k, rest) for k in broken], axis=0)] = np.inf
            at, new = np.unravel_index(np.argmin(added), added.shape)
            options.append((base + added[at, new], rest[:at] + [int(new)] + rest[at:]))
        estimate, candidate = min(options, key=lambda o: o[0])
        if estimate >= value - 1e-6:
            break
        tour, value = ordered(problem, belief, candidate)
    return tour, value


def _round_trip(problem, belief, tour):
    stops = np.r_[belief.air.launch, problem.sites[tour], belief.air.launch].astype(int)
    return belief.cost[stops[:-1], stops[1:]].sum()


def trim(problem, belief, order):
    """Drop stops the flight does not need, because the drone also listens between stops. Tries every stop once, the
    largest saving first, and keeps the rest if that is cheaper and the path still localises every target.
    Returns (order, cost); order holds node indices, and the cost is infinite if the path misses a target."""
    order = [int(node) for node in order]
    path, speeds = build(belief, order)
    value = _price(belief, path, speeds) if heard_on_the_way(problem, path) else np.inf

    def saving(node):
        p = order.index(node)
        before, after = ([belief.air.launch] + order)[p], (order + [belief.air.launch])[p + 1]
        return belief.cost[before, node] + belief.cost[node, after] - belief.cost[before, after]
    left = set(order)
    while left:
        node = max(sorted(left), key=saving)
        left.remove(node)
        rest = [other for other in order if other != node]
        path, speeds = build(belief, rest)
        cost = _price(belief, path, speeds)
        if cost < value and heard_on_the_way(problem, path):
            order, value = rest, cost
    return order, value


def heard_on_the_way(problem, path):
    """True if a flight along the path localises every target, counting what is heard between the stops too."""
    points, heard = mission.listen(path, problem.heard_map[problem.targets])
    return all(problem.enough(points[row]) for row in heard)


def energy_search(problem, belief, start, trimming=True):
    """Planner 5. Start from the waypoints `start` (node indices in order). Each round removes a random stretch
    of the tour, rebuilds it by joules and polishes it; the cheapest plan seen is kept. It never ends above its start, if
    that localises every target.
    Rebuilding and polishing count what is heard at the stops and price a turn roughly. The resulting plans are compared
    by their full flight, after dropping the stops that listening on the way makes needless (unless trimming is off)."""
    known = {}

    def finished(plan):
        key = tuple(plan[0])
        if key not in known:
            order = problem.sites[plan[0]]
            known[key] = trim(problem, belief, order) if trimming else (order, planned_cost(belief, order))
        return known[key]
    rng = np.random.default_rng(0)
    site_of = {int(node): i for i, node in enumerate(problem.sites)}
    now = polish(problem, belief, rebuild(problem, belief, [site_of[int(node)] for node in start], rng))
    best = min(finished(now), trim(problem, belief, start) if trimming else finished(now), key=lambda plan: plan[1])
    for _ in range(SEARCH_ROUNDS if len(problem.targets) else 0):
        tour, n = now[0], len(now[0])
        first, size = rng.integers(n), rng.integers(2, max(3, n // 2) + 1)
        kept = [site for p, site in enumerate(tour) if (p - first) % n >= size]
        new = polish(problem, belief, rebuild(problem, belief, kept, rng))
        if finished(new)[1] <= finished(now)[1] + 1e-9:
            now = new
            best = min(best, finished(now), key=lambda plan: plan[1])
    return np.array(best[0], int)
