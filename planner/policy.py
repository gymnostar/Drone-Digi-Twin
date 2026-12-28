"""Planner 6: a neural network that builds the route stop by stop, trained by train_policy.py.

At every step it sees, for each site, what flying there costs in the wind and which sources that would help, and picks the
next site. The route ends as soon as every target is localisable, also from measurements made in flight and on the way
home. All costs come from planners.py and mission.py. plan() draws several routes, trims the best ones as the energy
search does, and keeps the cheapest.
"""
from copy import copy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from numba import njit
from torch import nn
from torch.nn import functional as F

import flight
import mission
import planners
import tiles

WEIGHTS = Path(__file__).resolve().parent / 'results/policy.pt'
ROUTES = 32                      # routes drawn per plan; the second half redraws the best of the first
PRICED = 4                       # the cheapest of them by Flight.energy go through planners.trim
UNIT_M = 100.0                   # costs enter the network as multiples of this many metres of typical flight
MAX_POINTS = 1000
ON_THE_WAY = np.linspace(0, 1, 7)[1:-1, None, None]    # where along a straight leg the network checks what is heard
GRID_M = mission.ROUTE_GRID * planners.WAYPOINT_EVERY   # m between sites
GRID = tiles.AXIS[1::GRID_M]                            # site positions along x and y
HEADS = 4


# --- the mission as a game --------------------------------------------------------------------------------------------
# A set of sources is an integer: bit k stands for source k.

@njit(cache=True)
def _far(a, b):
    return (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 >= mission.MIN_SPREAD ** 2 - 1e-6


@njit(cache=True)
def _triangle(a, b, c):
    """The rule of mission.triples for one triangle."""
    if not (_far(a, b) and _far(b, c) and _far(a, c)):
        return False
    longest = max((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2, (b[0] - c[0]) ** 2 + (b[1] - c[1]) ** 2,
                  (a[0] - c[0]) ** 2 + (a[1] - c[1]) ** 2)
    return abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])) >= mission.MIN_OFF_LINE * np.sqrt(longest)


@njit(cache=True)
def _hear(new, new_heard, points, heard, n, todo, paired, second, third, grid, grid_heard):
    """Add measurements to the first n of `points`. second[g] and third[g] collect the sources for which grid point g
    would be a valid 2nd or 3rd point. Returns n, the sources still to do and those with two points far enough apart."""
    for p, h in zip(new, new_heard):
        h &= todo
        if not h:
            continue
        for q in range(n):
            pair = h & heard[q] & todo
            if not pair or not _far(p, points[q]):
                continue
            paired |= pair
            for r in range(q):
                if pair & heard[r] and _triangle(p, points[q], points[r]):
                    todo &= ~(pair & heard[r])
                    pair &= todo
            for g in range(len(grid)):
                if pair & grid_heard[g] & ~third[g] and _triangle(p, points[q], grid[g]):
                    third[g] |= pair & grid_heard[g]
        for g in range(len(grid)):
            if h & grid_heard[g] & ~second[g] and _far(p, grid[g]):
                second[g] |= h & grid_heard[g]
        if n < len(points):
            points[n], heard[n] = p, h
            n += 1
    return n, todo, paired


@njit(cache=True)
def _possible(sites, heard, todo):
    """The sources of `todo` that some 3 of the sites localise."""
    left = todo
    for a in range(len(sites)):
        for b in range(a):
            if left & heard[a] & heard[b] and _far(sites[a], sites[b]):
                for c in range(b):
                    if left & heard[a] & heard[b] & heard[c] and _triangle(sites[a], sites[b], sites[c]):
                        left &= ~(heard[a] & heard[b] & heard[c])
    return todo & ~left


class City:
    """One tile at one altitude: everything that stays the same during a flight. Node 0 is the launch point, the others
    are the sites of planners.Problem."""

    def __init__(self, belief, heard_map, sources):
        air = belief.air
        self.belief, self.sources = belief, sources
        site = (air.ij % planners.WAYPOINT_EVERY == 0).all(1) & belief.reachable
        site[air.launch] = False
        self.nodes = np.r_[air.launch, np.flatnonzero(site)]
        self.xy = air.xyz[self.nodes, :2]
        self.site_grid = air.ij[self.nodes] // planners.WAYPOINT_EVERY @ (len(GRID), 1)
        self.grid = np.stack(np.meshgrid(GRID, GRID), -1).reshape(-1, 2)
        self.cost = (belief.cost[np.ix_(self.nodes, self.nodes)] / (belief.per_metre * UNIT_M)).astype(np.float32)
        self.wind = np.zeros(2) if belief.wind is None else belief.wind.field[..., :2].mean((0, 1))
        self.legs = {}
        self.listen(heard_map)

    def listen(self, heard_map, subset=-1):
        """Set where each source is heard; only the sources in `subset` count."""
        self.heard = (heard_map * (1 << np.arange(len(heard_map)))[:, None, None]).sum(0)
        self.site_heard, self.grid_heard = self.heard_at(self.xy), self.heard_at(self.grid)
        self.targets = _possible(self.xy, self.site_heard, (1 << len(heard_map)) - 1 & subset)

    def heard_at(self, points):
        return self.heard[tiles.cell(points[..., 1]), tiles.cell(points[..., 0])]

    def on_the_way(self, a, b, third):
        """Sources that become localisable on the straight lines from a to b (positions), roughly."""
        points = a + ON_THE_WAY * (b - a)
        column, row = np.clip(np.rint((points - GRID[0]) / GRID_M).astype(int), 0, len(GRID) - 1).transpose(2, 0, 1)
        return np.bitwise_or.reduce(third[row * len(GRID) + column] & self.heard_at(points))

    def leg(self, a, b):
        """Flight from node a to node b by the shortest way: (path, speeds, measurement points). With turn costs, bends
        that use the wind rarely pay, and trying both ways as planners.build does takes five times as long."""
        a, b = int(self.nodes[a]), int(self.nodes[b])
        if (a, b) not in self.legs:
            path = self.belief.leg(a, b, straight=mission.TURN_COST and self.belief.wind is not None)
            self.legs[a, b] = path, flight.plan_speeds(self.belief.model, path), mission.listen(path, self.heard[None])[0]
        return self.legs[a, b]

    def price(self, legs):
        """Energy of flying `legs` one after the other in the wind the planner believes in, at the best top speed."""
        path = np.concatenate([legs[0][0], *(leg[0][1:] for leg in legs[1:])])
        speeds = np.concatenate([leg[1] for leg in legs])
        return min(planners._energy(self.belief, path, np.minimum(speeds, top)) for top in planners.TOP_SPEEDS)


class Flight:
    """One flight in a city, from the launch until every target is localisable."""

    def __init__(self, city):
        self.city, self.order, m = city, [], len(city.nodes)
        self.points, self.heard, self.n = np.empty((MAX_POINTS, 2)), np.empty(MAX_POINTS, int), 0
        self.second, self.third = np.zeros(len(city.grid), int), np.zeros(len(city.grid), int)
        self.todo, self.paired = city.targets, 0
        self.fresh = np.arange(m) > 0                        # sites not visited yet
        self.heading, self.cost = np.zeros(2), None          # cost = energy(), once it has been asked for
        self._hear(city.xy[:1])
        self.done = not self.todo

    def _hear(self, points):
        c = self.city
        self.n, self.todo, self.paired = _hear(points, c.heard_at(points), self.points, self.heard, self.n, self.todo,
                                               self.paired, self.second, self.third, c.grid, c.grid_heard)

    @property
    def at(self):
        return self.order[-1] if self.order else 0

    def step(self, site):
        path, _, points = self.city.leg(self.at, site)
        self._hear(points)
        last = path[-1, :2] - path[-2, :2]
        self.heading = last / np.linalg.norm(last)
        self.order.append(int(site))
        self.fresh[site] = False
        self.done = not self.todo or self._done_on_the_way_home()

    def twin(self):
        out = copy(self)
        for name in ('order', 'points', 'heard', 'second', 'third', 'fresh'):
            setattr(out, name, getattr(self, name).copy())
        return out

    def _done_on_the_way_home(self):
        points = self.city.leg(self.at, 0)[2]
        if self.todo & ~np.bitwise_or.reduce(self.city.heard_at(points)):
            return False
        end = self.twin()
        end._hear(points)
        return not end.todo

    def view(self):
        """What changes during the flight, as sets of sources per site: helps = the site brings them one point closer,
        completes = it makes them localisable, way and home = so does the way there or from there straight home.
        allowed = the sites the drone may fly to next."""
        c = self.city
        useful = c.site_heard & self.todo
        seen = np.bitwise_or.reduce(self.heard[:self.n])
        second, third = self.second[c.site_grid], self.third[c.site_grid]
        completes = useful & third
        helps = useful & ~seen | useful & second & ~self.paired | completes
        allowed = self.fresh & (useful != 0)                 # even if the site itself does not help, flying there may
        way = completes | c.on_the_way(c.xy[self.at], c.xy, self.third) & self.todo
        home = way | c.on_the_way(c.xy, c.xy[0], self.third) & self.todo
        return dict(at=self.at, heading=self.heading, todo=self.todo, seen=int(seen), paired=self.paired, helps=helps,
                    completes=completes, way=way, home=home, allowed=allowed)

    def energy(self):
        if self.cost is None:
            stops = [0, *self.order, 0]
            self.cost = self.city.price([self.city.leg(a, b) for a, b in zip(stops[:-1], stops[1:])]) if self.order else 0.0
        return self.cost


# --- the network ------------------------------------------------------------------------------------------------------

def city_tensors(cities, turns=None):
    """What the network sees of each city, padded to one size. turns = a 2 x 2 matrix per city that mirrors the map;
    training uses it to bring every launch corner to the same place and to get more variety."""
    m = max(len(c.nodes) for c in cities)
    turns = np.tile(np.eye(2), (len(cities), 1, 1)) if turns is None else turns
    out = {k: [] for k in ('site', 'source', 'cost', 'xy', 'heard', 'real')}
    for c, turn in zip(cities, turns):
        n = len(c.nodes)
        xy, pad = c.xy @ turn / tiles.EDGE, (0, m - n)
        site = np.column_stack([xy, c.cost[0], c.cost[:, 0], np.arange(n) == 0, np.tile(c.wind @ turn / 10, (n, 1))])
        out['site'].append(np.pad(site, (pad, (0, 0))))
        out['source'].append(np.column_stack([c.sources[:, :2] @ turn / tiles.EDGE, c.sources[:, 2] / 10]))
        out['cost'].append(np.pad(c.cost, (pad, pad)))
        out['xy'].append(np.pad(xy, (pad, (0, 0))))
        out['heard'].append(np.pad(c.site_heard, pad))
        out['real'].append(np.arange(m) < n)
    kind = {'heard': torch.int64, 'real': torch.bool}
    return {k: torch.as_tensor(np.array(v), dtype=kind.get(k, torch.float32)) for k, v in (out | {'turn': turns}).items()}


def view_tensors(views, m):
    """The views of several flights, padded to m nodes."""
    def stack(k):
        return torch.as_tensor(np.array([np.pad(v[k], (0, m - len(v[k]))) for v in views]))
    out = {k: stack(k) for k in ('helps', 'completes', 'way', 'home', 'allowed')}
    out['heading'] = torch.as_tensor(np.array([v['heading'] for v in views]), dtype=torch.float32)
    return out | {k: torch.tensor([v[k] for v in views]) for k in ('at', 'todo', 'seen', 'paired')}


def _bits(x, n):
    return (x[..., None] >> torch.arange(n) & 1).float()


def _mlp(n_in, width, n_out):
    return nn.Sequential(nn.LayerNorm(n_in), nn.Linear(n_in, width), nn.GELU(), nn.Linear(width, n_out))


class _Exchange(nn.Module):
    """Sites tell sources and sources tell sites, over one or more kinds of links (0/1 matrices sites x sources)."""

    def __init__(self, d, kinds):
        super().__init__()
        self.up = nn.ModuleList(nn.Linear(d, d) for _ in range(kinds))
        self.down = nn.ModuleList(nn.Linear(d, d) for _ in range(kinds))
        self.source, self.site = _mlp(d, 2 * d, d), _mlp(d, 2 * d, d)

    def forward(self, site, source, links):
        for f, a in zip(self.up, links):
            source = source + a.transpose(1, 2) @ f(site) / a.sum(1).clamp(min=1)[..., None]
        source = source + self.source(source)
        for f, a in zip(self.down, links):
            site = site + a @ f(source) / a.shape[2] ** 0.5
        return site + self.site(site), source


class _SiteAttention(nn.Module):
    """Attention between the sites that knows the flight cost between them."""

    def __init__(self, d):
        super().__init__()
        self.norm, self.qkv, self.out = nn.LayerNorm(d), nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.bias = nn.Sequential(nn.Linear(2, 16), nn.GELU(), nn.Linear(16, HEADS))

    def forward(self, x, cost, real):
        b, m, d = x.shape
        q, k, v = self.qkv(self.norm(x)).view(b, m, 3, HEADS, d // HEADS).permute(2, 0, 3, 1, 4)
        bias = self.bias(torch.stack([cost, cost.transpose(1, 2)], -1)).permute(0, 3, 1, 2)
        bias = bias.masked_fill(~real[:, None, None], -1e9)
        return x + self.out(F.scaled_dot_product_attention(q, k, v, bias).transpose(1, 2).reshape(b, m, d))


class Policy(nn.Module):
    def __init__(self, d=64, layers=3, rounds=2):
        super().__init__()
        self.site_in, self.source_in = nn.Linear(8, d), nn.Linear(4, d)
        self.attention = nn.ModuleList(_SiteAttention(d) for _ in range(layers))
        self.exchange = nn.ModuleList(_Exchange(d, 1) for _ in range(layers))
        self.site_now, self.source_now = _mlp(11, d, d), _mlp(5, d, d)
        self.rounds = nn.ModuleList(_Exchange(d, 5) for _ in range(rounds))
        self.pick = _mlp(2 * d, d, 1)

    def look(self, c):
        """Once per city: what the network remembers of every site and source."""
        heard = _bits(c['heard'], c['source'].shape[1])
        site = self.site_in(torch.cat([c['site'], heard.mean(2, keepdim=True)], -1))
        source = self.source_in(torch.cat([c['source'], heard.mean(1)[..., None]], -1))
        for attention, exchange in zip(self.attention, self.exchange):
            site, source = exchange(attention(site, c['cost'], c['real']), source, [heard])
        return site, source

    def forward(self, c, memory, which, v):
        """Scores (flights, sites) for the next stop. which = the city of each flight, v = view_tensors of the flights."""
        n = int(v['allowed'].sum(1).max())
        s = v['allowed'].float().topk(n, 1).indices          # only sites that may be chosen enter the computation
        e = torch.arange(len(s))[:, None]
        w, at = which[:, None], v['at'][:, None]
        allowed, sources = v['allowed'][e, s], c['source'].shape[1]
        go, back = c['cost'][w, at, s], c['cost'][w, s, 0]
        offset = c['xy'][w, s] - c['xy'][w, at]
        heading = v['heading'][:, None] @ c['turn'][which]
        straight = (offset * heading).sum(-1) / offset.norm(dim=-1).clamp(min=1e-3)
        helps, completes, way, home = (_bits(v[k][e, s], sources) for k in ('helps', 'completes', 'way', 'home'))
        todo, seen, paired = (_bits(v[k], sources) for k in ('todo', 'seen', 'paired'))
        left = todo.sum(1, keepdim=True) - home.sum(2)
        now = torch.stack([go, back, go + back - c['cost'][which, v['at'], 0][:, None], *offset.unbind(-1), straight,
                           helps.mean(2), completes.mean(2), helps.sum(2) / (1 + 10 * go), way.mean(2),
                           left / sources], -1)
        nearest = torch.where(helps > 0, go[..., None], 9.0).amin(1)
        site = memory[0][w, s] + self.site_now(now)
        source = memory[1][which] + self.source_now(torch.stack([todo, seen, paired, helps.mean(1), nearest], -1))
        links = [helps, completes, way, home, _bits(c['heard'][w, s], sources) * todo[:, None]]
        for exchange in self.rounds:
            site, source = exchange(site, source, links)
        whole = (source * todo[..., None]).sum(1) / todo.sum(1, keepdim=True).clamp(min=1)
        score = self.pick(torch.cat([site, whole[:, None].expand_as(site)], -1))[..., 0]
        return torch.full(v['allowed'].shape, -torch.inf).scatter(1, s, score.float().masked_fill(~allowed, -torch.inf))


# --- planner 6 --------------------------------------------------------------------------------------------------------

def load(path=WEIGHTS):
    model = Policy()
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    return model.eval()


@torch.no_grad()
def finish(model, city, flights, generator, surest=False):
    """Let the network complete the flights at random; with `surest` the first one takes the most likely stops."""
    c = city_tensors([city])
    memory = model.look(c)
    while flying := [f for f in flights if not f.done]:
        v = view_tensors([f.view() for f in flying], len(city.nodes))
        p = model(c, memory, torch.zeros(len(flying), dtype=int), v).softmax(1)
        site = torch.multinomial(p, 1, generator=generator)[:, 0]
        if surest and flying[0] is flights[0]:
            site[0] = p[0].argmax()
        for f, s in zip(flying, site.tolist()):
            f.step(s)
    return flights


def reroute(flight, rng):
    """The first part of a flight, of random length, flown in either direction."""
    order = flight.order[::rng.choice([-1, 1])]
    start = Flight(flight.city)
    for site in order[:rng.integers(len(order))]:
        if not start.done:
            start.step(site)
    return start


def plan(model, belief, heard_map, sources, routes=ROUTES):
    """Stops (node indices in order) of the cheapest route found. The first half of the routes are drawn from scratch, the
    others redraw the best of those from a random point on. With routes = 1 it is the most likely route."""
    city = City(belief, heard_map, sources)
    targets = [k for k in range(len(heard_map)) if city.targets >> k & 1]
    problem = SimpleNamespace(heard_map=heard_map, targets=targets, enough=mission.localisable)
    generator, rng = torch.Generator().manual_seed(0), np.random.default_rng(0)
    flights = finish(model, city, [Flight(city) for _ in range(routes - routes // 2)], generator, surest=True)
    best = sorted(flights, key=Flight.energy)[:PRICED]
    flights += finish(model, city, [reroute(best[k % len(best)], rng) for k in range(routes // 2)], generator)
    plans = []
    different = {tuple(f.order): f for f in flights[::-1]}.values()
    for f in sorted(different, key=lambda f: (f is not flights[0], f.energy())):   # never worse than the most likely route
        order, energy = planners.trim(problem, belief, city.nodes[np.array(f.order, int)])
        if np.isfinite(energy):                              # else build() flew a leg another way and heard less on it
            plans.append((order, energy))
        if len(plans) == PRICED:
            break
    if not plans:
        return planners.greedy(planners.Problem(belief.air, heard_map, belief.reachable), belief)
    return np.array(min(plans, key=lambda plan: plan[1])[0], int)
