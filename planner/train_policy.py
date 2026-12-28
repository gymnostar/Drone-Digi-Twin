"""Train planner 6 (policy.py) on the tiles that are in neither the test split nor the held-out city types.

    .venv/bin/python planner/train_policy.py teach     # routes of the energy search on the training tiles
    .venv/bin/python planner/train_policy.py imitate   # learn to copy them
    .venv/bin/python planner/train_policy.py improve   # reinforcement learning: lower the energy by trial and error

Needs what run.py needs, plus numba. Radio maps that are not in planner/data/network yet are predicted first, which takes
several seconds per tile and altitude. Routes and the weights of each stage go to planner/data/policy/.

Training also starts from the other three corners, mirrors the map, changes the hearing limit and drops sources.
`improve` draws several routes per city, then as many that redraw the best one from a random point. It makes those more
likely that need less energy than the others of their lot (REINFORCE; the mean of the others is the baseline), and also
imitates the best route of each city after dropping its needless stops. The energy is the full flight with turns in the simulated wind.
"""
import argparse
import json
import multiprocessing as mp
import multiprocessing.connection
import time
from copy import copy
from types import SimpleNamespace

import numpy as np
import torch
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

import fields
import mission
import planners
import policy
import tiles

FOLDER = tiles.DATA / 'policy'
CORNERS = [(-1, -1), (1, -1), (-1, 1), (1, 1)]     # launch corners; training mirrors the map so that it looks like the first
VALIDATION = range(120, 135)     # tile numbers used to choose settings and the best weights
TEACHER_ROUNDS = 30              # rounds of the energy search per training route; two launch corners per tile and altitude
LIMITS_DB = (-84.0, -84.0, -81.0, -87.0)           # hearing limits drawn in training (mission.HEARD_DB is -84)
FULL_CITY = 0.5                  # share of the training flights that must find every source, not a random part
FAST = torch.autocast('cpu', torch.bfloat16)      # half precision, about twice as fast on recent processors
MEMORY = 0.99                    # weights are averaged over about the last 100 steps
CHUNK = 256                      # decisions per pass through the network
MAX_LEGS = 6000                   # legs kept in memory per tile and altitude


def training_names():
    """Tiles with simulated wind outside the evaluation sets: (training, validation)."""
    test = set(tiles.names('test'))
    names = sorted(p.name[4:-7] for p in fields.CFD_DIR.glob('dev_*_r0.npz'))
    names = [n for n in names if n not in test and n[:-5] in ('blocks', 'grid', 'downtown')]
    held = [n for n in names if int(n[-4:]) in VALIDATION]
    return [n for n in names if n not in held], held


# --- worker processes: they hold the cities and fly ---------------------------------------------------------------------

class Worker:
    def __init__(self):
        self.places, self.flights = {}, []

    def place(self, name, altitude):
        """Radio map of a tile and one City per launch corner."""
        if (name, altitude) not in self.places:
            tile = tiles.load(name)
            air = mission.Airspace(tile, altitude)
            belief = planners.Belief(air, fields.WindMap(fields.cfd(tile, altitude, 0, prefix='dev_')))
            gain = fields.network(tile, altitude)[1].astype(np.float16)
            cities, legs = [], {}
            for corner in CORNERS:
                b = copy(belief)
                b.air = copy(air)
                b.air.launch = int(np.argmin(np.hypot(*(air.xyz[:, :2] - np.multiply(corner, tiles.EDGE)).T)))
                b.reachable = np.isfinite(b.cost[b.air.launch]) & np.isfinite(b.cost[:, b.air.launch])
                cities.append(policy.City(b, mission.heard(gain), tile.sources))
                cities[-1].legs = legs                           # node numbers are the same for every corner
            self.places[name, altitude] = gain, cities
        return self.places[name, altitude]

    def slim(self, name, altitude):
        """Free what a flight does not need; hundreds of cities stay in memory."""
        _, cities = self.places[name, altitude]
        before, shortest = (getattr(cities[0].belief, k).astype(np.int16) for k in ('before', 'shortest'))
        for c in cities:
            c.belief.cost, c.belief.before, c.belief.shortest = None, before, shortest
        cities[0].belief.legs.clear()                            # City.legs keeps the better one of each pair
        if len(cities[0].legs) > MAX_LEGS:
            cities[0].legs.clear()

    def teach(self, name, altitude, corner, rounds):
        """A route of the energy search: (stops as sites of the City, energy)."""
        planners.SEARCH_ROUNDS = rounds
        if (name, altitude) not in self.places:
            self.places.clear()                                  # unlike flights, the search needs the full cost table
        gain, cities = self.place(name, altitude)
        city = cities[corner]
        problem = planners.Problem(city.belief.air, mission.heard(gain), city.belief.reachable)
        blind = planners.Belief(city.belief.air) if rounds > TEACHER_ROUNDS else city.belief
        order = planners.cover_tour(problem, blind)[0]
        if blind is not city.belief:                             # as in run.py
            order = planners.energy_search(problem, blind, order)
        order = planners.energy_search(problem, city.belief, order)
        energy = planners.planned_cost(city.belief, order)
        site_of = {int(n): i for i, n in enumerate(city.nodes)}
        return [site_of[int(n)] for n in order], energy

    def start(self, jobs, routes):
        """Begin `routes` flights per job (name, altitude, corner, limit, subset of the sources)."""
        self.flights, seen = [], []
        for name, altitude, corner, limit, subset in jobs:
            gain, cities = self.place(name, altitude)
            self.slim(name, altitude)
            city = copy(cities[corner])
            city.listen(mission.heard(gain, limit), subset)
            seen.append(SimpleNamespace(**{k: getattr(city, k) for k in ('nodes', 'xy', 'cost', 'wind', 'sources', 'site_heard')}))
            self.flights += [policy.Flight(city) for _ in range(routes)]
        return seen, self.views()

    def again(self, routes, seed):
        """Start over from the best flight of each city, cut at a random point, as policy.plan does."""
        rng, old, self.flights = np.random.default_rng(seed), self.flights, []
        self.best = [min(old[k:k + routes], key=policy.Flight.energy) for k in range(0, len(old), routes)]
        for best in self.best:
            start = policy.reroute(best, rng)
            self.flights += [start.twin() for _ in range(routes)]
        return self.views()

    def views(self):
        return [None if f.done else f.view() for f in self.flights]

    def step(self, sites):
        for f, s in zip(self.flights, sites):
            if s >= 0:
                f.step(s)
        return self.views()

    def energies(self):
        return [f.energy() for f in self.flights]

    def champions(self, routes):
        """The cheapest flight of each city, without the stops it does not need: [(city, view, site)] of every stop."""
        out = []
        for k in range(0, len(self.flights), routes):
            best = min([self.best[k // routes], *self.flights[k:k + routes]], key=policy.Flight.energy)
            energy, log = best.energy(), None
            for site in [None, *best.order]:                     # None = the flight as it was
                f, moves = policy.Flight(best.city), []
                for s in best.order:
                    if s != site and not f.done:
                        view = f.view()
                        if view['allowed'][s]:               # a route flown backwards may hold stops that no longer help
                            moves.append((k // routes, view, s))
                        f.step(s)
                if f.done and (site is None or f.energy() < energy):
                    best, energy, log = f, f.energy(), moves
            out += log
        return out

    def replay(self, jobs, orders):
        """Fly given routes. Returns the cities, and (city, view, chosen site) of every stop that still helped."""
        seen, _ = self.start(jobs, 1)
        out = []
        for k, (f, order) in enumerate(zip(self.flights, orders)):
            for site in order:
                if f.done:
                    break
                v = f.view()
                if v['allowed'][site]:
                    out.append((k, v, site))
                    f.step(site)
        return seen, out


def _serve(pipe):
    torch.set_num_threads(1)
    worker = Worker()
    while True:
        name, args = pipe.recv()
        pipe.send(getattr(worker, name)(*args))


class Pool:
    """Worker processes that keep their cities; a tile always goes to the same one."""

    def __init__(self, n):
        self.pipes = []
        for _ in range(n):
            ours, theirs = mp.Pipe()
            mp.Process(target=_serve, args=(theirs,), daemon=True).start()
            self.pipes.append(ours)

    def ask(self, name, args):
        """Call one method in every worker, each with its own arguments."""
        for pipe, a in zip(self.pipes, args):
            pipe.send((name, a))
        return [pipe.recv() for pipe in self.pipes]

    def share(self, jobs):
        """The jobs of each worker."""
        return [[j for j in jobs if int(j[0][-4:]) % len(self.pipes) == w] for w in range(len(self.pipes))]


# --- training -----------------------------------------------------------------------------------------------------------

def turns(jobs, rng=None):
    """Mirror each map so that the launch lies where it does in a mission; with rng also swap x and y at random."""
    out = np.array([np.diag(np.negative(CORNERS[j[2]])) for j in jobs], float)
    if rng is not None:
        swap = rng.random(len(out)) < 0.5
        out[swap] = out[swap] @ [[0, 1], [1, 0]]
    return out


def fly(pool, model, jobs, routes, rng=None, again=False):
    """Let the network fly `routes` flights per job: random ones with rng, else the most likely one. With `again`, as
    many more follow that redraw the best one from a random point. Returns the city tensors, every decision (city, view,
    site, flight), the energies (jobs, routes; then the same for the second lot) and the jobs in the same order."""
    mine = pool.share(jobs)
    jobs = [j for part in mine for j in part]
    cut = np.cumsum([len(part) * routes for part in mine])[:-1]
    started = pool.ask('start', [(part, routes) for part in mine])
    c = policy.city_tensors([city for cities, _ in started for city in cities], turns(jobs, rng))
    log, energy = [], []
    with torch.no_grad(), FAST:
        memory = model.look(c)
        for lot in range(1 + again):
            views = pool.ask('again', [(routes, int(rng.integers(1 << 30)))] * len(mine)) if lot else [vs for _, vs in started]
            views = [v for vs in views for v in vs]
            while flying := [f for f, v in enumerate(views) if v]:
                step = np.full(len(views), -1)
                flying.sort(key=lambda f: views[f]['allowed'].sum())                # flights of one size waste no padding
                for a in range(0, len(flying), CHUNK):
                    part = flying[a:a + CHUNK]
                    now = [views[f] for f in part]
                    score = model(c, memory, torch.tensor(part) // routes, policy.view_tensors(now, c['cost'].shape[1]))
                    step[part] = score.argmax(1) if rng is None else torch.multinomial(score.softmax(1), 1)[:, 0]
                    log += [(f // routes, v, step[f], f + lot * len(views)) for f, v in zip(part, now)]
                views = [v for vs in pool.ask('step', [(s,) for s in np.split(step, cut)]) for v in vs]
            energy.append(np.concatenate(pool.ask('energies', [()] * len(mine))).reshape(-1, routes))
    return c, log, np.concatenate(energy), jobs


def learn(model, optimiser, c, log, weight):
    """One step on the loss: minus the sum of weight x log-probability of each decision, where weight belongs to the
    flight. Returns the mean entropy of the decisions."""
    optimiser.zero_grad()
    with FAST:
        memory = model.look(c)
    leaf = [x.detach().requires_grad_() for x in memory]
    entropy = 0.0
    log = sorted(log, key=lambda d: d[1]['allowed'].sum())
    for a in range(0, len(log), CHUNK):
        which, views, site, by = zip(*log[a:a + CHUNK])
        with FAST:
            score = model(c, leaf, torch.tensor(which), policy.view_tensors(views, c['cost'].shape[1]))
        logp = score.log_softmax(1)
        chosen = logp.gather(1, torch.tensor(site)[:, None])[:, 0]
        (-(chosen * weight[list(by)]).sum()).backward()
        entropy -= torch.nan_to_num(logp.exp() * logp, neginf=0).sum().item()
    torch.autograd.backward(memory, [x.grad for x in leaf])
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimiser.step()
    return entropy / len(log)


def validate(pool, model, teacher):
    """Mean energy on the validation tiles relative to the energy search: of the most likely route and of the best of 16."""
    jobs = [(n, h, 0, mission.HEARD_DB, -1) for n, h, corner, *_ in teacher if corner == 0]
    best = {(n, h): e for n, h, corner, _, e in teacher if corner == 0}
    out = []
    for routes, rng in ((1, None), (16, np.random.default_rng(0))):
        _, _, energy, done = fly(pool, model, jobs, routes, rng)
        out.append(float(np.mean(energy.min(1) / [best[j[:2]] for j in done])))
    return out


def teach(pool, jobs, file):
    """Fill `file` with [name, altitude, corner, sites, energy] for every job; a second call carries on."""
    done = [json.loads(line) for line in file.read_text().splitlines()] if file.exists() else []
    have = {tuple(d[:3]) for d in done}
    todo = pool.share([j for j in jobs if j[:3] not in have])
    with open(file, 'a') as f:
        waiting = {}
        for pipe, part in zip(pool.pipes, todo):
            part.reverse()
            if part:
                pipe.send(('teach', waiting.setdefault(pipe, part.pop())))
        while waiting:
            for pipe in mp.connection.wait(list(waiting)):
                (sites, energy), job, part = pipe.recv(), waiting.pop(pipe), todo[pool.pipes.index(pipe)]
                f.write(json.dumps([*job[:3], sites, energy]) + '\n')
                f.flush()
                if part:
                    pipe.send(('teach', waiting.setdefault(pipe, part.pop())))


def read(file):
    return [json.loads(line) for line in file.read_text().splitlines()]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('stage', choices=('teach', 'imitate', 'improve'))
    ap.add_argument('--jobs', type=int, default=4)
    ap.add_argument('--steps', type=int, help='gradient steps')
    ap.add_argument('--rate', type=float, help='learning rate')
    ap.add_argument('--cities', type=int, default=48, help='cities per step')
    ap.add_argument('--routes', type=int, default=16, help='routes per city and step (improve)')
    ap.add_argument('--copy', type=float, default=0.3, help='weight of imitating the best route of each city (improve)')
    ap.add_argument('--start', help='weights to start from (default: the stage before)')
    a = ap.parse_args()
    FOLDER.mkdir(parents=True, exist_ok=True)
    train, held = training_names()
    pool, rng = Pool(a.jobs), np.random.default_rng(int(time.time()))
    lessons, exam = FOLDER / 'teacher.jsonl', FOLDER / 'validation.jsonl'
    if a.stage == 'teach':
        teach(pool, [(n, h, 0, 100) for n in held for h in mission.ALTITUDES], exam)
        teach(pool, [(n, h, corner, TEACHER_ROUNDS) for n in train for h in mission.ALTITUDES for corner in (0, 1 + int(n[-4:]) % 3)], lessons)
        return

    exam = read(exam)
    model = policy.Policy()
    if a.stage == 'improve' or a.start:
        model.load_state_dict(torch.load(a.start or FOLDER / 'imitate.pt', weights_only=True))
    steps = a.steps or (3000 if a.stage == 'imitate' else 6000)
    optimiser = torch.optim.AdamW(model.parameters(), a.rate or (1e-3 if a.stage == 'imitate' else 2e-4), weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimiser, lambda k: min(1, (k + 1) / 50) * (1 - 0.95 * k / steps))
    smooth = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(MEMORY))         # tested and saved instead of the model
    lessons = read(lessons) if a.stage == 'imitate' else None
    best, begin = np.inf, time.time()
    for k in range(steps):
        if a.stage == 'imitate':
            pick = [lessons[i] for i in rng.choice(len(lessons), a.cities, replace=False)]
            mine = pool.share([(n, h, corner, mission.HEARD_DB, -1, sites) for n, h, corner, sites, _ in pick])
            back = pool.ask('replay', [([j[:5] for j in part], [j[5] for j in part]) for part in mine])
            first = np.cumsum([0] + [len(part) for part in mine])
            log = [(first[w] + i, v, s, 0) for w, (_, moves) in enumerate(back) for i, v, s in moves]
            c = policy.city_tensors([city for cities, _ in back for city in cities], turns([j for part in mine for j in part], rng))
            entropy = learn(model, optimiser, c, log, torch.tensor([1 / len(log)]))
            note = ''
        else:
            jobs = []
            for i in rng.choice(len(train), a.cities, replace=False):
                subset = -1 if rng.random() < FULL_CITY else int(rng.integers(1, 1 << 24) | rng.integers(1, 1 << 24))
                jobs.append((train[i], float(rng.choice(mission.ALTITUDES)), int(rng.integers(4)), float(rng.choice(LIMITS_DB)), subset))
            c, log, energy, _ = fly(pool, model, jobs, a.routes, rng, again=True)
            mean = energy.mean(1, keepdims=True)
            better = (mean - energy) * a.routes / (a.routes - 1) / np.maximum(mean, 1)       # against the other routes
            better = better.ravel() / (better.std() + 1e-6)
            first = np.cumsum([0] + [len(part) for part in pool.share(jobs)])
            champions = [(first[w] + i, v, s, len(better)) for w, moves in enumerate(pool.ask('champions', [(a.routes,)] * a.jobs))
                         for i, v, s in moves]
            weight = np.r_[better / len(log), a.copy / len(champions)]
            entropy = learn(model, optimiser, c, log + champions, torch.tensor(weight, dtype=torch.float32))
            note = f', best of {a.routes} / mean {np.mean(energy.min(1) / np.maximum(mean[:, 0], 1)):.3f}'
        schedule.step()
        smooth.update_parameters(model)
        if (k + 1) % 50 == 0:
            one, many = validate(pool, smooth.module, exam)
            if many < best:
                best = many
                torch.save(smooth.module.state_dict(), FOLDER / f'{a.stage}.pt')
            print(f'{k + 1} steps, {(time.time() - begin) / 60:.1f} min: energy x{one:.4f}, best of 16 x{many:.4f} of the energy search,'
                  f' entropy {entropy:.2f}{note}', flush=True)


if __name__ == '__main__':
    main()
