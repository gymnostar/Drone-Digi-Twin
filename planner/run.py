"""Run the planner ladder on the radio group's test tiles, and write results/summary.json and results/ladder.png.

    .venv/bin/python planner/run.py               # all 135 test tiles at 15 and 30 m (about an hour, 4 processes)
    .venv/bin/python planner/run.py --tiles 5     # pilot
    .venv/bin/python planner/run.py --split ood   # the held-out city types
    .venv/bin/python planner/run.py --steady      # turns and stops cost nothing
    .venv/bin/python planner/run.py --plot        # only redraw the figure (example tile recomputed)
    .venv/bin/python planner/run.py --cases DIR --part 2/5      # one of 5 machines: every 5th tile, results to DIR
    .venv/bin/python planner/run.py --cases DIR                 # afterwards: compute what is missing in DIR, then finish

Only the full run writes to results/; any other run saves nothing unless --out is given. With --cases every finished case
is kept as one file, and an interrupted run continues where it stopped.
It needs torch, scikit-image and numba, Henry's wind files in wind/data/wind (see README.md), and downloads the tiles (about
125 MB) and the network's weights to planner/data/. `--wind log_law --radio stand_in` needs neither torch nor wind files.

Two scenarios, both with all 24 candidate sources: `main` is a 1 mW transmitter (heard down to -84 dB), `easy` a 100 mW
one (-104 dB). The radio maps come from the radio group's neural network; --radio stand_in takes the simple rule that
agrees best with the ray-traced maps at each limit. --heard-db runs one scenario of your own instead. The planners know
the true wind unless --plan-wind log_law says that they only have a forecast, or --plan-wind network that they have Henry's
wind network (weights: see README.md). The CFD wind has one direction; the uniform wind takes the four directions in turn.
Flights slow down for turns and stops (constants in mission.py).
Radio check: only the 3 ray-traced stations. The strongest planner plans once on the ray-traced maps and once on each
stand-in and on --radio; all flights are scored on the ray-traced maps.
"""
import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache, partial
from pathlib import Path

import numpy as np

import fields
import mission
import planners
import tiles
try:
    import policy
except ImportError:                                                      # no torch or numba: only the classical planners
    policy = None

OUT = Path(__file__).resolve().parent / 'results'
LADDER = {
    'lawnmower': 'Lawnmower, lanes along x, wind-blind',
    'lawnmower_best': 'Lawnmower, better direction, wind-aware',
    'greedy_blind': 'Greedy, wind-blind',
    'greedy_wind': 'Greedy, wind-aware',
    'greedy_dropped': 'Greedy, unneeded stops dropped',
    'fewest_stops': 'Fewest waypoints (integer program)',
    'fewest_dropped': 'Fewest waypoints, unneeded dropped',
    'search_blind': 'Energy search, wind-blind',
    'energy_search': 'Energy search, wind-aware',
    'policy_one': 'Neural network, one route',
    'policy': 'Neural network, best of 32 routes',
}
REFERENCE = 'energy_search'
MARGIN = mission.AIRSPEED_MARGIN
SCENARIOS = {'main': (mission.HEARD_DB, 'line_of_sight'), 'easy': (-104.0, 'shadow_loss')}     # heard from (dB), radio map


def set_flight(turn_cost, wind_speed=fields.U_REF, plan_wind=None):
    """Settings that hold for a whole run; also called in every worker process."""
    mission.TURN_COST, fields.U_REF = turn_cost, wind_speed
    extra = max(0.0, wind_speed - mission.STRONG_WIND) if plan_wind == 'network' else 0.0     # its error grows with the wind
    mission.AIRSPEED_MARGIN = MARGIN + mission.EXTRA_MARGIN * extra


def plan_all(air, hears, wind):
    """Plans of the whole ladder: {name: (belief, order, seconds, extra)}. The planners know `wind`."""
    start = time.perf_counter()
    blind = planners.Belief(air)
    aware = planners.Belief(air, wind)
    shared = (time.perf_counter() - start) / 2
    problem = planners.Problem(air, hears, aware.reachable)              # same sites and targets for every planner but the lawnmowers
    out = {}

    def add(name, belief, make):
        t = time.perf_counter()
        order, extra = make()
        out[name] = (belief, order, shared + time.perf_counter() - t, extra)

    add('lawnmower', blind, lambda: (planners.lawnmower(blind, 'x'), {}))
    add('lawnmower_best', aware, lambda: (planners.best_lawnmower(aware), {}))
    add('greedy_blind', blind, lambda: (planners.greedy(problem, blind), {}))
    add('greedy_wind', aware, lambda: (planners.greedy(problem, aware), {}))

    def cover():
        order, proven = planners.cover_tour(problem, aware)
        return order, dict(proven_fewest=bool(proven))
    add('fewest_stops', aware, cover)
    add('search_blind', blind, lambda: (planners.energy_search(problem, blind, planners.cover_tour(problem, blind)[0]), {}))
    add('energy_search', aware, lambda: (planners.energy_search(problem, aware, out['search_blind'][1]), {}))
    belief, order, seconds, extra = out['energy_search']                 # it starts from the wind-blind plan
    out['energy_search'] = (belief, order, seconds + out['search_blind'][2] - shared, extra)
    return problem, out


@lru_cache(maxsize=1)
def network():
    policy.torch.set_num_threads(1)                                      # one process per core already
    return policy.load()


def plan_learned(air, hears, wind, sources):
    """Plans of the neural network, in the form of plan_all."""
    model, out = network(), {}
    for name, routes in (('policy_one', 1), ('policy', policy.ROUTES)):
        start = time.perf_counter()
        belief = planners.Belief(air, wind)
        order = policy.plan(model, belief, hears, sources, routes)
        out[name] = (belief, order, time.perf_counter() - start, {})
    return out


def agreement(mask, truth, legal):
    """How a stand-in 'heard' mask compares with the ray-traced one, over legal cells (cell counts)."""
    a, b = mask[:, legal], truth[:, legal]
    return dict(cells=int(a.size), same=int((a == b).sum()), standin=int(a.sum()), traced=int(b.sum()),
                both=int((a & b).sum()))


def make_wind(name, prefix, tile, altitude, direction):
    extra = dict(prefix=prefix) if name == 'cfd' else {}
    return fields.WindMap(fields.WINDS[name](tile, altitude, direction, u_ref=fields.U_REF, **extra))


def scene(job, wind_name, plan_name, prefix):
    """The tile, its airspace, where each source is heard, the true wind and the wind the planners know."""
    _, (limit, radio), name, altitude, direction = job
    tile = tiles.load(name)
    wind, known = (make_wind(n, prefix, tile, altitude, direction) for n in (wind_name, plan_name))
    return tile, mission.Airspace(tile, altitude), mission.heard(fields.RADIOS[radio](tile, altitude)[1], limit), wind, known


def flown(plans, hears, wind, targets):
    """The score of every plan."""
    out = {}
    for key, (belief, order, seconds, extra) in plans.items():
        result = mission.score(*planners.build(belief, order), hears, wind)
        complete = bool(result.pop('ok')[targets].all())
        out[key] = dict(result, complete=complete, stops=len(order), plan_s=seconds, **extra)
    return out


def case(job, wind_name, plan_name, prefix, split='test'):
    """Everything about one tile at one altitude in one scenario; None if no source can be localised there."""
    scenario, (limit, radio), name, altitude, direction = job
    tile, air, hears, wind, known = scene(job, wind_name, plan_name, prefix)
    problem, plans = plan_all(air, hears, known)
    if not len(problem.targets):
        return None
    x, y = tiles.cell(air.xyz[:, 0]), tiles.cell(air.xyz[:, 1])
    possible = sum(mission.localisable(air.xyz[h, :2]) for h in hears[:, y, x])
    row = dict(scenario=scenario, tile=name, altitude=altitude, direction=direction, legal=float(air.legal.mean()), sources=len(hears),
               possible=int(possible), targets=len(problem.targets),
               legal_cells_without_wind=int((air.legal & wind.missing).sum()), planners=flown(plans, hears, wind, problem.targets))

    # radio check on the 3 ray-traced stations
    stations, traced = fields.ray_traced(tile, altitude, split)
    traced = mission.heard(traced, limit)
    kinds = dict.fromkeys([*fields.STAND_INS, radio])
    believed = {k: mission.heard(fields.RADIOS[k](tile, altitude, stations)[1], limit) for k in kinds}
    row['radio'] = {k: agreement(g, traced, air.legal) for k, g in believed.items()}
    row['radio']['flights'] = {}
    belief = planners.Belief(air, known)
    for key, g in dict(traced=traced, **believed).items():
        p = planners.Problem(air, g, belief.reachable)
        order = planners.energy_search(p, belief, planners.cover_tour(p, belief)[0])
        row['radio']['flights'][key] = dict(mission.score(*planners.build(belief, order), traced, wind)) if len(order) else None
    return row


def with_network(row, job, split=None, **options):
    """`row` with the flights of the neural network, if it has none yet and the network can run here."""
    if not row or not policy or not policy.WEIGHTS.exists() or 'policy' in row['planners']:
        return row
    tile, air, hears, wind, known = scene(job, **options)
    plans = plan_learned(air, hears, known, tile.sources)
    targets = planners.Problem(air, hears, plans['policy'][0].reachable).targets
    return dict(row, planners=row['planners'] | flown(plans, hears, wind, targets))


def kept_case(job, folder, rules, **options):
    """case() with the network's flights. With `folder`, what is missing in the case's file there is computed and saved."""
    if folder is None:
        return with_network(case(job, **options), job, **options)
    scenario, _, name, altitude, direction = job
    file = folder / f'{scenario}_{name}_{altitude:g}m_{direction}.json'
    saved = json.loads(file.read_text()) if file.exists() else dict(settings=rules, row=case(job, **options))
    if saved['settings'] != rules:
        raise SystemExit(f'{file} was computed with other settings. Use a new --cases folder.')
    row = with_network(saved['row'], job, **options)
    if row is not saved['row'] or not file.exists():
        part = file.with_suffix(f'.part{os.getpid()}')
        part.write_text(json.dumps(dict(settings=rules, row=row), default=lambda v: v.tolist()))
        os.replace(part, file)
        row = json.loads(file.read_text())['row']
    return row


def share(part, whole):
    return round(part / whole, 4) if whole else None


def spread(values):
    if not len(values):
        return None
    v = np.asarray(values, float)
    return dict(mean=round(float(v.mean()), 4), median=round(float(np.median(v)), 4),
                p10=round(float(np.percentile(v, 10)), 4), p90=round(float(np.percentile(v, 90)), 4))


def summarise(rows):
    """Per altitude: one entry per planner (energy ratios are paired per tile against REFERENCE) and the radio check."""
    out, ladder = {}, [key for key in LADDER if all(key in r['planners'] for r in rows)]
    for altitude in sorted({r['altitude'] for r in rows}):
        rs = [r for r in rows if r['altitude'] == altitude]
        table = {}
        for key in ladder:
            p = [r['planners'][key] for r in rs]
            ratio = [a['energy_J'] / r['planners'][REFERENCE]['energy_J'] for a, r in zip(p, rs)]
            table[key] = dict(
                localised_fraction=round(float(np.mean([a['localised'] / r['sources'] for a, r in zip(p, rs)])), 4),
                all_targets_localised=sum(a['complete'] for a in p),
                energy_ratio=spread(ratio), energy_J=spread([a['energy_J'] for a in p]),
                time_s=spread([a['time_s'] for a in p]), length_m=spread([a['length_m'] for a in p]),
                stops=spread([a['stops'] for a in p]), plan_s=spread([a['plan_s'] for a in p]),
                cheaper_than_reference=sum(q < 1 - 1e-9 for q in ratio),
                battery_ok=sum(a['battery_ok'] for a in p), flyable=sum(a['flyable'] for a in p),
                over_airspeed=sum(a['over_airspeed'] for a in p), lowest_soc=round(min(a['soc'] for a in p), 4))
        saving = {k: [1 - r['planners'][aware]['energy_J'] / r['planners'][blind]['energy_J'] for r in rs]
                  for k, blind, aware in (('greedy', 'greedy_blind', 'greedy_wind'), ('energy_search', 'search_blind', 'energy_search'))}
        radio = {}
        for kind in (k for k in fields.RADIOS if k in rs[0]['radio']):
            n = {k: sum(r['radio'][kind][k] for r in rs) for k in ('cells', 'same', 'standin', 'traced', 'both')}
            radio[kind] = dict(
                same=share(n['same'], n['cells']), heard_standin=share(n['standin'], n['cells']),
                heard_traced=share(n['traced'], n['cells']), standin_heard_is_right=share(n['both'], n['standin']),
                traced_heard_is_found=share(n['both'], n['traced']))
        flights = [r['radio']['flights'] for r in rs]                    # None = that map gave no plan at all
        for k in flights[0]:
            both = [f for f in flights if f[k] and f['traced']]
            radio[f'planned_on_{k}'] = dict(
                localised=sum(f[k]['localised'] for f in flights if f[k]), of=3 * len(flights), tiles_with_both_plans=len(both),
                energy_ratio_to_planned_on_traced=spread([f[k]['energy_J'] / f['traced']['energy_J'] for f in both]))
        out[f'{altitude:g} m'] = dict(
            tiles=len(rs), legal_fraction=spread([r['legal'] for r in rs]),
            sources=sum(r['sources'] for r in rs), possible_from_route_lattice=sum(r['possible'] for r in rs),
            targets=sum(r['targets'] for r in rs), planners=table,
            legal_cells_without_wind=sum(r['legal_cells_without_wind'] for r in rs),
            wind_aware_vs_wind_blind_saving={k: dict(spread(v), worse=sum(s < 0 for s in v)) for k, v in saving.items()},
            fewest_stops_proven=sum(r['planners']['fewest_stops']['proven_fewest'] for r in rs), radio_check=radio)
    return out


def settings(a, scenarios):
    names = dict(mission=['CLEARANCE', 'MIN_SPREAD', 'MIN_OFF_LINE', 'LISTEN_STEP', 'LAUNCH_CORNER', 'ROUTE_GRID', 'TURN_COST', 'ACCELERATION', 'CORNER_CUT',
                          'AIRSPEED_MARGIN'],
                 planners=['WAYPOINT_EVERY', 'LANE_EVERY', 'EXACT_TOUR_MAX', 'SEARCH_ROUNDS'], fields=['SHADOW_DB', 'U_REF', 'Z_REF', 'Z0'])
    modules = dict(mission=mission, planners=planners, fields=fields)
    rules = {n: getattr(modules[m], n) for m, ns in names.items() for n in ns}
    return dict(rules, split=a.split, dataset_revision=tiles.REVISION, scenarios={k: dict(heard_db=v[0], radio=v[1]) for k, v in scenarios.items()}, wind=a.wind, planned_wind=a.plan_wind, wind_prefix=a.prefix,
                note='line_of_sight, shadow_loss and log_law are stand-ins, not simulated maps')


def add_dropped_stops(summary, file):
    """Put the energy of drop_stops.py into the summary, if `file` exists and has the same settings."""
    dropped = json.loads(file.read_text()) if file.exists() else {}
    if dropped.get('settings') != summary['settings']:
        return
    best = {(c['tile'], c['altitude']): c[REFERENCE][0] for c in summary['cases'] if c['scenario'] == 'main'}
    for altitude, result in summary['results']['main'].items():
        cases = [c for c in dropped['cases'] if f"{c['altitude']:g} m" == altitude]
        for key in ('greedy_dropped', 'fewest_dropped'):
            result['planners'][key] = dict(energy_ratio=spread([c[key][0] / best[c['tile'], c['altitude']] for c in cases]))


def plot(summary, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ink, muted, grid = '#0b0b0b', '#52514e', '#e1e0d9'
    add_dropped_stops(summary, path.with_name('dropped_stops.json'))
    scenario = next(iter(summary['results']))
    results = summary['results'][scenario]
    altitudes = list(results)
    tone = dict(zip(altitudes, ('#2a78d6', '#eb6834', '#4a3aa7')))
    plt.rcParams.update({'font.size': 9, 'axes.edgecolor': muted, 'text.color': ink, 'axes.labelcolor': ink,
                         'xtick.color': muted, 'ytick.color': ink, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, (left, mid, right) = plt.subplots(1, 3, figsize=(14, 4.9), width_ratios=(1.15, 1.5, 1.45), layout='constrained')
    ladder = {key: label for key, label in LADDER.items() if key in results[altitudes[0]]['planners']}
    y = np.arange(len(ladder))[::-1]
    for k, h in enumerate(altitudes):
        table = results[h]['planners']
        dy = y + 0.16 * (len(altitudes) - 1 - 2 * k)
        cover = [100 * table[p].get('localised_fraction', np.nan) for p in ladder]
        left.plot(cover, dy, 'o', color=tone[h], ms=7, label=f'drone at {h}')
        for v, at in zip(cover, dy):
            if np.isnan(v):                                              # drop_stops.py only checks the targets
                continue
            left.annotate(f'{v:.1f}', (v, at), (-7, 0), textcoords='offset points', va='center', ha='right', color=muted, fontsize=8)
        ratio = [table[p]['energy_ratio'] for p in ladder]
        mid.hlines(dy, [r['p10'] for r in ratio], [r['p90'] for r in ratio], color=tone[h], lw=2, alpha=0.45)
        mid.plot([r['median'] for r in ratio], dy, 'o', color=tone[h], ms=7)
        for r, at in zip(ratio, dy):
            mid.annotate(f"{r['median']:.2f}", (r['p90'], at), (6, 0), textcoords='offset points', va='center', color=muted, fontsize=8)
    left.set(yticks=y, yticklabels=ladder.values(), xlim=(90, 100.4), xlabel='Sources localised, % of 24\n(mean; axis starts at 90)')
    left.legend(loc='upper center', bbox_to_anchor=(0.3, 1.13), ncols=2, frameon=False, handletextpad=0.2)
    mid.set(yticks=y, yticklabels=[], xlabel='Flight energy relative to the wind-aware energy search, same tile\n(dot: median, line: 10th to 90th percentile)')
    mid.axvline(1, color=muted, lw=0.8)
    for ax in (left, mid):
        ax.grid(axis='x', color=grid, lw=0.6)
        ax.set_axisbelow(True)
        ax.set_ylim(-0.5, len(ladder) - 0.5)
        ax.tick_params(length=0)

    altitude = float(altitudes[0].split()[0])
    tile = tiles.load(summary['example_tile'])
    air = mission.Airspace(tile, altitude)
    s = summary['settings']
    set_flight(s.get('TURN_COST', False), s.get('U_REF', fields.U_REF), s['planned_wind'])
    wind, known = (make_wind(n, s['wind_prefix'], tile, altitude, 0) for n in (s['wind'], s['planned_wind']))
    radio, limit = s['scenarios'][scenario]['radio'], s['scenarios'][scenario]['heard_db']
    hears = mission.heard(fields.RADIOS[radio](tile, altitude)[1], limit)
    _, plans = plan_all(air, hears, known)
    shade = np.where(tile.building, 0.72, np.where(air.legal, 1.0, 0.93))
    right.imshow(shade, cmap='gray', vmin=0, vmax=1, origin='lower', extent=(-64, 64, -64, 64))
    for key, colour, width, label in (('lawnmower', '#898781', 1.2, 'lawnmower'), ('greedy_blind', '#eda100', 1.8, 'greedy, wind-blind'),
                                      ('energy_search', '#4a3aa7', 2.4, 'energy search')):
        belief, order, *_ = plans[key]
        p, v = planners.build(belief, order)
        kilojoule = mission.score(p, v, hears, wind)['energy_J'] / 1000
        right.plot(p[:, 0], p[:, 1], color=colour, lw=width, label=f'{label}, {kilojoule:.1f} kJ', solid_joinstyle='round')
        if key == 'energy_search':
            stops = air.xyz[order]
            right.plot(stops[:, 0], stops[:, 1], 'o', color=colour, ms=6, mec='white', mew=1)
    right.plot(tile.sources[:, 0], tile.sources[:, 1], '^', color=ink, ms=4.5, mec='white', mew=0.6, label='candidate source')
    right.plot(*air.xyz[air.launch, :2], 's', color=ink, ms=8, mec='white', mew=1, label='launch and landing')
    right.annotate('', (-30, 69), (-56, 69), arrowprops=dict(arrowstyle='->', color=muted), annotation_clip=False)
    right.text(-27, 69, 'uniform stand-in wind' if s['wind'] == 'log_law' else 'CFD wind', va='center', color=muted)
    right.set(xlim=(-64, 64), ylim=(-64, 64), xticks=[-64, 0, 64], yticks=[-64, 0, 64], xlabel=f'{tile.name} at {altitude:g} m, x (m)')
    right.legend(loc='upper left', bbox_to_anchor=(1.0, 1.0), frameon=False, fontsize=8)
    fig.savefig(path, dpi=160)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--tiles', type=int, help='only the first N tiles, taken evenly over the split')
    ap.add_argument('--split', choices=('test', 'ood', 'val'), default='test', help='ood = the city types held out of training')
    ap.add_argument('--altitudes', type=float, nargs='+', default=list(mission.ALTITUDES))
    ap.add_argument('--heard-db', type=float, help='weakest path gain that is heard, dB (one scenario of your own)')
    ap.add_argument('--radio', choices=[*fields.RADIOS, 'stand_in'], default='network',
                    help='radio map to plan and score with (stand_in: the one that suits each scenario best)')
    ap.add_argument('--wind', choices=fields.WINDS, default='cfd', help='the wind the drone flies in')
    ap.add_argument('--plan-wind', choices=fields.WINDS, help='the wind the planners know (default: same as --wind)')
    ap.add_argument('--wind-speed', type=float, default=fields.U_REF, help='m/s at 60 m')
    ap.add_argument('--prefix', default='dev_', help='file prefix of the CFD wind set')
    ap.add_argument('--steady', action='store_true', help='turns and stops cost nothing')
    ap.add_argument('--jobs', type=int, default=4)
    ap.add_argument('--out', type=Path)
    ap.add_argument('--plot', action='store_true')
    ap.add_argument('--cases', type=Path, help='folder that keeps one file per finished case')
    ap.add_argument('--part', help='I/N: only every Nth tile, starting with the Ith; needs --cases')
    a = ap.parse_args()
    if a.part and not a.cases:
        ap.error('--part needs --cases')
    a.plan_wind = a.plan_wind or a.wind
    set_flight(not a.steady, a.wind_speed, a.plan_wind)
    stand_in = a.radio == 'stand_in'
    scenarios = {k: (limit, radio if stand_in else a.radio) for k, (limit, radio) in SCENARIOS.items()}
    if a.heard_db is not None:
        scenarios = {'custom': (a.heard_db, 'line_of_sight' if stand_in else a.radio)}
    published = all(getattr(a, k) == ap.get_default(k) for k in ('split', 'altitudes', 'heard_db', 'radio', 'wind', 'prefix', 'tiles', 'steady', 'wind_speed'))
    published = published and a.plan_wind == a.wind
    out = a.out or (OUT if a.plot or published else None)               # any other run must not replace the published results
    if a.plot:
        plot(json.loads((out / 'summary.json').read_text()), out / 'ladder.png')
        return

    names = tiles.names(a.split)
    unsettled = []
    if 'cfd' in (a.wind, a.plan_wind):                                   # only part of the tiles has been simulated
        every, names = names, [n for n in names if fields.cfd_file(n, 0, prefix=a.prefix).exists()]
        if not names:
            raise SystemExit(f'No CFD wind for the {a.split} tiles: expected files like {fields.cfd_file(every[0], 0, prefix=a.prefix)}')
        print(f'CFD wind found for {len(names)} of {len(every)} {a.split} tiles')
        if out == OUT and len(names) < len(every):
            raise SystemExit('The published results need the wind of every tile. Add --out to run on part of them.')
        unsettled = [n for n in names if not fields.settled(n, 0, prefix=a.prefix)]
        print(f'Left out, because their wind had not settled: {unsettled}')
        names = [n for n in names if n not in unsettled]
    if a.tiles:
        names = [names[i] for i in np.linspace(0, len(names) - 1, a.tiles).round().astype(int)]
    # Henry's development wind set has one direction only, so CFD runs use direction 0 everywhere
    jobs = [(s, rule, n, h, 0 if 'cfd' in (a.wind, a.plan_wind) else i % 4) 
            for s, rule in scenarios.items() for h in a.altitudes for i, n in enumerate(names)]
    if a.part:
        i, n = map(int, a.part.split('/'))
        jobs = [job for job in jobs if names.index(job[2]) % n == i - 1]
    if a.cases:
        a.cases.mkdir(parents=True, exist_ok=True)
    rules = json.loads(json.dumps(settings(a, scenarios)))
    start = time.time()
    with ProcessPoolExecutor(a.jobs, initializer=set_flight, initargs=(not a.steady, a.wind_speed, a.plan_wind)) as pool:
        rows = [r for r in pool.map(partial(kept_case, folder=a.cases, rules=rules, wind_name=a.wind, plan_name=a.plan_wind,
                                            prefix=a.prefix, split=a.split), jobs) if r]
    print(f'{len(rows)} cases in {time.time() - start:.0f} s')
    if a.part:
        return
    summary = dict(settings=rules, left_out_wind_not_settled=unsettled,
                   skipped_without_targets=len(jobs) - len(rows), example_tile=names[0], results={s: summarise([r for r in rows if r['scenario'] == s]) for s in scenarios},
                   cases=[dict(scenario=r['scenario'], tile=r['tile'], altitude=r['altitude'], direction=r['direction'], targets=r['targets'],
                               possible=r['possible'],
                               **{k: [round(p['energy_J']), p['localised'], p['stops']] for k, p in r['planners'].items()})
                          for r in rows])
    for s, h, res in [(s, h, res) for s, per in summary['results'].items() for h, res in per.items()]:
        print(f"\n{s}, {h}: {res['tiles']} tiles, {res['targets']} of {res['sources']} sources are targets")
        for key, p in res['planners'].items():
            e = p['energy_ratio']
            print(f"  {key:15s} localised {p['localised_fraction']:.3f}  energy x{e['median']:.2f} ({e['p10']:.2f}-{e['p90']:.2f})"
                  f"  {p['energy_J']['median'] / 1000:5.1f} kJ  {p['time_s']['median']:4.0f} s  {p['stops']['median']:3.0f} stops"
                  f"  planned in {p['plan_s']['median']:.2f} s  over airspeed {p['over_airspeed']}")
        print('  radio', json.dumps(res['radio_check']))
        print('  wind-aware vs wind-blind saving', res['wind_aware_vs_wind_blind_saving'])
    if out:
        out.mkdir(parents=True, exist_ok=True)
        head, body = {k: v for k, v in summary.items() if k != 'cases'}, summary['cases']
        text = json.dumps(head, indent=1)[:-2] + ',\n "cases": [\n  ' + ',\n  '.join(json.dumps(c) for c in body) + '\n ]\n}\n'
        (out / 'summary.json').write_text(text)
        plot(summary, out / 'ladder.png')


if __name__ == '__main__':
    main()
