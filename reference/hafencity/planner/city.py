"""Pre-registered comparison of energy-aware route planners through Hamburg HafenCity (protocol.json).

    .venv/bin/python reference/hafencity/planner/city.py [--workers 8] [--pairs 40] [--out reference/hafencity/planner/results/city]

Every planner searches the same airspace graph (airspace.py) for the exact optimum of its own cost (flight.py), then
shortcuts the path and re-chooses its segment speeds under its own wind model. Each flight is then flown through the
TRUE wind (the finest CFD lookup) and scored: propulsion energy, flight time, airspeed feasibility, battery reserve.
Planners only use what an operator has before take-off: a forecast reference speed and direction, and (P4, P5) the
precomputed CFD lookup for that direction scaled to the forecast speed. P6 sees the truth and is an upper bound.

Each flight is scored twice: the pre-registered execution model (a sample needing airspeed > V_AIR_MAX makes the
flight infeasible) and amendment 1 (columns a1_*: the autopilot saturates at V_AIR_MAX on the same track; see
flight.saturated_speed). Savings are reported vs P1 (pre-registered baseline) and vs P2 (forecast-aware operator).

Writes comparison.csv (one row per case x planner), summary.json, ladder.png, pareto.png (secondary) and paths.png.
Truth is chosen automatically: ms-m3 once reference/hafencity/lookup/ms-m3/D*.npz exists, else ms-m2.

--atlas PREFIX (protocol amendment_2_atlas): every direction of one CFD atlas (reference/hafencity/lookup/PREFIX), used as
both P5's map and the truth (P4 is not run, P6 = P5 under a perfect forecast). Adds climate-weighted savings, the
per-direction table and directions.png; results default to reference/hafencity/planner/results/atlas.
"""
import os

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(_v, '1')

import argparse
import copy
import csv
import dataclasses
import importlib.util
import json
import multiprocessing as mp
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(ROOT / 'planner')]          # energy, battery and flight are shared with the tile planner
import battery  # noqa: E402
import energy  # noqa: E402
import flight  # noqa: E402
from airspace import Airspace  # noqa: E402

HAFENCITY = HERE.parent
LOOKUPS = HAFENCITY / 'lookup'
HEIGHTS = LOOKUPS / 'height2m.npy'           # city-frame building heights, 2 m cells (see load_heights)
PLANNERS = ['P0', 'P1', 'P2', 'P3', 'P4', 'P5', 'P6', 'P7']
PLAN_WIND = {'P3': 'station', 'P4': 'ms-m1', 'P5': 'ms-m2'}         # P6 uses the truth lookup
DRONES = {'ZENG2019': energy.ZENG2019, 'AIRSIM_GENERIC_QUAD': energy.AIRSIM_GENERIC_QUAD}
PACKS = {'ZENG2019': battery.PACK_6S_5000, 'AIRSIM_GENERIC_QUAD': battery.Pack(n_series=3, capacity_Ah=3.0)}
HEADLINE = dict(drone='ZENG2019', drag=1.0)
G = {}                                                                 # shared with forked workers


def load_heights():
    """Building heights in the city frame (geometry.load_heights), cached next to the wind maps; rebuilding needs the
    extracted PALM static driver (reference/hafencity/data/extracted)."""
    if not HEIGHTS.exists():
        sys.path.insert(0, str(HAFENCITY / 'scripts'))
        import geometry
        np.save(HEIGHTS, geometry.load_heights())
    return np.load(HEIGHTS)


def load_lookup_module():
    spec = importlib.util.spec_from_file_location('hafencity_lookup', HAFENCITY / 'lookup.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def truth_name():
    """The finest exported CFD lookup: ms-m3 once it exists, else ms-m2 (atlas mode: the atlas)."""
    if 'atlas' in G:
        return G['atlas']
    return 'ms-m3' if any((LOOKUPS / 'ms-m3').glob('D*.npz')) else 'ms-m2'


def drone_variant(name, drag):
    d = DRONES[name]
    return dataclasses.replace(d, d0=d.d0 * drag)


def still_air_speed(drone, lam=0.0):
    """Ground speed that minimises (P + lambda) / v in still level air; at lambda 0 this is energy.max_range_speed."""
    if lam == 0:
        return energy.max_range_speed(drone)
    v = np.linspace(0.05, flight.V_AIR_MAX, 8000)
    return float(v[np.argmin((energy.power_level(v, drone) + lam) / v)])


def configure(protocol, atlas):
    """Atlas mode (protocol amendment_2_atlas): P5 plans on the atlas, which is also the truth; P4 has no second mesh."""
    global PLANNERS
    if not atlas:
        return protocol
    G['atlas'] = atlas
    PLAN_WIND.pop('P4')
    PLAN_WIND['P5'] = atlas
    PLANNERS = list(protocol['amendment_2_atlas']['planners'])
    p = copy.deepcopy(protocol)
    p['conditions'].update(protocol['amendment_2_atlas']['conditions'])
    return p


def neighbour(directions, from_deg, k):
    d = sorted(directions)
    return d[(d.index(from_deg) + k) % len(d)]


# ---------------------------------------------------------------------------------------------------------------
# setup: winds, graph, pairs
# ---------------------------------------------------------------------------------------------------------------
def setup(protocol, n_pairs):
    lk = load_lookup_module()
    truth = truth_name()
    winds = {'station': lk.StationWind()}
    for name in sorted({w for w in PLAN_WIND.values() if w != 'station'} | {truth}):
        winds[name] = lk.CityWind.load(LOOKUPS / name)
    cfd = [w for k, w in winds.items() if k != 'station']
    directions = sorted(set.intersection(*[set(w.directions) for w in cfd]))

    def valid(p):
        ok = np.ones(len(p), bool)
        for w in cfd:
            for d in directions:
                ok &= w.velocity(p, 1.0, d)[1] == 0
        return ok

    t = time.time()
    air = Airspace(load_heights(), valid)
    graph_s = time.time() - t
    t = time.time()
    unit = {}                                                          # wind at u_ref = 1 (all models are linear)
    for name, w in winds.items():
        for d in directions:
            unit[name, d] = (w.velocity(air.xyz, 1.0, d)[0], w.velocity(air.mid, 1.0, d)[0])
    wind_s = time.time() - t
    pairs, sites = draw_pairs(air, protocol)
    G.update(air=air, winds=winds, unit=unit, truth=truth, directions=directions, pairs=pairs[:n_pairs],
             sites=sites, graph_s=graph_s, wind_s=wind_s)


def draw_pairs(air, protocol):
    p = protocol['pairs']
    sites = air.candidate_sites()
    kinds = {k: [s for s in sites if s['kind'] == k] for k in ('ground', 'roof')}
    rng = np.random.default_rng(protocol['seed'])
    lo, hi = p['straight_line_distance_m']
    pairs = []
    while len(pairs) < p['n']:
        ends = []
        for _ in range(2):
            group = kinds['ground' if rng.random() < 0.5 else 'roof']
            ends.append(group[int(rng.integers(len(group)))])
        a, b = ends
        dist = float(np.hypot(a['x'] - b['x'], a['y'] - b['y']))
        if a['node'] != b['node'] and lo <= dist <= hi:
            pairs.append(dict(index=len(pairs), origin=a, destination=b, distance_m=dist))
    return pairs, sites


# ---------------------------------------------------------------------------------------------------------------
# routing jobs (one edge-cost build, then one exact search per lambda and origin)
# ---------------------------------------------------------------------------------------------------------------
def make_jobs(protocol):
    c = protocol['conditions']
    lams = tuple(float(x) for x in c['lambdas_W'])
    jobs = [dict(planner='P0', wind=None, kind='length', lams=(0.0,))]
    for drone in c['drones']:
        for drag in c['drag_factors']:
            base = dict(drone=drone, drag=float(drag))
            jobs.append(dict(base, planner='P1', wind=None, lams=lams, u=0.0, f=1.0, de=0, from_deg=0.0))
            for fd in G['directions']:
                for u in c['u_ref_m_s']:
                    for planner in PLAN_WIND:
                        for f in c['forecast_speed_factors']:
                            ls = lams if (planner in c['lambda_planners'] and f == 1.0) else (0.0,)
                            jobs.append(dict(base, planner=planner, wind=PLAN_WIND[planner], lams=ls, u=float(u),
                                             f=float(f), de=0, from_deg=fd))
                        if len(G['directions']) > 1:
                            for de in c['direction_error_sectors']:
                                jobs.append(dict(base, planner=planner, wind=PLAN_WIND[planner], lams=(0.0,),
                                                 u=float(u), f=1.0, de=int(de), from_deg=fd))
                    if G['truth'] != PLAN_WIND['P5']:
                        jobs.append(dict(base, planner='P6', wind=G['truth'], lams=(0.0,), u=float(u), f=1.0, de=0,
                                         from_deg=fd))
    return jobs


def planner_model(job, lam):
    if job.get('kind') == 'length':
        return flight.Model(None, 0.0, 0.0, energy.ZENG2019, kind='length', fixed_speed=0.0)
    drone = drone_variant(job['drone'], job['drag'])
    plan_deg = neighbour(G['directions'], job['from_deg'], job['de']) if job['de'] else job['from_deg']
    wind = G['winds'][job['wind']] if job['wind'] else None
    fixed = still_air_speed(drone, lam) if job['planner'] == 'P1' else None
    return flight.Model(wind, job['u'] * job['f'], plan_deg, drone, lam, fixed_speed=fixed)


def route_job(job):
    air, pairs = G['air'], G['pairs']
    t = time.time()
    if job.get('kind') == 'length':
        costs = {0.0: air.length}
    else:
        m = planner_model(job, 0.0)
        if job['wind'] is None:
            w = np.zeros((len(air.src), 3))
        else:
            node, mid = G['unit'][job['wind'], m.from_deg]
            w = m.u_ref * (node[air.src] + node[air.dst] + mid[air.und]) / 3.0
        costs = flight.edge_costs(air.direction, air.length, w, m.drone, job['lams'])
        del w
    cost_s = time.time() - t
    od = [(p['origin']['node'], p['destination']['node']) for p in pairs]
    out = []
    for lam in job['lams']:
        model = planner_model(job, lam)
        t = time.time()
        found = flight.routes(air, costs[lam], od)
        query_s = (time.time() - t) / len({o for o, _ in od})
        for pair, (nodes, graph_cost) in zip(pairs, found):
            t = time.time()
            if nodes is None:
                out.append(dict(job=job, lam=lam, pair=pair['index'], points=None, speeds=None, graph_cost=np.inf,
                                plan_s=query_s))
                continue
            pts = flight.shortcut(air.xyz[nodes], model, air.clear)
            speeds = None if model.fixed_speed is not None or model.kind == 'length' else flight.plan_speeds(model, pts)
            out.append(dict(job=job, lam=lam, pair=pair['index'], points=pts, speeds=speeds, graph_cost=graph_cost,
                            n_graph_nodes=len(nodes), plan_s=query_s + time.time() - t))
    return dict(job=job, cost_s=cost_s, results=out)


# ---------------------------------------------------------------------------------------------------------------
# scoring
# ---------------------------------------------------------------------------------------------------------------
def score(points, speeds, fd, u, drone_name, drag):
    """Score one flight in the true wind under the pre-registered execution model (abort when the airspeed limit is
    exceeded) and under amendment 1 (the autopilot saturates at V_AIR_MAX; fields prefixed a1_)."""
    truth = G['winds'][G['truth']]
    drone = drone_variant(drone_name, drag)
    out = {}
    for prefix, sat in (('', False), ('a1_', True)):
        r = flight.fly(points, speeds, truth, u, fd, drone, saturate=sat)
        soc, e_cell, ok = flight.battery_check(r['power'], r['dt'], PACKS[drone_name])
        keys = ['energy_J', 'time_s', 'max_airspeed', 'feasible']
        keys += ['n_truly_infeasible', 'saturated_fraction', 'extra_time_s'] if sat else ['n_over_airspeed', 'n_no_wind']
        out.update({prefix + k: r[k] for k in keys})
        out.update({prefix + 'soc_end': soc, prefix + 'battery_cell_J': e_cell, prefix + 'battery_pass': ok})
        out[prefix + 'mean_speed'] = r['length_m'] / r['time_s']
    out['length_m'] = r['length_m']
    return out


def evaluate(protocol, routed):
    """Assemble every case of the protocol from the routed paths and score it in the true wind."""
    c = protocol['conditions']
    rows = []
    get = routed.get
    for fd in G['directions']:
        for u in c['u_ref_m_s']:
            u = float(u)
            for drone in c['drones']:
                for drag in (float(x) for x in c['drag_factors']):
                    d = drone_variant(drone, drag)
                    v_mr = still_air_speed(d)
                    cases = [(0.0, 1.0, 0, p) for p in PLANNERS]
                    cases += [(0.0, f, 0, p) for f in c['forecast_speed_factors'] if f != 1.0
                              for p in c['forecast_planners']]
                    cases += [(float(lam), 1.0, 0, p) for lam in c['lambdas_W'] if lam != 0
                              for p in c['lambda_planners']]
                    if len(G['directions']) > 1:
                        cases += [(0.0, 1.0, de, p) for de in c['direction_error_sectors']
                                  for p in c['direction_error_planners']]
                    for lam, f, de, planner in cases:
                        for pair in G['pairs']:
                            k = pair['index']
                            note = ''
                            if planner == 'P0':
                                r = get(('P0', k))
                                speeds = None if r['points'] is None else np.full(len(r['points']) - 1, v_mr)
                            elif planner == 'P1':
                                r = get(('P1', drone, drag, lam, k))
                                speeds = None if r['points'] is None else np.full(len(r['points']) - 1,
                                                                                  still_air_speed(d, lam))
                            elif planner == 'P2':
                                r1 = get(('P1', drone, drag, 0.0, k))
                                t = time.time()
                                m = flight.Model(G['winds']['station'], u * f,
                                                 neighbour(G['directions'], fd, de) if de else fd, d, 0.0)
                                speeds = None if r1['points'] is None else flight.plan_speeds(m, r1['points'])
                                r = dict(r1, plan_s=r1['plan_s'] + time.time() - t)
                            elif planner == 'P6' and G['truth'] == PLAN_WIND['P5']:
                                r = get(('P5', fd, u, 1.0, 0, drone, drag, 0.0, k))
                                speeds = r['speeds']
                                note = f'identical to P5 (truth is {G["truth"]})'
                            elif planner == 'P7':
                                r = get(('P5', fd, u, 1.0, 0, drone, drag, 0.0, k))
                                speeds = None if r['points'] is None else np.full(len(r['points']) - 1, v_mr)
                            else:
                                r = get((planner, fd, u, f, de, drone, drag, lam, k))
                                speeds = r['speeds']
                            row = dict(pair=k, from_deg=fd, u_ref=u, drone=drone, drag=drag, lam=lam, forecast=f,
                                       dir_err=de, planner=planner, truth=G['truth'], found=r['points'] is not None,
                                       n_waypoints=0 if r['points'] is None else len(r['points']),
                                       plan_s=r['plan_s'], note=note)
                            if r['points'] is not None:
                                row.update(score(r['points'], speeds, fd, u, drone, drag))
                            rows.append(row)
    return rows


# ---------------------------------------------------------------------------------------------------------------
# summary
# ---------------------------------------------------------------------------------------------------------------
def stats(values, excluded=0):
    v = np.asarray(values, float)
    if len(v) == 0:
        return dict(n=0, n_excluded=excluded)
    return dict(n=int(len(v)), n_excluded=int(excluded), mean=float(v.mean()), median=float(np.median(v)),
                p10=float(np.percentile(v, 10)), p90=float(np.percentile(v, 90)), share_worse=float(np.mean(v < 0)))


def savings(rows, planner, sel, model='', base='P1', feasible_only=True):
    """Energy saving (%) of `planner` vs `base` in matching cases. model '' = pre-registered execution (cases where
    either flight is infeasible are excluded), 'a1_' = amendment 1 (saturation; only truly infeasible flights are
    excluded). Base P1 does not use the forecast; base P2 is matched on the same forecast (same operator information).
    feasible_only=False keeps infeasible flights with their computed energy (supplementary)."""
    def key(r):
        k = (r['pair'], r['from_deg'], r['u_ref'], r['drone'], r['drag'], r['lam'])
        return k + (r['forecast'], r['dir_err']) if base == 'P2' else k
    ref = {key(r): r for r in rows if r['planner'] == base}
    s, excl = [], 0
    for r in rows:
        if r['planner'] != planner or not sel(r):
            continue
        b = ref.get(key(r))
        if b is None:
            continue
        ok = r['found'] and b['found'] and ((r[model + 'feasible'] and b[model + 'feasible']) or not feasible_only)
        if not ok:
            excl += 1
            continue
        s.append(100.0 * (b[model + 'energy_J'] - r[model + 'energy_J']) / b[model + 'energy_J'])
    return s, excl


AMENDMENT_1 = ('amendment 1, added after the first evaluation because 44/120 headline cases were excluded as '
               'infeasible; the pre-registered model stays reported unchanged: when the commanded ground speed would '
               'need airspeed > V_AIR_MAX the drone flies its track at the largest ground speed within V_AIR_MAX; a '
               'flight is infeasible only where no positive ground speed exists (truly infeasible)')


def model_report(rows, protocol, model):
    c = protocol['conditions']
    us = [float(u) for u in c['u_ref_m_s']]
    perfect = lambda r: r['lam'] == 0 and r['forecast'] == 1.0 and r['dir_err'] == 0  # noqa: E731
    head = lambda r: perfect(r) and r['drone'] == HEADLINE['drone'] and r['drag'] == HEADLINE['drag']  # noqa: E731

    def mean_of(planner, key, sel):
        v = [r[key] for r in rows if r['planner'] == planner and sel(r) and r['found']]
        return float(np.mean(v)) if v else None

    out = dict(headline=dict(P5_vs_P1=stats(*savings(rows, 'P5', head, model)),
                             P5_vs_P2=stats(*savings(rows, 'P5', head, model, 'P2')),
                             P5_vs_P1_including_infeasible=stats(*savings(rows, 'P5', head, model, 'P1', False))))
    ladder = {}
    for p in PLANNERS:
        ent = dict(vs_P1=stats(*savings(rows, p, head, model)),
                   vs_P2=stats(*savings(rows, p, head, model, 'P2')),
                   n_infeasible=sum(r['found'] and not r[model + 'feasible'] for r in rows
                                    if r['planner'] == p and head(r)),
                   mean_energy_kJ=(mean_of(p, model + 'energy_J', head) or 0) / 1e3,
                   mean_time_s=mean_of(p, model + 'time_s', head), mean_length_m=mean_of(p, 'length_m', head),
                   mean_ground_speed=mean_of(p, model + 'mean_speed', head))
        if model == 'a1_':
            ent['mean_saturated_fraction'] = mean_of(p, 'a1_saturated_fraction', head)
            ent['mean_extra_time_s'] = mean_of(p, 'a1_extra_time_s', head)
        for u in us:
            ent[f'u_ref_{u}'] = dict(vs_P1=stats(*savings(rows, p, lambda r, u=u: head(r) and r['u_ref'] == u, model)),
                                     vs_P2=stats(*savings(rows, p, lambda r, u=u: head(r) and r['u_ref'] == u, model,
                                                          'P2')))
        ladder[p] = ent
    out['ladder_headline_config'] = ladder
    out['ladder_by_drone_drag'] = {
        f'{dr}_drag{dg}': {p: dict(vs_P1=stats(*savings(rows, p, lambda r, dr=dr, dg=dg: perfect(r) and r['drone'] == dr
                                                         and r['drag'] == float(dg), model)),
                                   vs_P2=stats(*savings(rows, p, lambda r, dr=dr, dg=dg: perfect(r) and r['drone'] == dr
                                                         and r['drag'] == float(dg), model, 'P2')))
                           for p in PLANNERS}
        for dr in c['drones'] for dg in c['drag_factors']}
    out['forecast_error'] = {
        f'{dr}_drag{dg}': {f'factor_{f}': {p: stats(*savings(rows, p, lambda r, f=f, dr=dr, dg=dg: r['lam'] == 0
                                                             and r['forecast'] == f and r['dir_err'] == 0
                                                             and r['drone'] == dr and r['drag'] == float(dg), model))
                                           for p in c['forecast_planners']} for f in c['forecast_speed_factors']}
        for dr in c['drones'] for dg in c['drag_factors']}
    fz = {}
    for p in PLANNERS:
        rs = [r for r in rows if r['planner'] == p and r['found']]
        fz[p] = dict(rows=len(rs), infeasible=sum(not r[model + 'feasible'] for r in rs),
                     battery_fail=sum(not r[model + 'battery_pass'] for r in rs),
                     min_soc_end=min((r[model + 'soc_end'] for r in rs), default=None),
                     max_airspeed=max((r[model + 'max_airspeed'] for r in rs), default=None))
        if model == 'a1_':
            fz[p].update(mean_saturated_fraction=float(np.mean([r['a1_saturated_fraction'] for r in rs])),
                         max_saturated_fraction=float(np.max([r['a1_saturated_fraction'] for r in rs])),
                         flights_with_saturation=sum(r['a1_saturated_fraction'] > 0 for r in rs))
    out['feasibility_all_rows'] = fz
    if len(c['lambdas_W']) > 1:
        out['secondary_lambda_sweep'] = pareto(rows, protocol, model)
    if 'atlas' in G:
        out['by_direction'] = direction_report(rows, model)
    return out


def direction_report(rows, model):
    """Atlas mode: savings per wind direction and weighted by how often Hamburg's wind blows from each sector."""
    clim = json.loads((HAFENCITY / 'results' / 'wind-climate.json').read_text())
    freq = {float(s['centre_deg']): s['frequency'] for s in clim['sectors']}
    dirs = G['directions']
    wsum = sum(freq[d] for d in dirs)
    out = dict(climate_source='reference/hafencity/results/wind-climate.json (sector frequency, DWD 01975, 2006-2025)',
               sector_frequency={f'{d:g}': freq[d] for d in dirs}, planners={})
    for p in PLANNERS:
        if p == 'P1':
            continue
        ent = {}
        for err in (0, -1, 1):
            if err and p not in ('P2', 'P3', 'P5'):
                continue
            for base in ('P1', 'P2'):
                per = {}
                for d in dirs:
                    sel = lambda r, d=d, err=err: (r['lam'] == 0 and r['forecast'] == 1.0 and r['dir_err'] == err  # noqa: E731
                                                   and r['from_deg'] == d)
                    per[f'{d:g}'] = stats(*savings(rows, p, sel, model, base))
                means = [per[f'{d:g}'].get('mean') for d in dirs]
                cw = (sum(freq[d] * m for d, m in zip(dirs, means)) / wsum) if all(m is not None for m in means) else None
                ent[f'dir_err_{err}_vs_{base}'] = dict(climate_weighted_mean=cw, by_direction=per)
        out['planners'][p] = ent
    return out


def summarise(protocol, rows, timing):
    us = [float(u) for u in protocol['conditions']['u_ref_m_s']]
    out = dict(protocol='reference/hafencity/planner/protocol.json', truth=G['truth'],
               truth_note=(f'truth = {G["truth"]}, so P6 (oracle) = P5 under a perfect forecast'
                           if G['truth'] == PLAN_WIND['P5'] else f'truth = {G["truth"]}, P5 plans on {PLAN_WIND["P5"]}'),
               directions=G['directions'],
               direction_error=('run' if len(G['directions']) > 1 else 'not run: only one direction available'),
               u_ref_m_s=us, n_pairs=len(G['pairs']), n_rows=len(rows),
               excluded_from_energy='take-off and landing vertical legs between each site and its endpoint node',
               headline_definition=protocol['metrics']['headline'],
               baselines='P1 (still air) is the pre-registered baseline; P2 (forecast speed adaptation on the '
                         'still-air route, the weather-station-aware operator) is added with amendment 1 to show '
                         'what CFD adds over a forecast',
               lambda_sweep_note='secondary: lambda > 0 pushes the fixed-speed P1 to the 20 m/s cap, so the '
                                 'fronts are nearly degenerate; kept for completeness, not a headline',
               preregistered=model_report(rows, protocol, ''),
               amendment_1=dict(definition=AMENDMENT_1, **model_report(rows, protocol, 'a1_')))
    out['compute'] = timing
    out['compute']['mean_plan_query_s_by_planner'] = {
        p: float(np.mean([r['plan_s'] for r in rows if r['planner'] == p])) for p in PLANNERS}
    return out


def pareto(rows, protocol, model=''):
    c = protocol['conditions']
    lams = [float(x) for x in c['lambdas_W']]
    res = {}
    for dr in c['drones']:
        for dg in (float(x) for x in c['drag_factors']):
            for u in (float(x) for x in c['u_ref_m_s']):
                sel = [r for r in rows if r['drone'] == dr and r['drag'] == dg and r['u_ref'] == u
                       and r['forecast'] == 1.0 and r['dir_err'] == 0]
                ok_pairs = {r['pair'] for r in sel} - {r['pair'] for r in sel if r['planner'] in c['lambda_planners']
                                                         and not (r['found'] and r[model + 'feasible'])}
                front = {}
                for p in c['lambda_planners']:
                    pts = []
                    for lam in lams:
                        rs = [r for r in sel if r['planner'] == p and r['lam'] == lam and r['pair'] in ok_pairs]
                        pts.append(dict(lam=lam, mean_time_s=float(np.mean([r[model + 'time_s'] for r in rs])),
                                        mean_energy_kJ=float(np.mean([r[model + 'energy_J'] for r in rs])) / 1e3))
                    front[p] = pts
                matched = {}
                t1 = np.array([q['mean_time_s'] for q in front['P1']])
                e1 = np.array([q['mean_energy_kJ'] for q in front['P1']])
                o = np.argsort(t1)
                for p in ('P3', 'P5'):
                    m = []
                    for q in front[p]:
                        if t1.min() <= q['mean_time_s'] <= t1.max():
                            e = float(np.interp(q['mean_time_s'], t1[o], e1[o]))
                            m.append(dict(lam=q['lam'], saving_pct=100 * (e - q['mean_energy_kJ']) / e))
                        else:
                            m.append(dict(lam=q['lam'], saving_pct=None, note='flight time outside the P1 front'))
                    matched[f'{p}_vs_P1_at_matched_time'] = m
                res[f'{dr}_drag{dg:g}_u{u:g}'] = dict(n_pairs=len(ok_pairs), front=front, **matched)
    return res


# ---------------------------------------------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------------------------------------------
COLORS = dict(P0='#7f7f7f', P1='#1f77b4', P2='#17becf', P3='#2ca02c', P4='#ff7f0e', P5='#d62728', P6='#9467bd',
              P7='#8c564b')


def plot_ladder(summary, path):
    """Savings vs P1 by planner and u_ref, pre-registered execution (left) and amendment 1 (right)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    us = summary['u_ref_m_s']
    ps = [p for p in PLANNERS if p != 'P1']
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    shades = ['#9ecae1', '#4292c6', '#08519c']
    w = 0.8 / len(us)
    for ax, (model, title) in zip(axes, (('preregistered', 'pre-registered execution (infeasible cases excluded)'),
                                         ('amendment_1', 'amendment 1: airspeed saturation'))):
        lad = summary[model]['ladder_headline_config']
        for i, u in enumerate(us):
            st = [lad[p][f'u_ref_{u}']['vs_P1'] for p in ps]
            x = np.arange(len(ps)) + (i - (len(us) - 1) / 2) * w
            mean = [s.get('mean', np.nan) for s in st]
            lo = [s.get('mean', 0) - s.get('p10', 0) for s in st]
            hi = [s.get('p90', 0) - s.get('mean', 0) for s in st]
            n = min(s['n'] for s in st)
            ax.bar(x, mean, w, yerr=[lo, hi], capsize=2, color=shades[i % 3], label=f'u_ref {u:g} m/s (n >= {n})')
        ax.axhline(0, color='k', lw=0.8)
        ax.set_xticks(np.arange(len(ps)), ps)
        ax.set_title(title, fontsize=10)
        ax.legend(frameon=False, fontsize=8)
    axes[0].set_ylabel('energy saving vs P1 (still air), %')
    fig.suptitle('Mean saving per case (bars), 10th-90th percentile; ZENG2019, drag 1, lambda 0, perfect forecast')
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_pareto(summary, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    us = summary['u_ref_m_s']
    fig, axes = plt.subplots(1, len(us), figsize=(4.2 * len(us), 4))
    for ax, u in zip(np.atleast_1d(axes), us):
        fr = summary['amendment_1']['secondary_lambda_sweep'][
            f'{HEADLINE["drone"]}_drag{HEADLINE["drag"]:g}_u{u:g}']['front']
        for p, pts in fr.items():
            t = [q['mean_time_s'] for q in pts]
            e = [q['mean_energy_kJ'] for q in pts]
            ax.plot(t, e, 'o-', color=COLORS[p], label=p)
            for q in pts:
                ax.annotate(f"{q['lam']:g}", (q['mean_time_s'], q['mean_energy_kJ']), fontsize=7,
                            xytext=(3, 3), textcoords='offset points', color=COLORS[p])
        ax.set_title(f'u_ref {u:g} m/s')
        ax.set_xlabel('mean flight time, s')
        ax.set_ylabel('mean propulsion energy, kJ')
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle('SECONDARY: energy vs time over lambda (labels, W), amendment 1 execution; ZENG2019, drag 1')
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_paths(routed, protocol, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from airspace import HEIGHT_CELL, HEIGHT_ORIGIN, REGION
    us = sorted(float(u) for u in protocol['conditions']['u_ref_m_s'])
    u = us[len(us) // 2]
    fd = float(protocol['conditions'].get('paths_from_deg', G['directions'][0]))
    dr, dg = HEADLINE['drone'], HEADLINE['drag']
    show = {'P0': ('P0', 0), 'P1': ('P1', dr, dg, 0.0, 0)}
    show.update({p: (p, fd, u, 1.0, 0, dr, dg, 0.0, 0) for p in PLAN_WIND})
    if G['truth'] != PLAN_WIND['P5']:
        show['P6'] = ('P6', fd, u, 1.0, 0, dr, dg, 0.0, 0)
    h = G['air'].clear.h
    ny, nx = h.shape
    ext = [HEIGHT_ORIGIN[0], HEIGHT_ORIGIN[0] + nx * HEIGHT_CELL, HEIGHT_ORIGIN[1], HEIGHT_ORIGIN[1] + ny * HEIGHT_CELL]
    fig, (a, b) = plt.subplots(2, 1, figsize=(9, 11), gridspec_kw=dict(height_ratios=[3, 1.3]))
    im = a.imshow(h, origin='lower', extent=ext, cmap='Greys', vmin=0, vmax=60)
    fig.colorbar(im, ax=a, label='building / ground height above water, m', shrink=0.8)
    for p, key in show.items():
        pts = routed[key]['points']
        if pts is None:
            continue
        a.plot(pts[:, 0], pts[:, 1], '-', color=COLORS[p], lw=1.6, label=p + (' (= P6)' if p == 'P5' and
                                                                                 G['truth'] == PLAN_WIND['P5'] else ''))
        s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(pts[:, :2], axis=0).T))])
        b.plot(s, pts[:, 2], '-o', ms=2, color=COLORS[p], lw=1.4, label=p)
        if p == 'P0':
            q = np.linspace(0, 1, 400)[:, None]
            dense = np.concatenate([pts[i] + q * (pts[i + 1] - pts[i]) for i in range(len(pts) - 1)])
            ds = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(dense[:, :2], axis=0).T))])
            b.fill_between(ds, 0, G['air'].clear.height(dense[:, 0], dense[:, 1]), color='0.8',
                           label='terrain/buildings under P0')
    pr = G['pairs'][0]
    for e, mk in ((pr['origin'], 'o'), (pr['destination'], 's')):
        a.plot(e['x'], e['y'], mk, color='k', ms=7)
    vec = load_lookup_module().wind_unit_vector(fd)
    cx, cy = REGION['x'][0] + 80, REGION['y'][1] - 80
    a.annotate('', (cx + 60 * vec[0], cy + 60 * vec[1]), (cx, cy), arrowprops=dict(arrowstyle='->', lw=2, color='b'))
    a.text(cx, cy + 20, f'wind from {fd:g} deg', color='b', fontsize=8)
    a.set_xlim(*REGION['x'])
    a.set_ylim(*REGION['y'])
    a.set_aspect('equal')
    a.set_xlabel('x (city frame), m')
    a.set_ylabel('y, m')
    a.legend(frameon=False, fontsize=8, loc='lower right')
    a.set_title(f'Pair 0 ({pr["origin"]["kind"]} -> {pr["destination"]["kind"]}), u_ref {u:g} m/s, {dr}, drag {dg:g}')
    b.set_xlabel('horizontal distance along path, m')
    b.set_ylabel('z above water, m')
    b.legend(frameon=False, fontsize=8, ncol=3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_directions(summary, path):
    """Atlas mode: mean saving by wind direction (amendment 1) over grey bars of how often each direction occurs."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rep = summary['amendment_1']['by_direction']
    dirs = [float(d) for d in rep['sector_frequency']]
    freq = [100 * rep['sector_frequency'][f'{d:g}'] for d in dirs]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    for ax, (title, key) in zip(axes, (('saving vs P1 (still-air planning)', 'dir_err_0_vs_P1'),
                                       ('saving vs P2 (forecast speed adaptation only)', 'dir_err_0_vs_P2'))):
        fr = ax.twinx()
        fr.bar(dirs, freq, width=22, color='0.88', zorder=0)
        fr.set_ylabel('wind from this sector, % of hours', color='0.45')
        fr.tick_params(axis='y', colors='0.45')
        ax.set_zorder(fr.get_zorder() + 1)
        ax.patch.set_visible(False)
        for p in ('P2', 'P3', 'P5'):
            if key.endswith('P2') and p == 'P2':
                continue
            ent = rep['planners'][p][key]
            m = [ent['by_direction'][f'{d:g}'].get('mean', np.nan) for d in dirs]
            cw = ent['climate_weighted_mean']
            ax.plot(dirs, m, '-o', ms=4, color=COLORS[p],
                    label=f"{p}: climate-weighted " + ('n/a' if cw is None else f'{cw:.2f} %'))
        ax.axhline(0, color='k', lw=0.8)
        ax.set_xticks(dirs)
        ax.set_xlabel('wind blows from (compass bearing, deg)')
        ax.set_title(title, fontsize=10)
        ax.legend(frameon=False, fontsize=8, loc='upper left')
    axes[0].set_ylabel('mean propulsion-energy saving, %')
    fig.suptitle('Amendment-1 execution, ZENG2019, perfect forecast; mean over 40 pairs and u_ref 3.5 / 5.5 / 7.5 m/s',
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------------------------
def result_key(job, lam, pair):
    if job['planner'] == 'P0':
        return ('P0', pair)
    if job['planner'] == 'P1':
        return ('P1', job['drone'], job['drag'], lam, pair)
    return (job['planner'], job['from_deg'], job['u'], job['f'], job['de'], job['drone'], job['drag'], lam, pair)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--pairs', type=int, default=None, help='use only the first N pairs (smoke tests)')
    ap.add_argument('--out', default=None, help='default reference/hafencity/planner/results/city (atlas: results/atlas)')
    ap.add_argument('--atlas', default=None, help='atlas lookup prefix, e.g. at-m1 (protocol amendment_2_atlas)')
    a = ap.parse_args()
    protocol = configure(json.loads((HERE / 'protocol.json').read_text()), a.atlas)
    a.out = a.out or str(HERE / 'results' / ('atlas' if a.atlas else 'city'))
    t0 = time.time()
    setup(protocol, a.pairs or protocol['pairs']['n'])
    air = G['air']
    print(f'graph: {air.n_nodes} nodes, {len(air.src)} directed edges, built in {G["graph_s"]:.1f} s; '
          f'truth {G["truth"]}; directions {G["directions"]}; {len(G["pairs"])} pairs', flush=True)
    jobs = make_jobs(protocol)
    jobs.sort(key=lambda j: -len(j['lams']))
    routed, cost_s = {}, {}
    with mp.get_context('fork').Pool(a.workers) as pool:
        for i, res in enumerate(pool.imap_unordered(route_job, jobs)):
            for r in res['results']:
                routed[result_key(r['job'], r['lam'], r['pair'])] = r
            cost_s.setdefault(res['job']['planner'], []).append(res['cost_s'])
            if (i + 1) % 10 == 0 or i + 1 == len(jobs):
                print(f'  routed {i + 1}/{len(jobs)} jobs, {time.time() - t0:.0f} s', flush=True)
    t1 = time.time()
    rows = evaluate(protocol, routed)
    print(f'scored {len(rows)} rows in {time.time() - t1:.0f} s', flush=True)
    timing = dict(graph_build_s=G['graph_s'], graph_nodes=air.n_nodes, graph_directed_edges=int(len(air.src)),
                  unit_wind_sampling_s=G['wind_s'],
                  edge_cost_build_s_mean_by_planner={k: float(np.mean(v)) for k, v in cost_s.items()},
                  edge_cost_build_note='one build per wind field and condition (all lambdas of a job together)',
                  n_route_jobs=len(jobs), workers=a.workers, total_runtime_s=None,
                  machine='this Mac (Apple silicon), numpy/scipy single-threaded per worker',
                  git_commit=subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=HERE, capture_output=True,
                                            text=True).stdout.strip())
    summary = summarise(protocol, rows, timing)
    summary['pairs'] = [dict(index=p['index'], distance_m=p['distance_m'],
                             origin={k: p['origin'][k] for k in ('x', 'y', 'ground_z', 'kind')},
                             destination={k: p['destination'][k] for k in ('x', 'y', 'ground_z', 'kind')},
                             origin_node_z=float(air.xyz[p['origin']['node'], 2]),
                             destination_node_z=float(air.xyz[p['destination']['node'], 2])) for p in G['pairs']]
    summary['n_candidate_sites'] = dict(ground=sum(s['kind'] == 'ground' for s in G['sites']),
                                        roof=sum(s['kind'] == 'roof' for s in G['sites']))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fields = ['pair', 'from_deg', 'u_ref', 'drone', 'drag', 'lam', 'forecast', 'dir_err', 'planner', 'truth', 'found',
              'length_m', 'n_waypoints', 'plan_s',
              'feasible', 'battery_pass', 'energy_J', 'time_s', 'mean_speed', 'max_airspeed', 'n_over_airspeed',
              'n_no_wind', 'soc_end', 'battery_cell_J',
              'a1_feasible', 'a1_battery_pass', 'a1_energy_J', 'a1_time_s', 'a1_mean_speed', 'a1_max_airspeed',
              'a1_n_truly_infeasible', 'a1_saturated_fraction', 'a1_extra_time_s', 'a1_soc_end', 'a1_battery_cell_J',
              'note']
    with open(out / 'comparison.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f'{r[k]:.6g}' if isinstance(r.get(k), float) else r.get(k, '')) for k in fields})
    plot_ladder(summary, out / 'ladder.png')
    if 'secondary_lambda_sweep' in summary['amendment_1']:
        plot_pareto(summary, out / 'pareto.png')
    if 'atlas' in G:
        plot_directions(summary, out / 'directions.png')
    plot_paths(routed, protocol, out / 'paths.png')
    summary['compute']['total_runtime_s'] = time.time() - t0
    (out / 'summary.json').write_text(json.dumps(summary, indent=1))
    for model in ('preregistered', 'amendment_1'):
        for base in ('P1', 'P2'):
            h = summary[model]['headline'][f'P5_vs_{base}']
            print(f'{model} P5 vs {base}: mean {h.get("mean", float("nan")):.2f} %, '
                  f'median {h.get("median", float("nan")):.2f} % (n {h["n"]}, excluded {h["n_excluded"]})')
    print(f'total {summary["compute"]["total_runtime_s"]:.0f} s')


if __name__ == '__main__':
    main()
