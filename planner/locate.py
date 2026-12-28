"""Locate each transmitter from the signal heard along a planned route, and write results/locate.json and locate.png.

    .venv/bin/python planner/locate.py              # all test tiles at 15 and 30 m (about 6 hours on 4 cores)
    .venv/bin/python planner/locate.py --tiles 5    # pilot, saves nothing unless --out is given
    .venv/bin/python planner/locate.py --plot       # only redraw the figure

Measured signal: the ray-traced maps along the route, plus noise. Below mission.HEARD_DB the drone only knows that it
heard nothing. Predicted signal: the radio group's network, for a transmitter at every point of a SEARCH_GRID over the open
ground, at an assumed height. The answer is the grid point whose prediction fits best. The ray-traced maps are never used
for the matching, and no true position lies on the grid. Each tile has 3 ray-traced transmitters.

The planner must not know the answer, so the main route (`search`) covers the other 21 candidates of the tile. `all_stops`
is the same search without dropping the stops that listening on the way makes needless. Power unknown: the
match also tries every transmit power up to POWER_RANGE dB above and below the true one. A transmitter that is never heard
has no error in metres and counts as not located within 10 m.
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import ndimage

import fields
import flight
import mission
import planners
import tiles
from run import OUT, make_wind, spread

SEARCH_GRID = 4                  # m between possible positions
WALL_MARGIN = 2.0                # m, no transmitter closer to a wall (as in the radio group's tiles)
ASSUMED_HEIGHT = 5.5             # m above ground; the true ones are 1 to 10 m
NOISE_DB = 3.0                   # standard deviation of one measurement, independent every LISTEN_STEP
SHADOW_M = 10.0                  # m, how far the errors of the fading test stay alike
WORST_MISFIT = 25.0              # dB, a single point never counts more than this
POWER_RANGE = 20                 # dB
POINTS = (3, 5, 10, 30)          # listening points of the "how many are enough" test
SHARES = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)      # of the route's energy
METHODS = {
    'network': 'Match with the radio network',
    'line_of_sight': 'Match with line of sight',
    'free_space': 'Match with distance only',
    'loudest': 'Where the signal was loudest',
}


def possible_positions(tile):
    line = np.arange(SEARCH_GRID // 2, tiles.N, SEARCH_GRID)
    open_ground = ndimage.distance_transform_edt(~tile.building) >= WALL_MARGIN
    row, col = (v.ravel() for v in np.meshgrid(line, line, indexing='ij'))
    row, col = row[open_ground[row, col]], col[open_ground[row, col]]
    return np.column_stack([tiles.AXIS[col], tiles.AXIS[row], tile.terrain[row, col] + ASSUMED_HEIGHT])


def predictions(tile, altitude, positions):
    """The network's map for each position, (n, 128, 128) dB. Not kept on disk: one tile would take 50 MB."""
    predict, model = fields._network()
    return predict(tile.surface, positions, altitude, model=model)


def along(maps, pts):
    return maps[:, tiles.cell(pts[:, 1]), tiles.cell(pts[:, 0])]


def measure(gain, rng, noise=NOISE_DB, pts=None, fading=0.0):
    """What the drone writes down: dB with noise, NaN where it hears nothing. fading: extra errors that stay alike over
    SHADOW_M (standard deviation, dB), such as trees or a wrong building height would give."""
    level = gain + rng.normal(0, noise, gain.shape)
    if fading:
        gap = np.linalg.norm(pts[:, None] - pts[None], axis=2)
        values, vectors = np.linalg.eigh(np.exp(-gap / SHADOW_M))
        level = level + fading * (vectors * np.sqrt(np.maximum(values, 0))) @ rng.normal(size=len(pts))
    return np.where(mission.heard(level), level, np.nan)


def misfit(level, predicted, offsets=(0.0,)):
    """Mean difference (dB) between the measurements (m,) and each prediction (n, m), at the best power offset.
    Where nothing was heard, a prediction is wrong only by how far it is above the limit."""
    got = ~np.isnan(level)
    wrong_heard, too_loud = level[got] - predicted[:, got], predicted[:, ~got] - mission.HEARD_DB
    return np.min([(np.minimum(np.abs(wrong_heard - offset), WORST_MISFIT).sum(1)
                    + np.clip(too_loud + offset, 0, WORST_MISFIT).sum(1)) / len(level) for offset in offsets], axis=0)


ANY_POWER = np.arange(-POWER_RANGE, POWER_RANGE + 1.0, 2.0)


def energy_at(path, speeds, wind, pts):
    """Energy (J) used when the drone reaches each listening point, and the total."""
    flown = mission.fly_with_turns(path, speeds, lambda p: wind.velocity(p)[0])
    step = flight._substeps(path[:-1], path[1:])[1]
    at = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    return np.interp(at, np.r_[0.0, np.cumsum(step)], np.r_[0.0, np.cumsum(flown['power'] * flown['dt'])]), flown['energy_J']


def triangle(pts, rng):
    """3 random points that satisfy the planner's rule."""
    while True:
        three = rng.choice(len(pts), 3, replace=False)
        if mission.localisable(pts[three]):
            return three


def case(job):
    """All tests on one tile at one altitude: one row per transmitter."""
    name, altitude = job
    tile = tiles.load(name)
    air = mission.Airspace(tile, altitude)
    wind = make_wind('cfd', 'dev_', tile, altitude, 0)
    truth, traced = fields.ray_traced(tile, altitude)
    grid = possible_positions(tile)
    maps = predictions(tile, altitude, np.concatenate([tile.sources, grid]))
    candidate, maps = maps[:len(tile.sources)], maps[len(tile.sources):]
    true_index = np.linalg.norm(tile.sources[None] - truth[:, None], axis=2).argmin(1)
    others = np.setdiff1d(np.arange(len(tile.sources)), true_index)
    belief = planners.Belief(air, wind)

    problem = planners.Problem(air, mission.heard(candidate[others]), belief.reachable)
    start = planners.greedy(problem, belief)

    def route(order):
        path, speeds = planners.build(belief, order)
        pts = mission.listen(path, np.zeros((1, tiles.N, tiles.N), bool))[0]
        return (pts, *energy_at(path, speeds, wind, pts))
    routes = dict(search=route(planners.energy_search(problem, belief, start)),
                  all_stops=route(planners.energy_search(problem, belief, start, trimming=False)),
                  greedy=route(start), lawnmower=route(planners.best_lawnmower(belief)))
    visible = fields.line_of_sight(tile, altitude, truth)[1] > fields.NO_SIGNAL_DB
    blocked = fields.line_of_sight(tile, altitude, grid)[1] == fields.NO_SIGNAL_DB
    x, y = np.meshgrid(tiles.AXIS, tiles.AXIS)
    distance = np.sqrt((x - grid[:, 0, None, None]) ** 2 + (y - grid[:, 1, None, None]) ** 2 + (altitude - grid[:, 2, None, None]) ** 2)
    free_space = -fields.FSPL_1M_DB - 20 * np.log10(distance)
    simple = dict(free_space=free_space, line_of_sight=free_space - fields.SHADOW_DB * blocked)

    rng = np.random.default_rng([tiles.names().index(name), int(altitude)])
    rows = []
    for k, source in enumerate(truth):
        def error(place):
            return round(float(np.hypot(*(place[:2] - source[:2]))), 2)

        def found(level, predicted, offsets=(0.0,)):
            return error(grid[misfit(level, predicted, offsets).argmin()])
        row = dict(tile=name, altitude=altitude, source=int(true_index[k]), grid_limit=error(grid[np.hypot(*(grid - source)[:, :2].T).argmin()]))
        for key, (pts, used, total) in routes.items():
            level, predicted = measure(along(traced[k][None], pts)[0], rng), along(maps, pts)
            got = np.flatnonzero(~np.isnan(level))
            r = row[key] = dict(energy_J=round(total), points=len(pts), heard=len(got), rule=mission.localisable(pts[got]))
            if not len(got):
                continue
            r['network'] = found(level, predicted)
            r['network_any_power'] = found(level, predicted, ANY_POWER)
            if key != 'search':
                continue
            seen = along(visible[k][None], pts)[0]
            r['in_view'] = mission.localisable(pts[got][seen[got]])
            r['loudest'] = error(pts[np.nanargmax(level)])
            for method, m in simple.items():
                r[method] = found(level, along(m, pts))
                r[f'{method}_any_power'] = found(level, along(m, pts), ANY_POWER)
            listed = misfit(level, along(candidate, pts), ANY_POWER).argmin()
            r['right_candidate'] = bool(listed == true_index[k])
            for n in POINTS if r['rule'] else ():
                pick = triangle(pts[got], rng)
                pick = got[np.r_[pick, rng.permutation(np.setdiff1d(np.arange(len(got)), pick))[:n - 3]].astype(int)]
                r[f'{n}_points'] = found(level[pick], predicted[:, pick])
                r[f'{n}_points_any_power'] = found(level[pick], predicted[:, pick], ANY_POWER)
            for share in SHARES:
                n = max(int(np.searchsorted(used, share * total, 'right')), 1)
                r[f'after_{share:g}'] = found(level[:n], predicted[:, :n], ANY_POWER) if (~np.isnan(level[:n])).any() else None
            for label, noise, fading in (('no_noise', 0.0, 0.0), ('noise_6', 6.0, 0.0), ('fading_6', NOISE_DB, 6.0)):
                other = measure(along(traced[k][None], pts)[0], rng, noise, pts, fading)
                r[label] = found(other, predicted, ANY_POWER) if (~np.isnan(other)).any() else None
        rows.append(row)
    return rows


def summarise(rows):
    out = {}
    for altitude in sorted({r['altitude'] for r in rows}):
        rs = [r for r in rows if r['altitude'] == altitude]
        table = {}
        for key in ('search', 'all_stops', 'greedy', 'lawnmower'):
            heard, by_rule = [r[key] for r in rs if r[key]['heard']], [r[key] for r in rs if r[key]['rule']]
            names = [n for n in by_rule[0] if n not in ('energy_J', 'points', 'heard', 'rule', 'in_view', 'right_candidate')]
            table[key] = dict(transmitters=len(rs), heard=len(heard), meet_the_rule=len(by_rule),
                              energy_J=spread([r[key]['energy_J'] for r in rs]), points=spread([r[key]['points'] for r in rs]),
                              error_m={n: spread([r[n] for r in heard if r.get(n) is not None]) for n in names},
                              error_m_against_the_rule=spread([r['network_any_power'] for r in heard if not r['rule']]),
                              within_10_m=round(sum(r['network_any_power'] <= 10 for r in heard) / len(rs), 4))
            if key == 'search':
                table[key]['error_m_by_view'] = {
                    label: dict(transmitters=sum(r['in_view'] == view for r in heard), **{
                        n: spread([r[n] for r in heard if r['in_view'] == view]) for n in ('network', 'network_any_power', 'loudest')})
                    for label, view in (('in_view', True), ('hidden', False))}
                table[key]['right_candidate'] = round(float(np.mean([r['right_candidate'] for r in heard])), 4)
                table[key]['within_10_m_after'] = {f'{s:g}': round(sum(r[f'after_{s:g}'] is not None and r[f'after_{s:g}'] <= 10 for r in heard) / len(rs), 4)
                                                   for s in SHARES}
        out[f'{altitude:g} m'] = dict(grid_limit_m=spread([r['grid_limit'] for r in rs]), routes=table)
    return out


def plot(summary, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ink, muted, line = '#0b0b0b', '#52514e', '#e1e0d9'
    results = summary['results']
    tone = dict(zip(results, ('#2a78d6', '#eb6834', '#4a3aa7')))
    plt.rcParams.update({'font.size': 9, 'axes.edgecolor': muted, 'text.color': ink, 'axes.labelcolor': ink,
                         'xtick.color': muted, 'ytick.color': ink, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2), layout='constrained')
    y = np.arange(len(METHODS))[::-1]
    for k, (h, res) in enumerate(results.items()):
        search = res['routes']['search']
        error = [search['error_m'][m if m == 'loudest' else f'{m}_any_power'] for m in METHODS]
        dy = y + 0.13 * (len(results) - 1 - 2 * k)
        left.hlines(dy, [e['median'] for e in error], [e['p90'] for e in error], color=tone[h], lw=2, alpha=0.45)
        left.plot([e['median'] for e in error], dy, 'o', color=tone[h], ms=8, label=f'drone at {h}')
        for e, at in zip(error, dy):
            left.annotate(f"median {e['median']:.0f} m", (e['p90'], at), (6, 0), textcoords='offset points', va='center', color=muted, fontsize=8)
        energy = np.array(SHARES) * search['energy_J']['median'] / 1000
        right.plot(energy, [100 * v for v in search['within_10_m_after'].values()], color=tone[h], lw=2, marker='o', ms=6, label=f'drone at {h}')
    left.set_yticks(y, METHODS.values())
    left.set_ylim(-0.6, len(METHODS) - 0.4)
    left.set_title('Error of each method (dot = median, line = up to the 90th percentile)', loc='left', fontsize=9)
    left.set_xlabel('distance from the true position (m)')
    left.legend(frameon=False, loc='upper right')
    left.grid(axis='x', color=line, lw=0.8)
    right.set_title('Match with the radio network, while the route is being flown', loc='left', fontsize=9)
    right.set_xlabel('energy used so far (kJ, median route)')
    right.set_ylabel('transmitters located within 10 m (%)')
    right.legend(frameon=False, loc='lower right')
    right.grid(axis='y', color=line, lw=0.8)
    for ax in (left, right):
        ax.set_axisbelow(True)
        ax.set_xlim(0, 1.12 * ax.get_xlim()[1])
    right.set_ylim(0, 100)
    fig.savefig(path, dpi=160)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--tiles', type=int, help='only N tiles, taken evenly over the test tiles')
    ap.add_argument('--jobs', type=int, default=4)
    ap.add_argument('--out', type=Path)
    ap.add_argument('--plot', action='store_true')
    a = ap.parse_args()
    out = a.out or (None if a.tiles else OUT)
    if a.plot:
        plot(json.loads((out / 'locate.json').read_text()), out / 'locate.png')
        return
    names = [n for n in tiles.names() if fields.settled(n, 0, prefix='dev_')]
    if a.tiles:
        names = [names[i] for i in np.linspace(0, len(names) - 1, a.tiles).round().astype(int)]
    start = time.time()
    with ProcessPoolExecutor(a.jobs) as pool:
        rows = [r for part in pool.map(case, [(n, h) for n in names for h in mission.ALTITUDES]) for r in part]
    rules = {k: globals()[k] for k in ('SEARCH_GRID', 'WALL_MARGIN', 'ASSUMED_HEIGHT', 'NOISE_DB', 'SHADOW_M', 'WORST_MISFIT', 'POWER_RANGE')}
    summary = dict(settings=dict(rules, HEARD_DB=mission.HEARD_DB, wind='cfd dev_', tiles=len(names)), results=summarise(rows))
    print(f'{len(rows)} transmitters in {time.time() - start:.0f} s')
    for h, res in summary['results'].items():
        print(f"\n{h}, grid limit {res['grid_limit_m']['median']} m")
        for key, t in res['routes'].items():
            print(f"  {key}: {t['heard']} of {t['transmitters']} heard, {t['meet_the_rule']} meet the rule, {t['within_10_m']:.0%} within 10 m, {t['energy_J']['median'] / 1000:.1f} kJ")
            for n, e in t['error_m'].items():
                print(f"    {n:25s} median {e['median']:5.1f}  p90 {e['p90']:5.1f} m")
        print('  ', {k: v for k, v in res['routes']['search'].items() if k in ('error_m_by_view', 'right_candidate', 'within_10_m_after')})
    if out:
        out.mkdir(parents=True, exist_ok=True)
        (out / 'locate.json').write_text(json.dumps(summary, indent=1) + '\n')
        (tiles.DATA / 'locate_cases.json').write_text('[' + ',\n '.join(json.dumps(r) for r in rows) + ']\n')     # too long for Git
        plot(summary, out / 'locate.png')


if __name__ == '__main__':
    main()
