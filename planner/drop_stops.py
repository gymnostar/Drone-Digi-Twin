"""How much do greedy and fewest stops save when they may also drop the stops they do not need, like the energy search?

    .venv/bin/python planner/drop_stops.py     # every case of the main scenario in results/summary.json, 4 processes

Needs the same data as the full run (see README.md). Writes results/dropped_stops.json, which run.py --plot adds to the figure.
"""
import json
from concurrent.futures import ProcessPoolExecutor

import mission
import planners
import run

FILE = run.OUT / 'dropped_stops.json'


def shortened(air, hears, wind):
    """[energy in J, stops, every target localised] of both planners after dropping the stops they do not need."""
    belief = planners.Belief(air, wind)
    problem = planners.Problem(air, hears, belief.reachable)
    out = {}
    for name, order in (('greedy_dropped', planners.greedy(problem, belief)), ('fewest_dropped', planners.cover_tour(problem, belief)[0])):
        order, _ = planners.trim(problem, belief, order)
        flown = mission.score(*planners.build(belief, order), hears, wind)
        out[name] = [round(flown['energy_J']), len(order), bool(flown['ok'][problem.targets].all())]
    return out


def one(job):
    _, air, hears, wind, _ = run.scene(job, 'cfd', 'cfd', 'dev_')
    return dict(tile=job[2], altitude=job[3], **shortened(air, hears, wind))


if __name__ == '__main__':
    summary = json.loads((run.OUT / 'summary.json').read_text())
    rule = summary['settings']['scenarios']['main']
    jobs = [('main', (rule['heard_db'], rule['radio']), c['tile'], c['altitude'], c['direction'])
            for c in summary['cases'] if c['scenario'] == 'main']
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(one, jobs))
    FILE.write_text(json.dumps(dict(settings=summary['settings']))[:-1] + ',\n "cases": [\n  ' + ',\n  '.join(map(json.dumps, rows)) + '\n ]\n}\n')
