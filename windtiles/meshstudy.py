"""Step 2 mesh study (decision D1/D2, 5 Dec 2026): same tiles at several wall cell sizes h, each scored against the finest.

Usage:
    python3 windtiles/meshstudy.py run      # build, run and extract every (tile, h) that is not done yet, one after another
    python3 windtiles/meshstudy.py report   # compare each h with the finest h of the same tile -> data/meshstudy.json

Acceptance rule, fixed BEFORE any result (D2):
    a mesh passes when, against the finest mesh of the same tile,
      (1) wind rule:   RMS difference of the horizontal wind on the 4 drone planes < 5 % of U_ref, and
      (2) energy rule: the propulsion energy of 20 straight flights over the tile differs by < 0.5 % (worst flight).
    The chosen mesh is the cheapest h that passes on every tile.
Flights: rows / columns of the 1 m grid that are free of buildings over the whole tile, at the 4 planes, chosen with a
fixed seed; 50/50 along x and y; ground speed 10 m/s; wind scaled to U_ref = 8 m/s; energy model = Zeng et al. 2019
(scenes/planner/energy.py, the model the RL reward will use).
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / 'scenes/planner'))
import case as casemod  # noqa: E402
import extract  # noqa: E402
from energy import power  # noqa: E402

TILES = ['downtown_0014', 'grid_0083', 'blocks_0020', 'blocks_0109', 'canyon_0013', 'courtyard_0028']
H_ALL = [4.0, 2.0, 1.0]
H_REF = {'downtown_0014': 0.5, 'canyon_0013': 0.5}      # the 0.5 m "truth" only on 2 tiles (cost)
ITERS = 1000
CONV_FLAG = 0.005                                        # probe change over the last 250 iterations, fraction of U_ref
WIND_RULE, ENERGY_RULE = 0.05, 0.005
U_FLIGHT, V_GROUND, N_FLIGHTS = 8.0, 10.0, 20
OUT = HERE / 'data/meshstudy.json'


def plan(refs=False):
    """Cheapest first: every tile at 4 m, then 2 m, then 1 m; the 0.5 m references (hours each) only with refs=True.
    A finer reference is only needed to validate the finest mesh we would actually use, i.e. when 1 m gets chosen."""
    for h in H_ALL + ([0.5] if refs else []):
        for t in TILES:
            if h in H_ALL or H_REF.get(t) == h:
                yield t, h, f'ms_{t}_h{h:g}'


DOMAIN_CHECK = ('downtown_0014', 2.0, 15.0, 'ms_downtown_0014_h2_down15')   # D3: is 8H downstream enough?


def one(tile, h, name, iters, down=8.0, rot=0):
    """Build, run and extract one case; a failure is logged and skipped so an unattended night keeps going."""
    if (HERE / f'data/wind/{name}.npz').exists():
        return True
    print(f'=== {name}', flush=True)
    shutil.rmtree(casemod.RUNS / name, ignore_errors=True)      # leftover of an interrupted run
    try:
        casemod.build(tile, h, rot=rot, down=down, iters=iters, name=name)
        subprocess.run([str(HERE / 'run_case.sh'), name], check=True)
        extract.main(name, keep=False)
        return True
    except Exception as e:                                       # noqa: BLE001
        with open(HERE / 'data/failures.txt', 'a') as f:
            f.write(f'{name}\t{type(e).__name__}: {e}\n')
        print(f'!!! {name} failed: {e}', flush=True)
        return False


def run(refs=False):
    for t, h, name in plan(refs):
        if h == 1.0 and t == TILES[0]:                           # the domain check right after the 2 m runs
            dt, dh, down, dname = DOMAIN_CHECK
            one(dt, dh, dname, ITERS, down)
        one(t, h, name, ITERS)
    dt, dh, down, dname = DOMAIN_CHECK
    one(dt, dh, dname, ITERS, down)


def flights(ok, rng):
    """Pick N_FLIGHTS straight lines (plane, axis, index) that are in the air in every mesh of the tile.
    ok: (4, 128, 128) boolean, True where all meshes have a value (coarse meshes lose some cells next to walls)."""
    cand = [(k, 'x', i) for k in range(4) for i in range(128) if ok[k, i, :].all()]
    cand += [(k, 'y', j) for k in range(4) for j in range(128) if ok[k, :, j].all()]
    pick = rng.choice(len(cand), size=min(N_FLIGHTS, len(cand)), replace=False)
    return [cand[p] for p in pick]


def flight_energy(wind, f):
    k, axis, i = f
    w = (wind[k, i, :, :] if axis == 'x' else wind[k, :, i, :]) * U_FLIGHT   # 128 x 3, m/s
    g = np.array([V_GROUND, 0.]) if axis == 'x' else np.array([0., V_GROUND])
    air_h = np.linalg.norm(g - w[:, :2], axis=1)
    return float(np.sum(power(air_h, -w[:, 2])) * (1.0 / V_GROUND))         # J over 128 m


def _converged(info):
    c = (info.get('convergence') or {}).get('probe_change_last250')
    return None if c is None or c != c else bool(c < CONV_FLAG)     # None = unknown (older runs, probe bookkeeping bug)


def choose():
    """Coarsest h whose every tile passes against the finest mesh of that tile; else 1 m. Writes data/mesh_choice.json."""
    rows = json.loads(OUT.read_text())['rows']
    pick, why = 1.0, 'neither 4 m nor 2 m passed on every tile'
    for h in (4.0, 2.0):
        r = [x for x in rows if x['h'] == h]
        if r and all(x['passes'] for x in r):
            pick, why = h, f'{h:g} m passed both rules on all {len(r)} tiles'
            break
    out = dict(h=pick, reason=why, needs_refs=pick == 1.0)
    (HERE / 'data/mesh_choice.json').write_text(json.dumps(out, indent=2) + '\n')
    print(out)
    return out


def report():
    rows = []
    for t in TILES:
        hs = sorted({h for tt, h, _ in plan(refs=True) if tt == t})
        done = {h: HERE / f'data/wind/ms_{t}_h{h:g}' for h in hs if (HERE / f'data/wind/ms_{t}_h{h:g}.npz').exists()}
        if not done:
            continue
        href = min(done)
        ref = np.load(f'{done[href]}.npz')['wind']
        ok = np.all([np.isfinite(np.load(f'{done[h]}.npz')['wind'][..., 0]) for h in done], axis=0)
        fl = flights(ok, np.random.default_rng(2026))
        e_ref = np.array([flight_energy(ref, f) for f in fl])
        for h in sorted(done, reverse=True):
            w = np.load(f'{done[h]}.npz')['wind']
            info = json.loads(Path(f'{done[h]}.json').read_text())
            both = np.isfinite(w[..., 0]) & np.isfinite(ref[..., 0])
            rms = float(np.sqrt(np.mean(np.sum((w[both][:, :2] - ref[both][:, :2]) ** 2, axis=1))))
            e = np.array([flight_energy(w, f) for f in fl])
            de = float(np.max(np.abs(e / e_ref - 1))) if len(fl) else None
            cost = info['cost']
            rows.append(dict(tile=t, h=h, ref_h=href, cells=info['cells'], minutes=(cost['mesh_s'] + cost['solve_s']) / 60,
                             wind_rms_vs_ref=rms, energy_worst_vs_ref=de, n_flights=len(fl),
                             probe_change_last250=(info['convergence'] or {}).get('probe_change_last250'),
                             converged=_converged(info),
                             passes=None if h == href else bool(rms < WIND_RULE and de is not None and de < ENERGY_RULE)))
    t, h, down, name = DOMAIN_CHECK
    a, b = HERE / f'data/wind/ms_{t}_h{h:g}.npz', HERE / f'data/wind/{name}.npz'
    domain = None
    if a.exists() and b.exists():
        wa, wb = np.load(a)['wind'], np.load(b)['wind']
        both = np.isfinite(wa[..., 0]) & np.isfinite(wb[..., 0])
        domain = dict(tile=t, h=h, wind_rms_8H_vs_15H=float(np.sqrt(np.mean(np.sum((wa[both][:, :2] - wb[both][:, :2]) ** 2, axis=1)))))
        print(f"domain check {t}: 8H vs 15H downstream, wind RMS {100 * domain['wind_rms_8H_vs_15H']:.2f} % of U_ref")
    OUT.write_text(json.dumps(dict(rule=dict(wind_rms=WIND_RULE, energy_worst=ENERGY_RULE), rows=rows, domain_check=domain), indent=2) + '\n')
    for r in rows:
        print(f"{r['tile']:15s} h={r['h']:<4g} ref={r['ref_h']:<4g} cells={r['cells']:>8} {r['minutes']:6.1f} min  "
              f"wind {100 * r['wind_rms_vs_ref']:5.2f} %  energy {100 * (r['energy_worst_vs_ref'] or 0):5.2f} %  pass={r['passes']} converged={r['converged']}")


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'run':
        run(refs='--refs' in sys.argv)
    else:
        {'report': report, 'choose': choose}[cmd]()
