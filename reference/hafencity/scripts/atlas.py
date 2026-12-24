"""Wind atlas: one steady RANS run per wind direction, exported to the city-frame lookup.

Usage:
    .venv/bin/python reference/hafencity/scripts/atlas.py --prefix at-m1 --base 16 [--directions 0 30 ... 330]

For each direction THETA (compass bearing the wind blows from; default 0, 30, ..., 330) the case `<prefix>-D<THETA>` is
  prepare.py --from-deg THETA (turntable disc rotated so the wind blows along +x) -> run.py mesh -> run.py solve ->
  export_lookup.py -> reference/hafencity/lookup/<prefix>/D<THETA>.npz   (+ D<THETA>.atlas.json with per-stage wall seconds).
Directions whose npz exists are skipped; a run folder left by an earlier attempt resumes after its last successful stage.
Stops at the first failing stage.  Station sampling is not used; convergence is judged at ~137 probe points (change between the last two written times / U_ref, flagged > 0.005).
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402
import prepare  # noqa: E402
import run as foamrun  # noqa: E402

DIRECTIONS = list(range(0, 360, 30))
U_REF, CONV_TOL = 10., 0.005
# convergence probes (system/sampleProbes, written by prepare.py) on the last two written times, as run.py's `sample` stage does for stations
foamrun.STAGES['probes'] = ('postProcess -func sampleProbes -time "$(ls -d [0-9]* | sort -g | tail -2 | paste -sd, -)" > log.sampleProbes 2>&1', 900)


def probe_change(case):
    """Change of U at the probe points between the last two written times, relative to U_ref."""
    out = case / 'postProcessing/sampleProbes'
    t1, t2 = sorted(out.iterdir(), key=lambda p: float(p.name))[-2:]
    a, b = [], []
    for f in sorted(t1.glob('*_U.xy')):
        d1, d2 = np.loadtxt(f, ndmin=2), np.loadtxt(t2 / f.name, ndmin=2)
        key = lambda d: {tuple(np.round(r[:3], 2)): r[3:6] for r in d}
        k1, k2 = key(d1), key(d2)
        for k in k1.keys() & k2.keys():
            a.append(k1[k])
            b.append(k2[k])
    dU = np.linalg.norm(np.array(b) - np.array(a), axis=1) / U_REF
    return dict(times=[float(t1.name), float(t2.name)], points=len(dU), max_change_over_Uref=float(dU.max()), mean_change_over_Uref=float(dU.mean()),
                tolerance=CONV_TOL, converged_at_probes=bool(dU.max() <= CONV_TOL))


def stage_done(case, stage):
    f = case / f'cost.{stage}.json'
    if not f.exists():
        return False
    if json.loads(f.read_text()).get('returncode') != 0:
        raise RuntimeError(f'{case.name}: stage {stage} failed earlier ({f}); fix it or delete the run folder to start over')
    return True


def one_direction(theta, a):
    name = f'{a.prefix}-D{theta:03d}'
    case = ROOT / 'runs' / name
    out = ROOT / 'lookup' / a.prefix / f'D{theta}.npz'
    seconds = {}

    def timed(stage, fn):
        t = time.perf_counter()
        fn()
        seconds[stage] = round(time.perf_counter() - t, 1)
        print(f'[{name}] {stage}: {seconds[stage]} s', flush=True)

    if not case.exists():
        timed('prepare', lambda: prepare.main(name, a.base, float(theta)))
    for stage in ('mesh', 'solve'):
        if not stage_done(case, stage):
            timed(stage, lambda s=stage: foamrun.run(name, s, a.cpus, a.memory))
    if not stage_done(case, 'probes'):
        timed('probes', lambda: foamrun.run(name, 'probes', 2, '2g'))
    probes = probe_change(case)
    if not probes['converged_at_probes']:
        print(f'[{name}] WARNING: probes still changing: max {probes["max_change_over_Uref"]:.4f} U_ref > {CONV_TOL}', flush=True)
    solve = json.loads((case / 'cost.solve.json').read_text())
    export = [sys.executable, str(HERE / 'export_lookup.py'), '--run', name, '--from-deg', str(theta), '--out', str(out),
              '--cpus', str(a.cpus), '--memory', a.memory]
    timed('export', lambda: subprocess.run(export, check=True))
    cost = dict(direction=theta, run=name, base_cell_m=a.base, wall_seconds=seconds, total_wall_seconds=round(sum(seconds.values()), 1),
                solver_iterations=solve.get('iterations'), converged=solve.get('converged'), probe_convergence=probes, cells=json.loads((case / 'cost.mesh.json').read_text()).get('cells'))
    out.with_suffix('.atlas.json').write_text(json.dumps(cost, indent=2) + '\n')
    print(f'[{name}] done in {cost["total_wall_seconds"]} s', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--prefix', required=True, help='run-name prefix and lookup sub-folder, e.g. at-m1')
    ap.add_argument('--base', type=float, required=True, help='blockMesh base cell size in m (as prepare.py --base)')
    ap.add_argument('--directions', type=int, nargs='+', default=DIRECTIONS, help='wind-from bearings in degrees')
    ap.add_argument('--cpus', type=int, default=foamrun.CPUS)
    ap.add_argument('--memory', default=foamrun.MEM)
    a = ap.parse_args()
    started = time.perf_counter()
    for theta in a.directions:
        if (ROOT / 'lookup' / a.prefix / f'D{theta}.npz').exists():
            print(f'[{a.prefix}-D{theta:03d}] lookup exists, skipped', flush=True)
            continue
        try:
            one_direction(theta, a)
        except (Exception, SystemExit) as e:      # run.py exits with the container's return code
            sys.exit(f'Atlas stopped at direction {theta}: {type(e).__name__}: {e}\n'
                     f'Re-run the same command to resume (finished stages and directions are kept).')
    print(f'Atlas {a.prefix}: all requested directions available, {time.perf_counter() - started:.0f} s this invocation')


if __name__ == '__main__':
    main()
