"""Wind atlas: one steady RANS run per wind direction, exported to the city-frame lookup.

Usage:
    .venv/bin/python scenes/hafencity/scripts/atlas.py --prefix at-m1 --base 16 [--directions 0 30 ... 330]

For each direction THETA (compass bearing the wind blows from; default 0, 30, ..., 330) the case `<prefix>-D<THETA>` is
  prepare.py --from-deg THETA (turntable disc rotated so the wind blows along +x) -> run.py mesh -> run.py solve ->
  export_lookup.py -> scenes/hafencity/lookup/<prefix>/D<THETA>.npz   (+ D<THETA>.atlas.json with per-stage wall seconds).
Directions whose npz exists are skipped; a run folder left by an earlier attempt resumes after its last successful stage.
Stops at the first failing stage.  Station sampling is not used.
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
import prepare  # noqa: E402
import run as foamrun  # noqa: E402

DIRECTIONS = list(range(0, 360, 30))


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
    solve = json.loads((case / 'cost.solve.json').read_text())
    if not solve.get('converged'):
        print(f'[{name}] WARNING: simpleFoam did not report convergence (iterations {solve.get("iterations")}); exporting the last time anyway', flush=True)
    export = [sys.executable, str(HERE / 'export_lookup.py'), '--run', name, '--from-deg', str(theta), '--out', str(out),
              '--cpus', str(a.cpus), '--memory', a.memory]
    timed('export', lambda: subprocess.run(export, check=True))
    cost = dict(direction=theta, run=name, base_cell_m=a.base, wall_seconds=seconds, total_wall_seconds=round(sum(seconds.values()), 1),
                solver_iterations=solve.get('iterations'), converged=solve.get('converged'), cells=json.loads((case / 'cost.mesh.json').read_text()).get('cells'))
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
