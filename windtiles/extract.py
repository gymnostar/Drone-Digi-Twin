"""Step 2: turn a finished case into one dataset sample, and report its cost and convergence.

Usage: python3 windtiles/extract.py <run name> [--keep]
Writes windtiles/data/wind/<run name>.npz:
    wind      (4, 128, 128, 3) float32  u, v, w / U_ref in the TILE frame, NaN where the point is inside a building
    planes_m  (4,)                      15, 30, 45, 60
    rot       quarter turns used for the run (tile-frame wind direction = run +x turned back by rot)
plus <run name>.json with cells, timings and convergence. Without --keep the case folder is deleted (disk is tight).
"""
import argparse
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from case import HALF, N, PLANES, RUNS, UREF, rot2  # noqa: E402

OUT = HERE / 'data/wind'


def load_planes(case, rot, uref=UREF):
    files = sorted(case.glob('postProcessing/samplePlanes/*/planes_U*.xy'))
    if not files:
        raise FileNotFoundError(f'no sampled planes in {case}')
    d = np.loadtxt(files[-1], ndmin=2)                  # x y z Ux Uy Uz [UMean xyz]; points inside buildings missing
    if d.shape[1] == 9:                                 # use the mean over the last 300 iterations when it exists
        d = d[:, [0, 1, 2, 6, 7, 8]]                    # (a run that converged before averaging started has only U)
    wind = np.full((len(PLANES), N, N, 3), np.nan, np.float32)
    txy = rot2(d[:, :2], -rot)                          # back to the tile frame
    ix = np.rint(txy[:, 0] + HALF - 0.5).astype(int)
    iy = np.rint(txy[:, 1] + HALF - 0.5).astype(int)
    iz = np.searchsorted(PLANES, np.round(d[:, 2], 3))
    uv = rot2(d[:, 3:5], -rot)
    wind[iz, iy, ix, 0], wind[iz, iy, ix, 1], wind[iz, iy, ix, 2] = uv[:, 0] / uref, uv[:, 1] / uref, d[:, 5] / uref
    return wind


def convergence(case, uref=UREF):
    """Largest change of any probe over the last 250 iterations, as a fraction of U_ref."""
    f = sorted(case.glob('postProcessing/probes/*/U'))
    if not f:
        return None
    rows = [l for l in f[-1].read_text().splitlines() if l and not l.startswith('#')]
    t = np.array([float(r.split()[0]) for r in rows])
    v = np.array([[float(x) for x in re.findall(r'\(([^)]*)\)', r)[k].split()] for r in rows
                  for k in range(len(re.findall(r'\(([^)]*)\)', r)))]).reshape(len(rows), -1, 3)
    last = t >= t[-1] - 250
    speed = np.linalg.norm(v, axis=2)
    ok = (speed[-1] > 1e-6) & (speed.max(0) < 1e3)      # probes inside buildings read zero or 1e300 (not found)
    change = np.abs(speed[last][:, ok] - speed[-1, ok]).max() / uref
    log = case / 'log.simpleFoam'
    solver = log.exists() and 'SIMPLE solution converged' in log.read_text()
    # An early stop means every residual reached 1e-7: steady. Then the 250-iteration window would reach back into the
    # start-up transient, so the probe change is not meaningful (it flagged the best-converged runs as unconverged).
    return dict(probe_change_last250=float(change), probes_used=int(ok.sum()), last_iteration=int(t[-1]),
                solver_converged=bool(solver), converged=bool(solver or change < 0.005))


def cells(case):
    t = (case / 'log.checkMesh').read_text()
    m = re.search(r'cells:\s+(\d+)', t)
    return dict(cells=int(m[1]) if m else None, mesh_ok='Mesh OK.' in t)


def main(name, keep=False):
    case = RUNS / name
    params = json.loads((case / 'parameters.json').read_text())
    uref = params['inflow']['Uref']                     # the run's own inflow speed (case.py --uref)
    wind = load_planes(case, params['rot_quarter_turns'], uref)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f'{name}.npz', wind=wind, planes_m=np.array(PLANES), rot=params['rot_quarter_turns'])
    info = dict(params, **cells(case), cost=json.loads((case / 'cost.json').read_text()),
                convergence=convergence(case, uref), valid_fraction=float(np.isfinite(wind[..., 0]).mean()))
    (OUT / f'{name}.json').write_text(json.dumps(info, indent=2) + '\n')
    if not keep:
        shutil.rmtree(case)
    print(json.dumps({k: info[k] for k in ('cells', 'mesh_ok', 'cost', 'convergence', 'valid_fraction')}, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('name')
    p.add_argument('--keep', action='store_true', help='keep the case folder (e.g. to look at the mesh)')
    a = p.parse_args()
    main(a.name, a.keep)
