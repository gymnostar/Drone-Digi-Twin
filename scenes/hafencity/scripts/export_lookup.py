"""Export a converged HafenCity run as a regular-grid wind lookup in the city frame.

Usage:
    .venv/bin/python scenes/hafencity/scripts/export_lookup.py --run ms-m1 --from-deg 110 \
        --out scenes/hafencity/lookup/ms-m1/D110.npz [--frame-rotation-deg 0]

Samples the latest written U of the run (OpenFOAM `sets`, type cloud, cellPoint interpolation, in Docker) at
x 3600-5100, y 600-1900, z 0-130 m, spacing 5 m, and stores U in city-frame components (NaN where the point lies
inside a solid or outside the mesh) plus a solid mask from the run's height2m.npy.

Frame rotation. A run for another wind direction may be built in a domain rotated by phi = --frame-rotation-deg
(counter-clockwise about the vertical axis through the grid centre, seen from above in the city frame): a city-frame
point p is at  p_run = c + R(phi)(p - c)  in the run, and a run-frame vector v is  R(-phi) v  in the city frame.
The points are rotated before sampling and the velocities rotated back afterwards. phi = 0 for the existing 110 deg runs.

Atlas runs (prepare.py --from-deg) carry a `turntable` block in parameters.json: phi = city_to_run_rotation_deg and the
rotation centre is the turntable centre (not the grid centre); height2m.npy is then in the run frame.  Both are read from
there unless --frame-rotation-deg / --rotation-centre are given.  Runs without that block behave as before.
"""
import argparse
import datetime
import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import run as foamrun  # noqa: E402  (run.py itself is untouched; stage added below)

X_RANGE, Y_RANGE, Z_RANGE, STEP = (3600., 5100.), (600., 1900.), (0., 130.), 5.
U_REF, Z_REF = 10.0, 54.75
HEIGHT_X0, HEIGHT_Y0, HEIGHT_CELL = 3300., 400., 2.


def rot2(deg):
    a = math.radians(deg)
    return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])


def city_to_run_points(p, phi_deg, centre):
    """Rotate city-frame points (N,3) into the frame of a run rotated by phi_deg about `centre` (x, y)."""
    p = np.array(p, dtype=float)
    c = np.asarray(centre, float)
    p[:, :2] = c + (p[:, :2] - c) @ rot2(phi_deg).T
    return p


def run_to_city_vectors(v, phi_deg):
    """Rotate run-frame vectors (N,3) back into the city frame (inverse of rotating by phi)."""
    v = np.array(v, dtype=float)
    v[:, :2] = v[:, :2] @ rot2(-phi_deg).T
    return v


def grid_axes():
    ax = lambda r: np.arange(r[0], r[1] + STEP / 2, STEP)
    return ax(X_RANGE), ax(Y_RANGE), ax(Z_RANGE)


def solid_mask(height, x, y, z, phi_deg=0.0, centre=(0., 0.)):
    """Solid mask on the city-frame grid; `height` is in the run frame (phi_deg = rotation city -> run about `centre`)."""
    gx, gy = np.meshgrid(x, y, indexing='ij')
    if phi_deg:
        c = np.asarray(centre, float)
        q = np.column_stack([gx.ravel(), gy.ravel()]) - c
        q = c + q @ rot2(phi_deg).T
        gx, gy = q[:, 0].reshape(gx.shape), q[:, 1].reshape(gy.shape)
    ix = np.clip(np.floor((gx - HEIGHT_X0) / HEIGHT_CELL).astype(int), 0, height.shape[1] - 1)
    iy = np.clip(np.floor((gy - HEIGHT_Y0) / HEIGHT_CELL).astype(int), 0, height.shape[0] - 1)
    h = height[iy, ix]                                 # (nx, ny)
    return z[None, None, :] < h[:, :, None]


def rotation_from_params(params, phi=None, centre=None):
    """(phi_deg, centre or None) for a run: explicit arguments win, then the run's `turntable` block, then 0 / None."""
    t = params.get('turntable')
    if phi is None:
        phi = t['city_to_run_rotation_deg'] if t else 0.0
    if centre is None and t:
        centre = tuple(t['centre_xy'])
    return phi, centre


def foam_dict(sets):
    body = ''.join(f'\n {name} {{type cloud; axis xyz; points (' + ' '.join(f'({a:.8g} {b:.8g} {c:.8g})' for a, b, c in pts) + ');}'
                   for name, pts in sets)
    return ('FoamFile { version 2.0; format ascii; class dictionary; object lookupSample; }\n'
            'type sets; libs (sampling); writeControl writeTime; interpolationScheme cellPoint; setFormat raw; fields (U);\n'
            f'sets ({body}\n);\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--from-deg', type=float, required=True)
    ap.add_argument('--frame-rotation-deg', type=float, default=None, help='default: from the run (turntable block) else 0')
    ap.add_argument('--rotation-centre', type=float, nargs=2, metavar=('X', 'Y'), default=None,
                    help='default: turntable centre from the run, else the grid centre')
    ap.add_argument('--out', required=True)
    ap.add_argument('--cpus', type=int, default=4)
    ap.add_argument('--memory', default='4g')
    a = ap.parse_args()
    t_start = time.perf_counter()
    case = ROOT / 'runs' / a.run
    x, y, z = grid_axes()
    nx, ny, nz = len(x), len(y), len(z)
    gx, gy = np.meshgrid(x, y, indexing='ij')
    params = json.loads((case / 'parameters.json').read_text())
    if 'turntable' in params and params['turntable']['from_deg'] != a.from_deg:
        sys.exit(f"--from-deg {a.from_deg:g} does not match the run's from_deg {params['turntable']['from_deg']:g}")
    phi, centre = rotation_from_params(params, a.frame_rotation_deg, a.rotation_centre)
    if centre is None:
        centre = (x.mean(), y.mean())
    sets, order = [], []
    for k, zk in enumerate(z):
        pts = np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, zk)])
        sets.append((f'z{k:02d}', city_to_run_points(pts, phi, centre)))
    (case / 'system/lookupSample').write_text(foam_dict(sets))
    stage = f'lk-{a.from_deg:g}'
    foamrun.STAGES[stage] = ('postProcess -func lookupSample -latestTime > log.lookupSample 2>&1', 3600)
    (case / f'cost.{stage}.json').unlink(missing_ok=True)
    t_docker = time.perf_counter()
    foamrun.run(a.run, stage, a.cpus, a.memory)
    docker_s = time.perf_counter() - t_docker
    out_dir = case / 'postProcessing/lookupSample'
    t_name = max((p.name for p in out_dir.iterdir()), key=float)
    U = np.full((nx, ny, nz, 3), np.nan, dtype=np.float32)
    inv = rot2(-phi)
    for k, (name, pts) in enumerate(sets):
        f = out_dir / t_name / f'{name}_U.xy'
        d = np.loadtxt(f, ndmin=2)
        if d.size == 0:
            continue
        # match returned points to grid nodes through their (rotated back) city-frame x, y
        p = run_to_city_vectors(np.column_stack([d[:, :2] - np.asarray(centre), np.zeros(len(d))]), phi)[:, :2] + np.asarray(centre)
        ix = np.rint((p[:, 0] - x[0]) / STEP).astype(int)
        iy = np.rint((p[:, 1] - y[0]) / STEP).astype(int)
        v = d[:, 3:6].copy()
        v[:, :2] = v[:, :2] @ inv.T
        U[ix, iy, k] = v
    height = np.load(case / 'height2m.npy')
    solid = solid_mask(height, x, y, z, phi, centre)
    U[solid] = np.nan
    cells = int(re.search(r'cells:\s+(\d+)', (case / 'log.checkMesh').read_text())[1])
    commit = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', '--short', 'HEAD'], text=True, capture_output=True).stdout.strip()
    meta = dict(run=a.run, from_deg=a.from_deg, frame_rotation_deg=phi, rotation_centre=list(centre), U_ref=U_REF, z_ref=Z_REF,
                mesh_cells=cells, sample_time=float(t_name), git_commit=commit, date=datetime.datetime.now().isoformat(timespec='seconds'),
                grid=dict(x=list(X_RANGE), y=list(Y_RANGE), z=list(Z_RANGE), step=STEP), inflow_fit=params.get('inflow_fit'),
                frame='city frame (PALM): +x bearing 290, +y bearing 200, z up; U in city-frame components',
                sampling='OpenFOAM v2306 sets type cloud, cellPoint', docker_seconds=docker_s)
    t = params.get('turntable')
    if t:
        meta['turntable'] = t
    extra = {}
    if t:                                              # grid nodes inside the turntable disc (outside it the city is absent)
        extra['in_disc'] = np.hypot(gx - centre[0], gy - centre[1]) <= t['radius_m']
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, x=x.astype(np.float32), y=y.astype(np.float32), z=z.astype(np.float32), U=U, solid=solid, meta=json.dumps(meta),
                        **extra)
    nan = np.isnan(U[..., 0])
    print(json.dumps(dict(out=str(out), shape=list(U.shape), nan_fraction=float(nan.mean()), solid_fraction=float(solid.mean()),
                          nan_not_solid_fraction=float((nan & ~solid).mean()), docker_seconds=docker_s,
                          total_seconds=time.perf_counter() - t_start), indent=1))
    # temporary sampling output is regenerable; keep the run directory as it was
    (case / 'system/lookupSample').unlink()
    import shutil
    shutil.rmtree(out_dir)
    (case / f'cost.{stage}.json').rename(Path(out).with_suffix('.cost.json'))


if __name__ == '__main__':
    main()
