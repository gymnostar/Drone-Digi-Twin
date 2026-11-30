"""Turn sampled runs into the drone wind lookup files, or compare two sampled runs."""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FRAME = ('Turbine frame = SWiFT benchmark local frame: origin on the ground below the rotor centre, '
         'x downstream along the mean wind, z up, y = z cross x. U components are (Ux, Uy, Uz) in that frame.')

COARSE_GROUND_ARTIFACTS = [
    'cellPoint sampling ramps U linearly to the wall value over the first cell, so wind below about one cell '
    'height (13.5 m outside the wake box, 3.4 m inside at level 2) is too slow versus the log law.',
    'Near-ground dips and jumps where the wake refinement box ends (x about 175-210 m, z up to about 10 m), '
    'from hanging-node cellPoint interpolation; not physical.']
GROUND_BAND_ARTIFACTS = [
    'With the 1.69 m ground cells, cellPoint still ramps U to the wall value below the first cell centre '
    '(0.84 m): the z=1 m level is about 13% slower than the log law (z=0..1 m interpolates to the wall zero). '
    'From 2.5 m up the upstream profile is within 1% of the log law.']


def read_run(name):
    """Return axes (x, y, z) and U (nx, ny, nz, 3) with a z=0 no-slip plane, plus the inflow column."""
    case = ROOT/'runs'/name
    folder = max((case/'postProcessing/sampleLookup').iterdir(), key=lambda p: float(p.name))
    data = np.loadtxt(folder/'lookup_U.xy')
    axes = [np.unique(np.round(data[:, i], 6)) for i in range(3)]
    U = np.full((*map(len, axes), 3), np.nan)
    index = [np.searchsorted(axis, np.round(data[:, i], 6)) for i, axis in enumerate(axes)]
    U[tuple(index)] = data[:, 3:6]
    # The ground is a no-slip wall, so its boundary value is exactly zero.
    z = np.concatenate([[0.], axes[2]])
    U = np.concatenate([np.zeros((*U.shape[:2], 1, 3)), U], axis=2)
    inflow = np.loadtxt(folder/'inflow_U.xy')
    return dict(x=axes[0], y=axes[1], z=z, U=U, inflow_z=inflow[:, 2], inflow_U=inflow[:, 3:6],
                sample_time=float(folder.name), missing=int(np.isnan(U).any(-1).sum()))


def export(name, out):
    params = json.loads((ROOT/'runs'/name/'parameters.json').read_text())
    run = read_run(name)
    metrics = ROOT/'results'/name/'metrics.json'
    lidar = None
    if metrics.exists():
        summary = json.loads(metrics.read_text())['primary_ensemble_mean_accuracy']
        lidar = dict(RMSE_m_s=summary['RMSE_m_s'], bias_m_s=summary['bias_m_s'])
    commit = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True, capture_output=True).stdout.strip()
    meta = dict(hub_speed_m_s=params['Uhub_m_s'], roughness_z0_m=params['z0_m'], ustar_m_s=params['ustar_m_s'],
                Ct=params['Ct'], Cp=params['Cp'], mesh_level=params['refinement_level'],
                smallest_wake_cell_m=params['smallest_wake_cell_m'], closure=params['closure'], run=name,
                sample_iteration=run['sample_time'], rotor_D_m=params['rotor_D_m'], hub_m=[0., 0., params['hub_m']],
                frame=FRAME, interpolation='OpenFOAM cellPoint sampling; z=0 plane is the no-slip wall value',
                cfd_box_m=params['domain_bounds_m'], lidar_comparison=lidar, source_commit=commit,
                inflow='Column at x=-132.5 m, y=0 (2.5 m inside the inlet), z=0.5..161.5 m',
                limitations=params['model_limitations'],
                ground_band=params.get('ground_band'),
                known_artifacts=GROUND_BAND_ARTIFACTS if params.get('ground_band') else COARSE_GROUND_ARTIFACTS)
    out.mkdir(parents=True, exist_ok=True)
    path = out/f'U{params["Uhub_m_s"]:04.1f}.npz'
    f32 = lambda a: np.asarray(a, dtype=np.float32)
    np.savez_compressed(path, x=f32(run['x']), y=f32(run['y']), z=f32(run['z']), U=f32(run['U']),
                        inflow_z=f32(run['inflow_z']), inflow_U=f32(run['inflow_U']), meta=json.dumps(meta))
    print(json.dumps(dict(file=str(path), bytes=path.stat().st_size, shape=run['U'].shape, missing=run['missing'])))


def compare(coarse, reference, hub):
    a, b = read_run(coarse), read_run(reference)
    band = (b['z'] >= 5) & (b['z'] <= 80)
    diff = (a['U']-b['U'])[:, :, band]
    norm = np.linalg.norm(diff, axis=-1)
    rmse = float(np.sqrt(np.nanmean(norm**2)))
    worst = np.unravel_index(np.nanargmax(norm), norm.shape)
    result = dict(vector_RMSE_m_s=rmse, vector_RMSE_over_hub=rmse/hub, p95_m_s=float(np.nanpercentile(norm, 95)),
                  max_m_s=float(np.nanmax(norm)),
                  max_at_m=[float(b['x'][worst[0]]), float(b['y'][worst[1]]), float(b['z'][band][worst[2]])])
    # Where the difference lives: RMSE by height and by downstream band.
    result['RMSE_by_height_m_s'] = {f'{z:g}': float(np.sqrt(np.nanmean(norm[:, :, k]**2)))
                                    for k, z in enumerate(b['z'][band])}
    edges = [-135, -27, 27, 175.5, 405]
    result['RMSE_by_x_band_m_s'] = {f'{lo}..{hi}': float(np.sqrt(np.nanmean(norm[(b['x'] >= lo) & (b['x'] < hi)]**2)))
                                    for lo, hi in zip(edges, edges[1:])}
    wake = (np.abs(b['y']) <= 40.5)
    result['RMSE_wake_box_m_s'] = float(np.sqrt(np.nanmean(norm[(b['x'] >= -27) & (b['x'] <= 175.5)][:, wake]**2)))
    print(json.dumps(result, indent=1))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('runs', nargs='+')
    p.add_argument('--out', type=Path, default=ROOT/'lookup')
    p.add_argument('--compare', action='store_true', help='Compare the first run with the second on the lookup grid')
    p.add_argument('--hub', type=float, default=8.7)
    args = p.parse_args()
    if args.compare:
        compare(*args.runs, args.hub)
    else:
        for run in args.runs:
            export(run, args.out)
