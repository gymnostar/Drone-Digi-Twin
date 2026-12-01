"""Mesh-independence table from evaluated runs (results/<run>/metrics.json).

Usage: .venv/bin/python scenes/hafencity/scripts/meshstudy.py [ms-m1 ms-m2 ms-m3]

Writes results/meshstudy/table.json and table.png.  Works with two or more runs, coarsest first.
Differences are |dM|/U_ref over the 173 points with U_ref = 10 m/s (the imposed inlet speed, the same
for every mesh); direction change is the mean |d direction| in degrees.
Pre-registered rule: accept the coarser mesh of the finest pair when the RMS medium->fine
change is below 0.02 U_ref (needs three runs; with two runs the rule is reported as pending).
Pre-registered iterative-error limit: max iterative change < 0.005 U_ref.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RMS_LIMIT, ITER_LIMIT = 0.02, 0.005
GROUPS = {'3 m': lambda h: h == 3, '10 m': lambda h: h == 10, '25+ m': lambda h: h >= 25}


def wrap(d):
    return (d + 180.) % 360. - 180.


def summarise(name):
    m = json.loads((ROOT / 'results' / name / 'metrics.json').read_text())
    blk = m['metrics_proxy']
    ph = blk['per_height']
    parts = {k: [p for p in m['points'] if f(p['h'])] for k, f in GROUPS.items()}

    def pooled(pts):
        e = np.array([p['M_cfd_norm_proxy'] - p['M_meas_norm'] for p in pts])
        meas = np.array([p['M_meas_norm'] for p in pts])
        hit = (np.abs(e) <= .25 * np.abs(meas)) | (np.abs(e) <= .05)
        return dict(n=len(e), rmse=float(np.sqrt(np.mean(e ** 2))), bias=float(e.mean()), hit_rate=float(hit.mean()))
    pr = json.loads((ROOT / 'runs' / name / 'parameters.json').read_text()) if (ROOT / 'runs' / name / 'parameters.json').exists() else {}
    mesh, solve = m.get('mesh') or {}, m.get('solve') or {}
    return dict(run=name, base_cell_m=pr.get('base_cell_m'), cells=mesh.get('cells'),
                max_non_orthogonality=mesh.get('max_non_orthogonality'), max_skewness=mesh.get('max_skewness'),
                failed_checks=mesh.get('failed_checks'), iterations=solve.get('iterations'), converged=solve.get('converged'),
                final_residuals=solve.get('final_residuals'), iterative_change=m.get('iterative_change'),
                overall={k: blk['overall'][k] for k in ('rmse', 'bias', 'hit_rate')},
                by_height={k: pooled(v) for k, v in parts.items() if v}), {(p['station'], p['h']): p for p in m['points']}


def pair(a, b):
    ks = sorted(set(a) & set(b))
    dm = np.array([abs(a[k]['M_cfd'] - b[k]['M_cfd']) for k in ks]) / 10.0
    dd = np.array([abs(wrap(a[k]['dir_cfd'] - b[k]['dir_cfd'])) for k in ks])
    return dict(n=len(ks), max_dM_over_Uref=float(dm.max()), rms_dM_over_Uref=float(np.sqrt(np.mean(dm ** 2))),
                mean_abs_ddir_deg=float(dd.mean()))


def main(names):
    rows, pts = zip(*[summarise(n) for n in names])
    pairs = [dict(coarse=names[i], fine=names[i + 1], **pair(pts[i], pts[i + 1])) for i in range(len(names) - 1)]
    if len(names) >= 3:
        last = pairs[-1]
        ok = last['rms_dM_over_Uref'] < RMS_LIMIT
        rule = (f'{last["coarse"]}->{last["fine"]} RMS {last["rms_dM_over_Uref"]:.4f} U_ref '
                f'{"<" if ok else ">="} {RMS_LIMIT}: ' + (f'accept {last["coarse"]}' if ok else f'do not accept {last["coarse"]}; refine further'))
    else:
        rule = f'pending: needs three meshes (have {len(names)})'
    for r in rows:
        ic = r['iterative_change']
        r['iterative_ok'] = None if not ic else bool(ic.get('max_over_U_ref_inlet', 1) < ITER_LIMIT)
    out = dict(rows=rows, pairs=pairs, rule=rule, limits=dict(rms_pair=RMS_LIMIT, iterative_max=ITER_LIMIT))
    d = ROOT / 'results/meshstudy'
    d.mkdir(parents=True, exist_ok=True)
    (d / 'table.json').write_text(json.dumps(out, indent=1) + '\n')

    f = lambda v, p=3: '-' if v is None else f'{v:.{p}f}'
    hdr = ['run', 'base m', 'cells', 'nonorth', 'skew', 'iters', 'iter chg max/mean', 'RMSE', 'bias', 'hit', 'RMSE 3m', 'RMSE 10m', 'RMSE 25+m']
    cells = []
    for r in rows:
        ic = r['iterative_change'] or {}
        bh = r['by_height']
        cells.append([r['run'], f(r['base_cell_m'], 2), str(r['cells']), f(r['max_non_orthogonality'], 1), f(r['max_skewness'], 2),
                      str(r['iterations']), f"{f(ic.get('max_over_U_ref_inlet'), 4)}/{f(ic.get('mean_over_U_ref_inlet'), 4)}",
                      f(r['overall']['rmse']), f(r['overall']['bias']), f(r['overall']['hit_rate'], 2)]
                     + [f(bh.get(k, {}).get('rmse')) for k in GROUPS])
    fig, ax = plt.subplots(figsize=(12, 1.4 + .35 * len(rows)), dpi=110)
    ax.axis('off')
    t = ax.table(cellText=cells, colLabels=hdr, loc='center')
    t.auto_set_font_size(False)
    t.set_fontsize(8)
    t.scale(1, 1.4)
    ax.set_title('; '.join(f'{p["coarse"]}->{p["fine"]}: max {p["max_dM_over_Uref"]:.3f}, RMS {p["rms_dM_over_Uref"]:.3f} U_ref, '
                           f'dir {p["mean_abs_ddir_deg"]:.1f} deg' for p in pairs) + '\n' + rule, fontsize=8)
    fig.savefig(d / 'table.png', bbox_inches='tight')
    plt.close(fig)
    print(json.dumps(dict(pairs=pairs, rule=rule), indent=1))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('runs', nargs='*', default=['ms-m1', 'ms-m2', 'ms-m3'])
    a = p.parse_args()
    import sys
    names = [n for n in a.runs if (ROOT / 'results' / n / 'metrics.json').exists()]
    if len(names) < len(a.runs):
        print('skipping runs without metrics:', [n for n in a.runs if n not in names], file=sys.stderr)
    if len(names) < 2:
        raise SystemExit('need at least two evaluated runs')
    main(names)
