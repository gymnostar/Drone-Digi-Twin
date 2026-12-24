"""Compare sampled CFD winds with the HafenCity wind-tunnel means (WR110).

Usage (needs numpy + matplotlib, e.g. the repo .venv):
    .venv/bin/python reference/hafencity/scripts/evaluate.py --name ref1

Reads runs/<name>/postProcessing/sampleStations (run.py sample) and
data/raw/wind_tunnel/Windkanalergebnisse.txt; writes results/<name>/metrics.json,
scatter.png and profiles.png.  M is the horizontal mean speed, normalised by U_ref:
  proxy      CFD speed at the INFLOW proxy (x = 3400, y of the tunnel INFLOW station), 50 m above quay
  proxy097   same / 0.97 (the tunnel inflow profile has M/U_ref = 0.97 at 50 m)
  inlet      the imposed inlet speed at 54.75 m (10 m/s)
Hit rate: |dM| <= 0.25 M_meas or <= 0.05 (VDI 3783-9 style).  Directions use the PALM
convention (u along +x, v along +y of the rotated frame, rotation 200 deg).
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
UREF_INLET = 10.0


def wind_dir(u, v, rot=200.):
    return (np.degrees(np.arctan2(u, v)) + 180. + rot) % 360.


def load_tunnel():
    out, zone = {}, None
    for line in (ROOT / 'data/raw/wind_tunnel/Windkanalergebnisse.txt').read_text().splitlines():
        if line.startswith('ZONE'):
            zone = line.split('WK_')[1].split('"')[0].strip()
        elif zone and line.strip() and not line.startswith('VARIABLES'):
            c = [float(t) for t in line.split()]
            out[(zone, c[2])] = dict(M=c[3], U=c[4], V=c[5], DD=c[12], Mn=c[14], Un=c[15], Vn=c[16])
    return out


def load_samples(case):
    """Return [(time, {(x, y, z): (Ux, Uy, Uz)})], oldest first (run.py sample writes the last two written times)."""
    files = sorted((case / 'postProcessing/sampleStations').glob('*/stations*.xy'), key=lambda f: float(f.parent.name))
    if not files:
        raise FileNotFoundError('No sampled data: run `run.py sample` first.')
    out = []
    for f in files[-2:]:
        rows = np.loadtxt(f)                        # x y z k Ux Uy Uz
        out.append((float(f.parent.name), {(round(r[0], 2), round(r[1], 2), round(r[2], 2)): r[4:] for r in rows}))
    return out


def read_cost(case, stage):
    f = case / f'cost.{stage}.json'
    return json.loads(f.read_text()) if f.exists() else {}


def stats(err, meas, cdir):
    if not len(err):
        return None
    hit = (np.abs(err) <= 0.25 * np.abs(meas)) | (np.abs(err) <= 0.05)
    return dict(n=int(len(err)), rmse=float(np.sqrt(np.mean(err ** 2))), bias=float(np.mean(err)),
                hit_rate=float(np.mean(hit)), mean_abs_dir_diff_deg=float(np.mean(np.abs(cdir))))


def main(name):
    case = ROOT / 'runs' / name
    res = ROOT / 'results' / name
    res.mkdir(parents=True, exist_ok=True)
    meta = json.loads((case / 'stations.json').read_text())
    tunnel, runs = load_tunnel(), load_samples(case)
    samples = runs[-1][1]
    cfd = {}
    for m in meta:
        s = samples.get((round(m['x'], 2), round(m['y'], 2), round(m['z'], 2)))
        cfd[(m['station'], m['h'])] = None if s is None else s
    refs = {}
    p50 = cfd.get(('INFLOW_PROXY', 50.))
    refs['proxy'] = float(np.hypot(p50[0], p50[1])) if p50 is not None else None
    refs['proxy097'] = refs['proxy'] / 0.97 if refs['proxy'] else None
    refs['inlet'] = UREF_INLET
    pts, missing = [], []
    for m in meta:
        key = (m['station'], m['h'])
        if m['station'].startswith('INFLOW'):
            continue
        s = cfd[key]
        if s is None:
            missing.append(key)
            continue
        t = tunnel[key]
        mc, cdir = float(np.hypot(s[0], s[1])), float(wind_dir(s[0], s[1]))
        d = (cdir - t['DD'] + 180.) % 360. - 180.
        pts.append(dict(station=m['station'], h=m['h'], M_meas_norm=t['Mn'], M_meas=t['M'], M_cfd=mc,
                        dir_meas=t['DD'], dir_cfd=cdir, dir_diff=float(d), 
                        **{f'M_cfd_norm_{r}': mc / v for r, v in refs.items() if v}))
    out = dict(run=name, n_points=len(pts), missing=[list(k) for k in missing], U_ref=refs,
               note='M and U are horizontal means; heights above quay level (z_cfd = h + 4.75 m).')
    h = np.array([p['h'] for p in pts])
    meas = np.array([p['M_meas_norm'] for p in pts])
    ddir = np.array([p['dir_diff'] for p in pts])
    for r in refs:
        if not refs[r]:
            continue
        c = np.array([p[f'M_cfd_norm_{r}'] for p in pts])
        err = c - meas
        blk = dict(overall=stats(err, meas, ddir), below_25m=stats(err[h < 25], meas[h < 25], ddir[h < 25]),
                   from_25m=stats(err[h >= 25], meas[h >= 25], ddir[h >= 25]),
                   per_height={f'{hh:g}': stats(err[h == hh], meas[h == hh], ddir[h == hh]) for hh in sorted(set(h))})
        by = {}
        for p, e, dd in zip(pts, err, ddir):
            by.setdefault(p['station'], []).append((e, dd))
        worst = sorted(by.items(), key=lambda kv: -np.sqrt(np.mean([e * e for e, _ in kv[1]])))[:5]
        blk['worst_stations'] = [dict(station=s, rmse=float(np.sqrt(np.mean([e * e for e, _ in v]))),
                                      bias=float(np.mean([e for e, _ in v])),
                                      mean_abs_dir_diff_deg=float(np.mean([abs(d) for _, d in v]))) for s, v in worst]
        out[f'metrics_{r}'] = blk
    # iterative change: |M(last written time) - M(previous written time)| / U_ref over the 173 points
    iterative = None
    if len(runs) == 2:
        prev = runs[0][1]
        dm = []
        for m in meta:
            if m['station'].startswith('INFLOW'):
                continue
            k = (round(m['x'], 2), round(m['y'], 2), round(m['z'], 2))
            if k in samples and k in prev:
                dm.append(abs(np.hypot(*samples[k][:2]) - np.hypot(*prev[k][:2])))
        dm = np.array(dm)
        for r in ('proxy', 'inlet'):
            if refs[r]:
                iterative = iterative or dict(times=[runs[0][0], runs[1][0]], n=len(dm))
                iterative[f'max_over_U_ref_{r}'] = float(dm.max() / refs[r])
                iterative[f'mean_over_U_ref_{r}'] = float(dm.mean() / refs[r])
        if iterative:
            iterative['accept_max_below_0.005'] = bool(iterative.get('max_over_U_ref_proxy', iterative.get('max_over_U_ref_inlet')) < 0.005)
    out['iterative_change'] = iterative
    cm, cs = read_cost(case, 'mesh'), read_cost(case, 'solve')
    out['mesh'] = {k: cm.get(k) for k in ('cells', 'max_non_orthogonality', 'max_skewness', 'max_aspect_ratio', 'failed_checks', 'mesh_ok')}
    out['mesh'].update(wall_seconds=cm.get('elapsed_wall_seconds'), peak_memory_bytes=cm.get('peak_cgroup_memory_bytes'))
    out['solve'] = {k: cs.get(k) for k in ('iterations', 'converged', 'final_residuals')}
    out['solve'].update(wall_seconds=cs.get('elapsed_wall_seconds'), peak_memory_bytes=cs.get('peak_cgroup_memory_bytes'),
                        cpu_limit=cs.get('container_cpu_limit'), memory_limit=cs.get('container_memory_limit'))
    out['sampled_times'] = [t for t, _ in runs]
    out['points'] = pts
    (res / 'metrics.json').write_text(json.dumps(out, indent=1) + '\n')

    # figures use the 'proxy' normalisation (spec definition) when available, else the inlet speed
    r = 'proxy' if refs['proxy'] else 'inlet'
    c = np.array([p[f'M_cfd_norm_{r}'] for p in pts])
    fig, ax = plt.subplots(figsize=(4.6, 4.4), dpi=110)
    sc = ax.scatter(meas, c, c=h, s=14, cmap='viridis')
    top = max(meas.max(), c.max()) * 1.05
    ax.plot([0, top], [0, top], 'k-', lw=.8)
    ax.fill_between([0, top], [0, top * .75], [0, top * 1.25], color='0.85', zorder=0)
    ax.set(xlim=(0, top), ylim=(0, top), xlabel='tunnel M / U_ref', ylabel=f'CFD M / U_ref ({r})')
    fig.colorbar(sc, label='height above quay [m]')
    ax.set_title(f'{name}: {len(pts)} points, RMSE {out["metrics_" + r]["overall"]["rmse"]:.3f}', fontsize=9)
    fig.tight_layout()
    fig.savefig(res / 'scatter.png')
    plt.close(fig)
    show = ['FG1_01', 'FG1_05', 'FG1_10', 'FG1_15', 'FG1_20', 'FG1_25']
    fig, axs = plt.subplots(1, 6, figsize=(11, 3.6), dpi=100, sharey=True)
    for a, s in zip(axs, show):
        q = [p for p in pts if p['station'] == s]
        a.plot([p['M_meas_norm'] for p in q], [p['h'] for p in q], 'ko-', ms=3, label='tunnel')
        a.plot([p[f'M_cfd_norm_{r}'] for p in q], [p['h'] for p in q], 'rs--', ms=3, label='CFD')
        a.set_title(s, fontsize=9)
        a.set_xlabel('M / U_ref')
        a.grid(alpha=.3)
    axs[0].set_ylabel('height above quay [m]')
    axs[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(res / 'profiles.png')
    plt.close(fig)
    print(json.dumps({k: v for k, v in out.items() if k != 'points'}, indent=1))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--name', required=True)
    main(p.parse_args().name)
