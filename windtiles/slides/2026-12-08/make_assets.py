"""Figures (light style) and numbers.tex for the 8 Dec deck, all from windtiles results.

Run with the windtiles venv:  windtiles/.venv/bin/python windtiles/slides/2026-12-08/make_assets.py
"""
import glob
import json
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.ticker import NullFormatter

HERE = Path(__file__).resolve().parent
WT = HERE.parents[1]
ROOT = WT.parent
sys.path.insert(0, str(WT))
sys.path.insert(0, str(ROOT / 'scenes/planner'))
from dataset import load  # noqa: E402
from energy import power, power_level  # noqa: E402
from model import UNet  # noqa: E402

plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False, 'savefig.bbox': 'tight'})
PL = (15, 30, 45, 60)
N = {}                                                     # LaTeX macros


def tiles():
    shutil.copy(WT / 'data/tiles/overview.png', HERE / 'tiles.png')


def example():
    w = np.load(WT / 'data/wind/ms_downtown_0014_h1.npz')['wind']
    surf = np.load(WT / 'data/tiles/downtown_0014/height_map.npz')['surface']
    fig, axs = plt.subplots(1, 4, figsize=(13, 3.6), constrained_layout=True)
    for k, ax in enumerate(axs):
        im = ax.imshow(np.linalg.norm(w[k, ..., :2], axis=-1), origin='lower', cmap='viridis', vmin=0, vmax=1.2)
        ax.contourf(surf >= PL[k], levels=[.5, 1.5], colors=['#9aa3b2'])
        s = 10
        yy, xx = np.mgrid[s // 2:128:s, s // 2:128:s]
        ax.quiver(xx, yy, w[k, s // 2::s, s // 2::s, 0], w[k, s // 2::s, s // 2::s, 1], color='w', scale=20, width=.004)
        ax.set_title(f'{PL[k]} m'); ax.set_xticks([]); ax.set_yticks([])
    fig.colorbar(im, ax=axs, shrink=.85, label='wind speed / $U_{ref}$')
    fig.savefig(HERE / 'example.png', dpi=150)


def meshstudy():
    ms = json.loads((WT / 'results/meshstudy/meshstudy.json').read_text())['rows']
    two = [r for r in ms if r['h'] == 2]
    N['MsWindLo'], N['MsWindHi'] = f"{100 * min(r['wind_rms_vs_ref'] for r in two):.0f}", f"{100 * max(r['wind_rms_vs_ref'] for r in two):.0f}"
    N['MsEnLo'], N['MsEnHi'] = f"{100 * min(r['energy_worst_vs_ref'] for r in two):.1f}", f"{100 * max(r['energy_worst_vs_ref'] for r in two):.1f}"
    one = [r for r in ms if r['h'] == 1]
    N['MsMinLo'], N['MsMinHi'] = f"{min(r['minutes'] for r in one):.0f}", f"{max(r['minutes'] for r in one):.0f}"
    N['MsCellsHi'] = f"{max(r['cells'] for r in one) / 1e6:.1f}"
    t = 'grid_0083'
    ws = {h: np.load(WT / f'data/wind/ms_{t}_h{h}.npz')['wind'][1] for h in (2, 1)}
    surf = np.load(WT / f'data/tiles/{t}/height_map.npz')['surface']
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.8), constrained_layout=True)
    for ax, (lab, img, cm, vmax) in zip(axs, (('2 m cells', np.linalg.norm(ws[2][..., :2], axis=-1), 'viridis', 1.2),
                                              ('1 m cells', np.linalg.norm(ws[1][..., :2], axis=-1), 'viridis', 1.2),
                                              ('difference', np.linalg.norm(ws[2][..., :2] - ws[1][..., :2], axis=-1), 'magma_r', .3))):
        im = ax.imshow(img, origin='lower', cmap=cm, vmin=0, vmax=vmax)
        ax.contourf(surf >= 30, levels=[.5, 1.5], colors=['#9aa3b2'])
        ax.set_title(lab); ax.set_xticks([]); ax.set_yticks([])
    fig.savefig(HERE / 'mesh_maps.png', dpi=150)
    fig, ax = plt.subplots(figsize=(6, 3.8))
    for r in sorted({r['tile'] for r in ms}):
        a, b = np.load(WT / f'data/wind/ms_{r}_h2.npz')['wind'], np.load(WT / f'data/wind/ms_{r}_h1.npz')['wind']
        v = []
        for k in range(4):
            m = np.isfinite(a[k, ..., 0]) & np.isfinite(b[k, ..., 0])
            v.append(100 * np.sqrt(np.mean(np.sum((a[k][m][:, :2] - b[k][m][:, :2]) ** 2, 1))))
        ax.plot(v, PL, 'o-', label=r.replace('_', ' '))
    ax.axvline(5, color='k', ls='--', lw=1); ax.text(5.2, 57, 'limit 5 %')
    ax.set_xlabel('wind difference 2 m vs 1 m (% of $U_{ref}$)'); ax.set_ylabel('height (m)'); ax.legend(fontsize=8, frameon=False, loc='upper left', bbox_to_anchor=(1.01, 1))
    fig.savefig(HERE / 'mesh_planes.png', dpi=150)


def sweep():
    d = json.loads((WT / 'results/sweep_dev2/sweep.json').read_text())
    rows, base = d['rows'], d['baseline']
    sk = sorted([r for r in rows if r['skips']], key=lambda r: r['params'])
    ns = [r for r in rows if not r['skips']][0]
    b16 = [r for r in sk if r['tag'].startswith('dev_b16')][0]
    N.update(Test=f"{b16['test']:.3f}", Ood=f"{b16['ood']:.3f}", Base=f"{base['test']:.2f}", BaseOod=f"{base['ood']:.2f}",
             NsTest=f"{ns['test']:.3f}", NsWorse=f"{100 * (ns['test'] / b16['test'] - 1):.0f}",
             Ntrain=str(b16['samples']['train']), Nval=str(b16['samples']['val']), Ntest=str(b16['samples']['test']), Nood=str(b16['samples']['ood']),
             Nall=str(sum(b16['samples'].values())), TestMs=f"{0.7:.1f}")
    fig, ax = plt.subplots(figsize=(6.2, 3.9))
    ax.plot([r['params'] for r in sk], [r['test'] for r in sk], 'o-', label='test maps')
    ax.plot([r['params'] for r in sk], [r['ood'] for r in sk], 'o-', label='unseen layouts')
    ax.plot(ns['params'], ns['test'], 'x', color='C0', ms=10, mew=2, label='no skips (test)')
    ax.axhline(base['test'], color='gray', ls='--', lw=1); ax.text(sk[0]['params'], base['test'] + .004, 'ignore the buildings', color='gray')
    ax.set_xscale('log'); ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks([1e5, 3e5, 1e6, 3e6]); ax.set_xticklabels(['0.1 M', '0.3 M', '1 M', '3 M'])
    ax.set_xlabel('parameters'); ax.set_ylabel('wind error / $U_{ref}$'); ax.set_ylim(0, .24)
    ax.legend(frameon=False)
    fig.savefig(HERE / 'sweep.png', dpi=150)


def datascale():
    d = json.loads((WT / 'results/sweep_dev/datascale.json').read_text())
    N.update(DsTwenty=f"{d['test'][0]:.3f}", DsEighty=f"{d['test'][-1]:.3f}")
    fig, ax = plt.subplots(figsize=(5.8, 3.7))
    ax.plot(d['n'], d['test'], 'o-', label='test maps'); ax.plot(d['n'], d['ood'], 'o-', label='unseen layouts')
    ax.set_xscale('log'); ax.xaxis.set_minor_formatter(NullFormatter()); ax.set_xticks(d['n']); ax.set_xticklabels(d['n'])
    ax.set_xlabel('training maps'); ax.set_ylabel('wind error / $U_{ref}$'); ax.set_ylim(0, .15); ax.legend(frameon=False)
    fig.savefig(HERE / 'datascale.png', dpi=150)


def prediction():
    tag = 'dev_b16_d4_s0'
    cfg = json.loads((WT / 'data/models' / tag / 'metrics.json').read_text())['config']
    m = UNet(base=cfg['base'], depth=cfg['depth'], skips=not cfg['no_skips'])
    m.load_state_dict(torch.load(WT / 'data/models' / tag / 'model.pt', map_location='cpu')); m.eval()
    man = set(json.loads((WT / 'data/models/dev_manifest.json').read_text()))
    X, Y, M, names = load('dev_', man)['ood']
    with torch.no_grad():
        P = m(torch.from_numpy(X)).numpy()
    err = [np.sqrt((((P[i] - Y[i]) ** 2) * M[i]).sum() / M[i].sum()) for i in range(len(X))]
    i = int(np.argsort(err)[len(err) // 2])
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.8), constrained_layout=True)
    air = M[i, 0] > 0
    for ax, (lab, img) in zip(axs, (('CFD', np.hypot(Y[i, 0], Y[i, 1])), ('network', np.hypot(P[i, 0], P[i, 1])),
                                    ('difference', np.hypot(P[i, 0] - Y[i, 0], P[i, 1] - Y[i, 1])))):
        ax.imshow(np.where(air, img, np.nan), origin='lower', cmap='magma_r' if lab == 'difference' else 'viridis',
                  vmin=0, vmax=.4 if lab == 'difference' else 1.1)
        ax.set_facecolor('#9aa3b2'); ax.set_title(f'{lab}, 15 m'); ax.set_xticks([]); ax.set_yticks([])
    N['PredTile'] = names[i].replace('dev_', '').rsplit('_r', 1)[0].replace('_', ' ')
    fig.savefig(HERE / 'prediction.png', dpi=150)


def altitude():
    """Energy per metre with the CFD wind vs a uniform wind, over legal street cells (no building below)."""
    U, heads = 8.0, [np.array(h, float) for h in ((1, 0), (-1, 0), (0, 1), (0, -1))]
    res = {}
    for f in sorted(glob.glob(str(WT / 'data/wind/dev_*.npz'))):
        j = json.loads(Path(f).with_suffix('.json').read_text())
        hm = np.load(WT / f'data/tiles/{j["tile"]}/height_map.npz')
        street = (hm['surface'] - hm['terrain']) < 0.5
        w = np.load(f)['wind']
        res.setdefault('street', []).append(street.mean())
        for k, z in enumerate(PL):
            m = street & np.isfinite(w[k, ..., 0])
            wk = w[k][m] * U
            mean = wk.mean(0)
            for V in (3.0, 10.0):
                for h in heads:
                    e = power(np.linalg.norm(h * V - wk[:, :2], axis=1), -wk[:, 2]) / V
                    res.setdefault((z, V), []).append(np.abs(e / (power(np.linalg.norm(h * V - mean[:2]), 0) / V) - 1))
    med = {k: 100 * np.median(np.concatenate(v)) for k, v in res.items() if k != 'street'}
    p90 = {k: 100 * np.percentile(np.concatenate(v), 90) for k, v in res.items() if k != 'street'}
    N['Street'] = f"{100 * np.mean(res['street']):.0f}"
    for z, name in zip(PL, ('Fifteen', 'Thirty', 'Fortyfive', 'Sixty')):
        N[f'Alt{name}Slow'], N[f'Alt{name}Fast'] = f'{med[(z, 3.0)]:.1f}', f'{med[(z, 10.0)]:.1f}'
        N[f'Alt{name}SlowP'] = f'{p90[(z, 3.0)]:.0f}'
    fig, ax = plt.subplots(figsize=(6, 3.6))
    y = np.arange(4)
    ax.barh(y + .2, [med[(z, 3.0)] for z in PL], .38, label='slow, 3 m/s')
    ax.barh(y - .2, [med[(z, 10.0)] for z in PL], .38, label='normal, 10 m/s')
    ax.set_yticks(y); ax.set_yticklabels([f'{z} m' for z in PL]); ax.set_xlabel('energy: CFD wind vs uniform wind (median, %)')
    ax.legend(frameon=False)
    fig.savefig(HERE / 'altitude.png', dpi=150)
    e10, e3 = power_level(10) / 10 * 128, power_level(3) / 3 * 128
    N['CrossFast'], N['CrossSlow'] = f'{e10 / 1e3:.1f}', f'{e3 / 1e3:.1f}'
    N['SaveSlowJ'] = f"{e3 * med[(15, 3.0)] / 100:.0f}"


if __name__ == '__main__':
    tiles(); example(); meshstudy(); sweep(); datascale(); prediction(); altitude()
    N['Ntiles'] = str(len(glob.glob(str(WT / 'data/wind/dev_*.npz'))))
    (HERE / 'numbers.tex').write_text('% generated by make_assets.py\n' + ''.join(
        f'\\newcommand{{\\{k}}}{{{v}}}\n' for k, v in sorted(N.items())))
    print(json.dumps(N, indent=1))
