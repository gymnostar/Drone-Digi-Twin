"""Figures for the mesh study (DECISIONS.md #7, #19).

Usage: python3 windtiles/plot_meshstudy.py <out dir>
  meshstudy_maps.png    one dense tile at 30 m: wind speed at 4, 2, 1 m and the 2 m − 1 m difference
  meshstudy_planes.png  RMS difference to the finest mesh per plane, per tile, for 4 m and 2 m (rule line at 5 %)
  meshstudy_cost.png    cells and minutes per run vs wall cell size
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
W = HERE / 'data/wind'
plt.rcParams.update({'figure.facecolor': '#0b1220', 'axes.facecolor': '#0a1020', 'text.color': '#e6edf7',
                     'axes.labelcolor': '#93a4bf', 'xtick.color': '#93a4bf', 'ytick.color': '#93a4bf',
                     'axes.edgecolor': '#22314f', 'font.size': 10})
PL = (15, 30, 45, 60)


def load(t, h):
    f = W / f'ms_{t}_h{h:g}.npz'
    return np.load(f)['wind'] if f.exists() else None


def maps(out, t='grid_0083', k=1):
    ws = {h: load(t, h) for h in (4, 2, 1)}
    surf = np.load(HERE / f'data/tiles/{t}/height_map.npz')['surface']
    fig, axs = plt.subplots(1, 4, figsize=(17, 4.4), constrained_layout=True)
    for ax, h in zip(axs[:3], (4, 2, 1)):
        sp = np.linalg.norm(ws[h][k, ..., :2], axis=-1)
        im = ax.imshow(sp, origin='lower', cmap='viridis', vmin=0, vmax=1.2)
        ax.contourf(surf >= PL[k], levels=[.5, 1.5], colors=['#64748b'])
        ax.set_title(f'wall cells {h} m', color='#e6edf7'); ax.set_xticks([]); ax.set_yticks([])
    fig.colorbar(im, ax=axs[:3], shrink=.8).set_label('wind speed / U_ref')
    d = np.linalg.norm(ws[2][k, ..., :2] - ws[1][k, ..., :2], axis=-1)
    im2 = axs[3].imshow(d, origin='lower', cmap='magma', vmin=0, vmax=.3)
    axs[3].contourf(surf >= PL[k], levels=[.5, 1.5], colors=['#64748b'])
    axs[3].set_title('|2 m − 1 m|', color='#e6edf7'); axs[3].set_xticks([]); axs[3].set_yticks([])
    fig.colorbar(im2, ax=axs[3], shrink=.8).set_label('difference / U_ref')
    fig.suptitle(f'{t} at {PL[k]} m, wind from the left', color='#e6edf7')
    fig.savefig(out / 'meshstudy_maps.png', dpi=110)


def planes(out, rows):
    tiles = sorted({r['tile'] for r in rows})
    col = dict(zip(tiles, ['#38bdf8', '#4ade80', '#f472b6', '#fbbf24', '#a78bfa', '#f87171']))
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.4), constrained_layout=True, sharey=True)
    for ax, h in zip(axs, (4, 2)):
        for t in tiles:
            ref = min(r['h'] for r in rows if r['tile'] == t)
            a, b = load(t, h), load(t, ref)
            if a is None or b is None or ref == h:
                continue
            v = []
            for k in range(4):
                m = np.isfinite(a[k, ..., 0]) & np.isfinite(b[k, ..., 0])
                v.append(100 * np.sqrt(np.mean(np.sum((a[k][m][:, :2] - b[k][m][:, :2]) ** 2, 1))))
            ax.plot(v, PL, 'o-', color=col[t], label=f'{t} (vs {ref:g} m)')
        ax.axvline(5, color='#e6edf7', ls='--', lw=1); ax.text(5.2, 58, 'rule: 5 %', color='#e6edf7')
        ax.set_title(f'wall cells {h} m vs finest', color='#e6edf7'); ax.set_xlabel('RMS wind difference (% of U_ref)')
        ax.grid(alpha=.15)
    axs[0].set_ylabel('plane height (m)'); axs[0].legend(frameon=False, fontsize=8)
    fig.savefig(out / 'meshstudy_planes.png', dpi=110)


def cost(out, rows):
    fig, ax = plt.subplots(figsize=(7, 4.2), constrained_layout=True)
    for h, col in ((4, '#38bdf8'), (2, '#4ade80'), (1, '#f472b6')):
        r = [x for x in rows if x['h'] == h]
        ax.scatter([x['cells'] / 1e6 for x in r], [x['minutes'] for x in r], color=col, label=f'{h} m', s=40)
    ax.set_xlabel('cells (millions)'); ax.set_ylabel('minutes per run (8 cores, 1 000 iterations)')
    ax.legend(frameon=False); ax.grid(alpha=.15); ax.set_title('Cost on the laptop', color='#e6edf7')
    fig.savefig(out / 'meshstudy_cost.png', dpi=110)


if __name__ == '__main__':
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    rows = json.loads((HERE / 'data/meshstudy.json').read_text())['rows']
    maps(out); planes(out, rows); cost(out, rows)
    print('ok')
