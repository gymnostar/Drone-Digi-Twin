"""Figures for one finished case: wind on the 4 drone planes, and the mesh around the tile.

Usage: python3 windtiles/plot_sample.py <run name> <out dir>
Needs data/wind/<run>.npz (extract.py). The mesh figure also needs the case folder (extract.py --keep).
"""
import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from case import RUNS, TILES  # noqa: E402

plt.rcParams.update({'figure.facecolor': '#0b1220', 'axes.facecolor': '#0a1020', 'text.color': '#e6edf7',
                     'axes.labelcolor': '#93a4bf', 'xtick.color': '#93a4bf', 'ytick.color': '#93a4bf',
                     'axes.edgecolor': '#22314f', 'font.size': 10})


def wind_planes(name, out):
    d = np.load(HERE / f'data/wind/{name}.npz')
    info = json.loads((HERE / f'data/wind/{name}.json').read_text())
    surf = np.load(TILES / info['tile'] / 'height_map.npz')['surface']
    w = d['wind']
    fig, axs = plt.subplots(1, 4, figsize=(17, 4.6), constrained_layout=True)
    for k, ax in enumerate(axs):
        sp = np.linalg.norm(w[k, ..., :2], axis=-1)
        im = ax.imshow(sp, origin='lower', extent=(-64, 64, -64, 64), cmap='viridis', vmin=0, vmax=1.3)
        ax.contourf(np.linspace(-63.5, 63.5, 128), np.linspace(-63.5, 63.5, 128), surf >= d['planes_m'][k],
                    levels=[.5, 1.5], colors=['#64748b'])
        s = 8
        yy, xx = np.mgrid[-63.5:64:s, -63.5:64:s]
        ax.quiver(xx, yy, w[k, s // 2::s, s // 2::s, 0], w[k, s // 2::s, s // 2::s, 1], color='white', scale=18, width=.004)
        ax.set_title(f'{d["planes_m"][k]:g} m above ground', color='#e6edf7')
        ax.set_xticks([]); ax.set_yticks([])
    cb = fig.colorbar(im, ax=axs, shrink=.85)
    cb.set_label('horizontal wind speed / U_ref (10 m/s at 60 m)')
    fig.suptitle(f'{info["tile"]}: wind from the west, wall cells {info["h_m"]:g} m (grey = inside a building)', color='#e6edf7')
    fig.savefig(out / f'{name}_planes.png', dpi=110)


def read_field(path):
    t = path.read_text()
    m = re.search(r'internalField\s+nonuniform\s+List<(\w+)>\s*\n?(\d+)\s*\n?\(', t)
    n, start = int(m[2]), m.end()
    body = t[start:t.index('\n)', start)]
    if m[1] == 'vector':
        return np.array(re.findall(r'\(([^)]*)\)', body), dtype=object).astype(str).tolist(), n
    return np.array(body.split(), float), n


def mesh_slice(name, out):
    case = RUNS / name
    tc = (case / '0/C').read_text()
    m = re.search(r'internalField\s+nonuniform\s+List<vector>\s*\n?(\d+)\s*\n?\(', tc)
    n = int(m[1])
    C = np.array(re.findall(r'\(([-\d.e+]+) ([-\d.e+]+) ([-\d.e+]+)\)', tc[m.end():])[:n], float)
    V, _ = read_field(case / '0/V')
    size = np.cbrt(V)
    p = json.loads((case / 'parameters.json').read_text())
    fig, axs = plt.subplots(2, 1, figsize=(15, 9), constrained_layout=True,
                            gridspec_kw=dict(height_ratios=[1.35, 1]))
    sel = np.abs(C[:, 1]) < size / 2 + .01                # vertical slice through y = 0
    sc = axs[0].scatter(C[sel, 0], C[sel, 2], c=size[sel], s=np.clip(size[sel] ** 2 * .9, .3, 60), marker='s',
                        cmap='plasma_r', vmin=0, vmax=16, linewidths=0)
    axs[0].set_aspect('equal'); axs[0].set_xlabel('x (m), wind from the left'); axs[0].set_ylabel('z (m)')
    axs[0].set_title('Vertical slice through the whole domain at y = 0 (each square = one cell)', color='#e6edf7')
    for z in p['planes_m']:
        axs[0].axhline(z, color='#4ade80', lw=.6, ls=':')
    sel2 = (np.abs(C[:, 2] - 15) < size / 2 + .01) & (np.abs(C[:, 0]) < 140) & (np.abs(C[:, 1]) < 110)
    axs[1].scatter(C[sel2, 0], C[sel2, 1], c=size[sel2], s=np.clip(size[sel2] ** 2 * 1.6, .3, 80), marker='s',
                   cmap='plasma_r', vmin=0, vmax=16, linewidths=0)
    axs[1].add_patch(plt.Rectangle((-64, -64), 128, 128, fill=False, ec='#fbbf24', lw=1.2))
    axs[1].set_aspect('equal'); axs[1].set_title('Horizontal slice at 15 m around the tile (yellow = 128 m tile)', color='#e6edf7')
    cb = fig.colorbar(sc, ax=axs, shrink=.7); cb.set_label('cell size (m)')
    fig.savefig(out / f'{name}_mesh.png', dpi=110)


if __name__ == '__main__':
    name, out = sys.argv[1], Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    wind_planes(name, out)
    if (RUNS / name / '0/C').exists():
        mesh_slice(name, out)
    print('ok')
