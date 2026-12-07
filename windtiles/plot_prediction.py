"""Figure: network prediction vs CFD on maps the network never saw (test and held-out families).

Usage: windtiles/.venv/bin/python windtiles/plot_prediction.py <model tag> <out png> [--prefix dev_]
Rows = samples (one test, one held-out), columns = CFD, network, |difference| at 15 m and 30 m (canonical frame).
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from dataset import load  # noqa: E402
from model import UNet  # noqa: E402

plt.rcParams.update({'figure.facecolor': '#0b1220', 'axes.facecolor': '#0a1020', 'text.color': '#e6edf7',
                     'axes.edgecolor': '#22314f', 'font.size': 10})


def main(tag, out, prefix):
    cfg = json.loads((HERE / 'data/models' / tag / 'metrics.json').read_text())['config']
    model = UNet(base=cfg['base'], depth=cfg['depth'], skips=not cfg['no_skips'])
    model.load_state_dict(torch.load(HERE / 'data/models' / tag / 'model.pt', map_location='cpu'))
    model.eval()
    man = HERE / 'data/models' / f'{prefix}manifest.json'
    data = load(prefix, set(json.loads(man.read_text())) if man.exists() else None)
    picks = [('test', data['test']), ('held-out family', data['ood'])]
    fig, axs = plt.subplots(2, 6, figsize=(19, 6.6), constrained_layout=True)
    for row, (label, (X, Y, M, names)) in enumerate(picks):
        with torch.no_grad():
            P = model(torch.from_numpy(X)).numpy()
        err = [np.sqrt((((P[i] - Y[i]) ** 2) * M[i]).sum() / M[i].sum()) for i in range(len(X))]
        i = int(np.argsort(err)[len(err) // 2])                 # the median sample, not the best one
        for c, k in enumerate((0, 1)):                          # planes 15 m and 30 m
            cfd = np.hypot(Y[i, 3 * k], Y[i, 3 * k + 1])
            net = np.hypot(P[i, 3 * k], P[i, 3 * k + 1])
            air = M[i, 3 * k] > 0
            dif = np.hypot(P[i, 3 * k] - Y[i, 3 * k], P[i, 3 * k + 1] - Y[i, 3 * k + 1])
            for j, (img, cm, vmax, t) in enumerate(((cfd, 'viridis', 1.1, 'CFD'), (net, 'viridis', 1.1, 'network'),
                                                    (dif, 'magma', .4, '|difference|'))):
                ax = axs[row, 3 * c + j]
                ax.imshow(np.where(air, img, np.nan), origin='lower', cmap=cm, vmin=0, vmax=vmax)
                ax.set_facecolor('#475569'); ax.set_xticks([]); ax.set_yticks([])
                ax.set_title(f'{t}, {(15, 30)[k]} m', color='#e6edf7', fontsize=10)
        axs[row, 0].set_ylabel(f'{label}\n{names[i].replace(prefix, "")}', color='#e6edf7')
    fig.suptitle(f'{tag}: median {picks[0][0]} and held-out samples (wind from the left, grey = building, speeds / U_ref)',
                 color='#e6edf7')
    fig.savefig(out, dpi=105)
    print('ok')


if __name__ == '__main__':
    prefix = sys.argv[sys.argv.index('--prefix') + 1] if '--prefix' in sys.argv else 'ds_'
    main(sys.argv[1], sys.argv[2], prefix)
