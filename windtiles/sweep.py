"""Step 4: train the model-size sweep and plot error vs number of parameters (Stefano's 1 Dec request).

Usage: windtiles/.venv/bin/python windtiles/sweep.py run [--epochs 150] [--prefix dev_]   (skips models already trained)
       windtiles/.venv/bin/python windtiles/sweep.py plot <out dir> [--prefix dev_]
Models: U-Net base 4, 8, 12, 16, 24 with skips, plus base 16 without skips (DECISIONS.md #15, #16).
"""
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = str(HERE / '.venv/bin/python')
CONFIGS = [dict(base=b) for b in (4, 8, 12, 16, 24)] + [dict(base=16, no_skips=True)]


def tag(c, prefix='ds_'):
    return f'{prefix}b{c["base"]}_d4{"_noskip" if c.get("no_skips") else ""}_s0'


def manifest(prefix):
    """Freeze the sample list the first time, so every model of the sweep sees the same data."""
    f = HERE / 'data/models' / f'{prefix}manifest.json'
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(sorted(p.stem for p in (HERE / 'data/wind').glob(f'{prefix}*.npz'))) + '\n')
    return f


def run(epochs, prefix='ds_'):
    man = manifest(prefix)
    print(f'frozen dataset: {len(json.loads(man.read_text()))} samples ({man.name})', flush=True)
    for c in CONFIGS:
        if (HERE / 'data/models' / tag(c, prefix) / 'metrics.json').exists():
            continue
        cmd = [PY, str(HERE / 'train.py'), '--base', str(c['base']), '--epochs', str(epochs), '--prefix', prefix,
               '--tag', tag(c, prefix), '--manifest', str(man)]
        if c.get('no_skips'):
            cmd.append('--no-skips')
        print('===', tag(c, prefix), flush=True)
        subprocess.run(cmd, check=False)


def baseline(prefix):
    """RMSE of the dumbest answer: the training set's mean wind per plane and component, ignoring the buildings."""
    import numpy as np
    sys.path.insert(0, str(HERE))
    from dataset import load
    man = HERE / 'data/models' / f'{prefix}manifest.json'
    d = load(prefix, set(json.loads(man.read_text())) if man.exists() else None)
    Y, M = d['train'][1], d['train'][2]
    mu = [(Y[:, c] * M[:, c]).sum() / M[:, c].sum() for c in range(12)]
    out = {}
    for s in ('val', 'test', 'ood'):
        if s in d:
            Ys, Ms = d[s][1], d[s][2]
            se = sum((((Ys[:, 3 * k] - mu[3 * k]) ** 2 + (Ys[:, 3 * k + 1] - mu[3 * k + 1]) ** 2) * Ms[:, 3 * k]).sum() for k in range(4))
            out[s] = float(np.sqrt(se / sum(Ms[:, 3 * k].sum() for k in range(4))))
    return out


def plot(out, prefix='ds_'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows = []
    for c in CONFIGS:
        f = HERE / 'data/models' / tag(c, prefix) / 'metrics.json'
        if f.exists():
            m = json.loads(f.read_text())
            rows.append(dict(tag=tag(c, prefix), skips=not c.get('no_skips'), params=m['params'],
                             **{s: m['results'][s]['rmse_horizontal'] for s in m['results']},
                             planes=m['results'].get('test', m['results']['val'])['rmse_per_plane'],
                             samples=m['samples'], minutes=m['minutes']))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'sweep.json').write_text(json.dumps(dict(rows=rows, baseline=baseline(prefix)), indent=2) + '\n')
    plt.rcParams.update({'figure.facecolor': '#0b1220', 'axes.facecolor': '#0a1020', 'text.color': '#e6edf7',
                         'axes.labelcolor': '#93a4bf', 'xtick.color': '#93a4bf', 'ytick.color': '#93a4bf',
                         'axes.edgecolor': '#22314f'})
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    sk = [r for r in rows if r['skips']]
    for split, col in (('val', '#38bdf8'), ('test', '#4ade80'), ('ood', '#f472b6')):
        pts = [(r['params'], r[split]) for r in sk if split in r]
        if pts:
            ax.plot(*zip(*sorted(pts)), 'o-', color=col, label=f'{split} (U-Net)')
    for r in rows:
        if not r['skips']:
            for split, col in (('test', '#4ade80'), ('ood', '#f472b6')):
                if split in r:
                    ax.plot(r['params'], r[split], 'x', ms=10, mew=2, color=col, label=f'{split} (no skips)')
    base = baseline(prefix)
    for split, col in (('test', '#4ade80'), ('ood', '#f472b6')):
        if split in base:
            ax.axhline(base[split], color=col, ls=':', lw=1)
            ax.text(ax.get_xlim()[0] if False else min(r['params'] for r in rows), base[split], f' no-buildings baseline ({split})',
                    color=col, fontsize=8, va='bottom')
    ax.set_xscale('log'); ax.set_xlabel('parameters'); ax.set_ylabel('RMSE of horizontal wind / U_ref')
    ax.set_title('Map → wind network: error vs size', color='#e6edf7'); ax.legend(frameon=False); ax.grid(alpha=.15)
    fig.savefig(out / 'sweep.png', dpi=120)
    print(json.dumps(rows, indent=1))


if __name__ == '__main__':
    arg = lambda k, d: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
    if sys.argv[1] == 'run':
        run(int(arg('--epochs', 150)), arg('--prefix', 'ds_'))
    else:
        plot(sys.argv[2], arg('--prefix', 'ds_'))
