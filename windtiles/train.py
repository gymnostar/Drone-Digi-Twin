"""Step 4: train one map → wind network.

Usage: python3 windtiles/train.py --base 16 [--depth 4] [--no-skips] [--epochs 150] [--tag NAME] [--prefix ds_]
Writes data/models/<tag>/{model.pt, metrics.json}. Device: Apple GPU (MPS) when available, else CPU.

Loss: mean squared error on u, v, w / U_ref, only on points in the air (mask). Training data are mirrored with
probability 0.5 (exact symmetry, see dataset.py). The checkpoint with the lowest validation loss is kept.
Metrics (all in units of U_ref): RMSE of the horizontal wind vector per plane and overall, on val, test (same
families as training) and ood (held-out families: canyon, courtyard, hilly).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from dataset import load, mirror  # noqa: E402
from model import UNet, n_params  # noqa: E402

PLANES = (15, 30, 45, 60)


def device():
    return torch.device('mps' if torch.backends.mps.is_available() else 'cpu')


def masked_mse(p, y, m):
    return ((p - y) ** 2 * m).sum() / m.sum().clamp(min=1)


@torch.no_grad()
def evaluate(model, X, Y, M, dev, bs=16):
    model.eval()
    se_h, n_h = np.zeros(4), np.zeros(4)
    for i in range(0, len(X), bs):
        p = model(torch.from_numpy(X[i:i + bs]).to(dev)).cpu().numpy()
        y, m = Y[i:i + bs], M[i:i + bs]
        for k in range(4):
            e2 = (p[:, 3 * k] - y[:, 3 * k]) ** 2 + (p[:, 3 * k + 1] - y[:, 3 * k + 1]) ** 2
            se_h[k] += (e2 * m[:, 3 * k]).sum()
            n_h[k] += m[:, 3 * k].sum()
    rmse = np.sqrt(se_h / np.maximum(n_h, 1))
    return dict(rmse_horizontal=float(np.sqrt(se_h.sum() / max(n_h.sum(), 1))),
                rmse_per_plane={f'{z}m': float(r) for z, r in zip(PLANES, rmse)}, n=int(len(X)))


def main(a):
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    names = set(json.loads(Path(a.manifest).read_text())) if a.manifest else None
    data = load(a.prefix, names)
    if 'train' not in data:
        raise SystemExit('no training samples yet')
    Xtr, Ytr, Mtr, _ = data['train']
    val = data.get('val') or data['train']
    dev = device()
    model = UNet(base=a.base, depth=a.depth, skips=not a.no_skips).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * max(1, int(np.ceil(len(Xtr) / a.bs)))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.1)
    out = HERE / 'data/models' / a.tag
    out.mkdir(parents=True, exist_ok=True)
    best, hist, t0 = 1e9, [], time.time()
    for ep in range(a.epochs):
        model.train()
        perm = rng.permutation(len(Xtr))
        tot = 0.0
        for i in range(0, len(perm), a.bs):
            b = perm[i:i + a.bs]
            xs, ys, ms = [], [], []
            for j in b:
                x, y, m = Xtr[j], Ytr[j], Mtr[j]
                if rng.random() < 0.5:
                    x, y, m = mirror(x, y, m)
                xs.append(x); ys.append(y); ms.append(m)
            x, y, m = (torch.from_numpy(np.stack(v)).to(dev) for v in (xs, ys, ms))
            loss = masked_mse(model(x), y, m)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot += loss.item() * len(b)
        v = evaluate(model, *val[:3], dev)
        hist.append(dict(epoch=ep + 1, train_mse=tot / len(perm), val_rmse=v['rmse_horizontal']))
        if v['rmse_horizontal'] < best:
            best = v['rmse_horizontal']
            torch.save(model.state_dict(), out / 'model.pt')
        if (ep + 1) % max(1, a.epochs // 10) == 0:
            print(f'epoch {ep + 1:4d}  train mse {tot / len(perm):.5f}  val rmse {v["rmse_horizontal"]:.4f}  '
                  f'({(time.time() - t0) / 60:.1f} min)', flush=True)
    model.load_state_dict(torch.load(out / 'model.pt', map_location=dev))
    res = {s: evaluate(model, *data[s][:3], dev) for s in ('train', 'val', 'test', 'ood') if s in data}
    info = dict(config=vars(a), params=n_params(model), device=str(dev), minutes=(time.time() - t0) / 60,
                samples={s: len(data[s][0]) for s in data}, results=res, history=hist)
    (out / 'metrics.json').write_text(json.dumps(info, indent=2) + '\n')
    print(json.dumps({k: info[k] for k in ('params', 'minutes', 'samples')}),
          {s: round(r['rmse_horizontal'], 4) for s, r in res.items()})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--base', type=int, default=16)
    p.add_argument('--depth', type=int, default=4)
    p.add_argument('--no-skips', action='store_true')
    p.add_argument('--epochs', type=int, default=150)
    p.add_argument('--bs', type=int, default=8)
    p.add_argument('--lr', type=float, default=2e-3)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--prefix', default='ds_')
    p.add_argument('--manifest', help='JSON list of sample names to use (frozen dataset)')
    p.add_argument('--tag')
    a = p.parse_args()
    a.tag = a.tag or f'b{a.base}_d{a.depth}{"_noskip" if a.no_skips else ""}_s{a.seed}'
    main(a)
