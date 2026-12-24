"""Compare u/U_ref of the U_ref = 3 and 15 m/s runs against 10 m/s; numbers -> compare.json, figure -> speed15.png."""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent; W = HERE.parent
sys.path.insert(0, str(W)); sys.path.insert(0, str(W.parent / 'scenes/planner'))
import meshstudy as ms
PL = (15, 30, 45, 60)
w = {u: np.load(HERE / f'recheck_downtown_0014_h2_U{u}.npz')['wind'] for u in (3, 10, 15)}
sp = {u: np.linalg.norm(w[u][..., :2], axis=-1) for u in w}
out = {}
ok = np.all([np.isfinite(sp[u]) for u in w], axis=0)
fl = ms.flights(ok, np.random.default_rng(2026))
e10 = np.array([ms.flight_energy(w[10], f) for f in fl])
for u in (3, 15):
    rows = {}
    for k, z in enumerate(PL):
        m = ok[k]
        d = sp[u][k][m] - sp[10][k][m]
        dv = np.sqrt(np.sum((w[u][k][m][:, :2] - w[10][k][m][:, :2]) ** 2, axis=1))
        rows[z] = dict(speed_rms=float(np.sqrt(np.mean(d ** 2))), speed_p95=float(np.percentile(np.abs(d), 95)),
                       speed_mean_bias=float(d.mean()), vector_rms=float(np.sqrt(np.mean(dv ** 2))))
    e = np.array([ms.flight_energy(w[u], f) for f in fl])
    out[f'{u}_vs_10'] = dict(planes=rows, energy_worst=float(np.max(np.abs(e / e10 - 1))),
                             energy_median=float(np.median(np.abs(e / e10 - 1))), n_flights=len(fl))
for u in w:
    out[f'mean_speed_U{u}'] = [float(np.nanmean(sp[u][k])) for k in range(4)]
(HERE / 'compare.json').write_text(json.dumps(out, indent=2) + '\n')
for key in ('3_vs_10', '15_vs_10'):
    for z, r in out[key]['planes'].items():
        print(f"{key} {z} m: speed RMS {100*r['speed_rms']:.2f} %  p95 {100*r['speed_p95']:.2f} %  bias {100*r['speed_mean_bias']:+.2f} %  vec RMS {100*r['vector_rms']:.2f} %")
    print(f"{key} energy worst {100*out[key]['energy_worst']:.3f} %  median {100*out[key]['energy_median']:.3f} %")

fig, ax = plt.subplots(1, 5, figsize=(19, 4), constrained_layout=True)
ext = (-64, 64, -64, 64)
for a, u in zip(ax, (3, 10, 15)):
    im = a.imshow(np.ma.masked_invalid(sp[u][0]), origin='lower', extent=ext, cmap='viridis', vmin=0, vmax=1.2)
    a.set_title(f'|u_h| / U_ref at 15 m, U_ref = {u} m/s')
fig.colorbar(im, ax=ax[:3], shrink=0.85, label='speed / U_ref')
for a, u in zip(ax[3:], (3, 15)):
    im2 = a.imshow(np.ma.masked_invalid(sp[u][0] - sp[10][0]), origin='lower', extent=ext, cmap='RdBu_r', vmin=-0.005, vmax=0.005)
    a.set_title(f'difference {u} − 10 (RMS {100*out[f"{u}_vs_10"]["planes"][15]["speed_rms"]:.2f} % U_ref)')
fig.colorbar(im2, ax=ax[3:], shrink=0.85, label='Δ speed / U_ref (scale ±0.5 %)')
for a in ax: a.set_xlabel('x (m), wind → +x'); a.set_facecolor('0.85')
ax[0].set_ylabel('y (m)')
fig.suptitle('downtown_0014, 2 m mesh: is u/U_ref independent of the inflow speed? (grey = buildings)')
fig.savefig(HERE / 'speed15.png', dpi=120, facecolor='white')
