"""Wind climate at Hamburg-Fuhlsbuettel (DWD station 01975), 2006-2025, and a recommended set of CFD cases.

Usage:  .venv/bin/python scenes/hafencity/scripts/wind_climate.py
Downloads the DWD hourly historical wind product (10 m, hourly means) to data/raw/dwd/ (git-ignored) unless present, then writes
results/wind-climate.json and results/wind-climate.png.

Direction sectors: 12 sectors of 30 deg centred on 0, 30, ..., 330 (the data come in 10 deg steps, so no value lies on a sector edge).
Hours with calm/variable direction (D = 0) are counted but not assigned to a sector; -999 values are dropped.
10 m speed -> CFD reference height 54.75 m with the power law of the measured approach flow, U_ref = U10 (54.75 / 10)^0.21.
This is an approximation: the airport is open flat terrain, the city inflow profile was fitted to a wind-tunnel profile
(different roughness), neutral stratification is assumed, and hourly means hide gusts.
"""
import io
import json
import urllib.request
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data/raw/dwd'
BASE = 'https://opendata.dwd.de/climate_environment/CDC/observations_germany/climate/hourly/wind/historical/'
ZIP = 'stundenwerte_FF_01975_19500101_20251231_hist.zip'
START, END = 2006010100, 2025123123
Z_REF, Z10, ALPHA = 54.75, 10.0, 0.21


def load():
    RAW.mkdir(parents=True, exist_ok=True)
    zp = RAW / ZIP
    if not zp.exists():
        zp.write_bytes(urllib.request.urlopen(BASE + ZIP, timeout=120).read())
    with zipfile.ZipFile(zp) as z:
        name = next(n for n in z.namelist() if n.startswith('produkt_ff_stunde'))
        text = z.read(name).decode('latin1')
    rows = [l.split(';') for l in text.splitlines()[1:] if l.strip()]
    t = np.array([int(r[1]) for r in rows])
    f = np.array([float(r[3]) for r in rows])
    d = np.array([float(r[4]) for r in rows])
    m = (t >= START) & (t <= END)
    return t[m], f[m], d[m]


def main():
    t, f, d = load()
    n_total = len(t)
    ok = f > -990                                     # -999 = missing
    n_missing = int((~ok).sum())
    f, d = f[ok], d[ok]
    has_dir = (d > -990) & (d > 0)
    n_calm_or_nodir = int((~has_dir).sum())
    fd, dd = f[has_dir], d[has_dir]
    sector = np.rint(dd / 30).astype(int) % 12
    k = 1.0 * (Z_REF / Z10) ** ALPHA
    pct = lambda x, q: float(np.percentile(x, q))
    sectors = []
    for s in range(12):
        v = fd[sector == s]
        sectors.append(dict(centre_deg=30 * s, hours=int(len(v)), frequency=len(v) / len(fd),
                            U10_mean=float(v.mean()), U10_q25=pct(v, 25), U10_q50=pct(v, 50), U10_q75=pct(v, 75),
                            Uref_mean=float(v.mean() * k), Uref_q25=pct(v, 25) * k, Uref_q50=pct(v, 50) * k, Uref_q75=pct(v, 75) * k))
    order = sorted(range(12), key=lambda s: -sectors[s]['frequency'])
    rest4 = sum(sectors[s]['frequency'] for s in order[8:])
    chosen = sorted(order) if rest4 > 0.15 else sorted(order[:8])
    chosen = [30 * s for s in chosen]
    uref = f * k
    levels = {f'p{q}': dict(U10=pct(f, q), Uref_exact=pct(uref, q), Uref_rounded=round(pct(uref, q) * 2) / 2) for q in (25, 50, 75)}
    out = dict(
        station=dict(id='01975', name='Hamburg-Fuhlsbuettel', lat=53.63, lon=9.99, anemometer_height_m=10),
        period='2006-01-01 to 2025-12-31', hours_in_period=n_total, hours_missing=n_missing, hours_valid_speed=int(len(f)),
        hours_calm_or_no_direction=n_calm_or_nodir, hours_with_direction=int(len(fd)),
        sector_definition='12 sectors, 30 deg wide, centred on 0, 30, ..., 330 (direction wind blows FROM, compass degrees); frequencies are shares of hours with a direction',
        sectors=sectors,
        overall_speed=dict(U10_mean=float(f.mean()), U10_percentiles={str(q): pct(f, q) for q in (5, 25, 50, 75, 95, 99)},
                           histogram_bin_1ms_counts=np.histogram(f, bins=np.arange(0, 26))[0].tolist()),
        height_conversion=dict(formula='U_ref = U10 * (54.75 / 10) ** 0.21', factor=k,
                               caveat='Approximation: power law with the exponent of the measured approach flow, neutral stratification, open-terrain station vs. city inflow fit; use as an order-of-magnitude scaling, not as a site measurement.'),
        recommendation=dict(from_deg=chosen, rule='8 most frequent sectors, or all 12 if the other 4 hold more than 15% of the hours',
                            share_of_hours_of_least_frequent_4=rest4, share_covered=sum(sectors[s // 30]['frequency'] for s in chosen),
                            Uref_levels_m_s={q: v['Uref_rounded'] for q, v in levels.items()}, Uref_level_detail=levels,
                            note='U_ref levels are the 25th/50th/75th percentile of all valid hours (not per sector), rounded to 0.5 m/s'),
        licence=dict(provider='Deutscher Wetterdienst (DWD) open data', licence='CC BY 4.0 (DWD Open Data, GeoNutzV)', source_url=BASE + ZIP,
                     data_directory=BASE, product='Hourly station observations of wind speed and direction for Germany, historical'))
    (ROOT / 'results').mkdir(exist_ok=True)
    (ROOT / 'results/wind-climate.json').write_text(json.dumps(out, indent=2) + '\n')

    fig = plt.figure(figsize=(11, 4.8))
    ax = fig.add_subplot(1, 2, 1, projection='polar')
    ax.set_theta_zero_location('N')
    ax.set_theta_direction(-1)
    th = np.radians([s['centre_deg'] for s in sectors])
    bars = ax.bar(th, [100 * s['frequency'] for s in sectors], width=np.radians(26), color='#4c78a8', edgecolor='white')
    for b, s in zip(bars, sectors):
        if s['centre_deg'] in chosen:
            b.set_facecolor('#e17c05')
    ax.set_title('Direction wind blows from, % of hours\n(orange = recommended CFD sectors)', fontsize=10)
    ax.set_xticks(np.radians(np.arange(0, 360, 30)))
    ax2 = fig.add_subplot(1, 2, 2)
    ax2.hist(f, bins=np.arange(0, f.max() + 1, 1), color='#4c78a8', edgecolor='white', weights=np.full(len(f), 100 / len(f)))
    ax2.set_xlim(0, 16)
    top = ax2.get_ylim()[1]
    for i, (q, v) in enumerate(levels.items()):
        ax2.axvline(v['U10'], color='#e17c05', lw=1.2)
        ax2.text(v['U10'] + 0.1, top * (0.98 - 0.07 * i), f'{q}: {v["U10"]:.1f} m/s', fontsize=8, va='top', color='#e17c05')
    ax2.set_xlabel('Hourly mean wind speed at 10 m (m/s)')
    ax2.set_ylabel('% of hours')
    ax2.set_title('Hamburg-Fuhlsbuettel 2006-2025: speed distribution', fontsize=10)
    ax2.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    fig.savefig(ROOT / 'results/wind-climate.png', dpi=130)
    print(json.dumps({k_: out[k_] for k_ in ('hours_in_period', 'hours_missing', 'hours_calm_or_no_direction')}))
    for s in sectors:
        print(f"{s['centre_deg']:3d}  {100 * s['frequency']:5.1f}%  U10 q25/50/75 {s['U10_q25']:.1f}/{s['U10_q50']:.1f}/{s['U10_q75']:.1f} mean {s['U10_mean']:.2f}")
    print(out['recommendation']['from_deg'], out['recommendation']['share_covered'], out['recommendation']['Uref_levels_m_s'], levels)


if __name__ == '__main__':
    main()
