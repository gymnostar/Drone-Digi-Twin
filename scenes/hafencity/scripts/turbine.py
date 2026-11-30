"""Switch the SWiFT V27 actuator disk on in a converged no-turbine HafenCity run (same mesh, no remeshing).

Usage (repo .venv has numpy + matplotlib; prepare/run need Docker):
    .venv/bin/python scenes/hafencity/scripts/turbine.py prepare --from ms-m1 --name tb-m1
    .venv/bin/python scenes/hafencity/scripts/turbine.py run     --name tb-m1
    .venv/bin/python scenes/hafencity/scripts/turbine.py check   --name tb-m1 --base-run ms-m1

prepare  copies constant/ and system/ of the base run and the LATEST written time of the base run, which is kept
         under its own name T and used as the start (startFrom startTime, startTime T, endTime T + 3000; no renaming
         to 0, so iteration numbers continue and T stays on disk as the no-turbine solution on the same mesh).
         U_hub = |U| at the monitor point (3535, 1360, 37.1), 65 m upstream of the hub, interpolated by OpenFOAM
         (cellPoint, postProcess sample of time T). Ct, Cp come from the locked v3 table at U_hub through
         scenes/turbine/scripts/prepare.py: rotor_coefficients. topoSet/fvOptions follow that SWiFT setup.
run      topoSet, decomposePar, 8-rank simpleFoam, reconstructPar of the last two times, then samples the 173+2
         station points and the wake lines at T and at the last two times (run.py image and limits).
check    thrust check (pass/fail), wake comparison with the SWiFT lookup (reported), station effect, convergence.
"""
import argparse
import importlib.util
import json
import math
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[0]
SWIFT = ROOT.parent / 'turbine'
sys.path.insert(0, str(HERE))
import run as foamrun  # noqa: E402  (same folder; STAGES extended below, run.py itself is untouched)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


BASE_XY = (3600.0, 1360.0)
BASE_Z = 5.0
HUB_ABOVE = 32.1
D = 27.0
HUB = (BASE_XY[0], BASE_XY[1], BASE_Z + HUB_ABOVE)
MONITOR = (BASE_XY[0] - 65.0, BASE_XY[1], HUB[2])        # 2.4 D upstream at hub height
EXTRA_ITER = 3000
RHO = 1.02                                                 # as the SWiFT runs; only converts the kinematic thrust to N
XD = (2, 3, 4, 5, 7)

LAST2 = 'ls -d [0-9]* | sort -g | tail -2 | paste -sd, -'
FIRST_AND_LAST2 = 'ls -d [0-9]* | sort -g | awk "NR==1{f=\\$0}{a[NR]=\\$0}END{print f; print a[NR-1]; print a[NR]}" | sort -gu | paste -sd, -'
foamrun.STAGES.update({
    'tb-hub': ('postProcess -func sampleHub -time "$(ls -d [0-9]* | sort -g | tail -1)" > log.sampleHub 2>&1', 900),
    'tb-solve': ('topoSet > log.topoSet 2>&1 && ' + foamrun.STAGES['solve'][0], 9000),
    'tb-sample': (f'T="$({FIRST_AND_LAST2})" && postProcess -func sampleStations -time "$T" > log.sampleStations 2>&1 && '
                  'postProcess -func wakeLines -time "$T" > log.sampleWake 2>&1', 1800),
})


def foam(kind, obj, body):
    return f'FoamFile {{ version 2.0; format ascii; class {kind}; object {obj}; }}\n' + body.strip() + '\n'


def times(case):
    return sorted((p for p in case.iterdir() if p.is_dir() and re.fullmatch(r'[0-9.]+', p.name)), key=lambda p: float(p.name))


def wake_lines():
    lines = [('centre', 'x', (3500, 1360, HUB[2]), (3900, 1360, HUB[2]), 401)]
    for k in XD:
        x = BASE_XY[0] + k * D
        lines.append((f'cross{k}D', 'y', (x, 1320, HUB[2]), (x, 1400, HUB[2]), 81))
        lines.append((f'vert{k}D', 'z', (x, 1360, 6), (x, 1360, 80), 75))
    return lines


def prepare(src, name):
    started = time.perf_counter()
    base, case = ROOT / 'runs' / src, ROOT / 'runs' / name
    if case.exists():
        raise FileExistsError(f'Retained run exists: {case}')
    swift = load_module('swift_prepare', SWIFT / 'scripts/prepare.py')
    bp = json.loads((base / 'parameters.json').read_text())
    t = times(base)[-1].name                      # latest written time of the base run (start time of the new run)
    for sub in ('constant', 'system'):
        shutil.copytree(base / sub, case / sub)
    shutil.copytree(base / t, case / t)
    for f in ('stations.json', 'case.foam'):
        shutil.copy(base / f, case / f)
    (case / 'constant/polyMesh/sets').exists() and shutil.rmtree(case / 'constant/polyMesh/sets')
    mx, my, mz = MONITOR
    (case / 'system/sampleHub').write_text(foam('dictionary', 'sampleHub', f'''
type sets; libs (sampling); interpolationScheme cellPoint; setFormat raw; fields (U);
sets {{hub {{type cloud; axis xyz; points (({mx} {my} {mz}));}}}}
'''))
    foamrun.run(name, 'tb-hub', 8, '4g')
    hub = np.loadtxt(next((case / 'postProcessing/sampleHub' / t).glob('hub*.xy')), ndmin=2)[0]
    uhub = float(np.linalg.norm(hub[3:6]))
    cp, ct = swift.rotor_coefficients(SWIFT / 'data/raw', uhub)
    area = math.pi * (D / 2) ** 2
    cx, cy, cz = HUB
    (case / 'system/topoSetDict').write_text(foam('dictionary', 'topoSetDict', f'''
actions (
 {{name rotor; type cellSet; action new; source cylinderToCell;
  p1 ({cx - D / 8:.6g} {cy:.6g} {cz:.6g}); p2 ({cx + D / 8:.6g} {cy:.6g} {cz:.6g}); radius {D / 2:.6g};}}
);
'''))
    (case / 'constant/fvOptions').write_text(foam('dictionary', 'fvOptions', f'''
rotor
{{
 type actuationDiskSource; variant variableScaling; selectionMode cellSet;
 cellSet rotor; diskArea {area:.12g}; diskDir (1 0 0); sink true;
 Cp {cp:.12g}; Ct {ct:.12g};
 monitorMethod points; monitorCoeffs {{points (({mx:.6g} {my:.6g} {mz:.6g}));}}
 writeToFile true; writeFileStart 0; writeFileEnd 1000000;
}}
'''))
    sets = ''.join(f'\n {n} {{type uniform; axis xyz; start ({a[0]:.6g} {a[1]:.6g} {a[2]:.6g}); end ({b[0]:.6g} {b[1]:.6g} {b[2]:.6g}); nPoints {k};}}'
                   for n, _, a, b, k in wake_lines())
    (case / 'system/wakeLines').write_text(foam('dictionary', 'wakeLines', f'''
type sets; libs (sampling); writeControl writeTime; interpolationScheme cellPoint; setFormat raw; fields (U);
sets ({sets}
);
'''))
    cd = (case / 'system/controlDict').read_text()
    end = int(float(re.search(r'\bendTime\s+([\d.]+);', cd)[1]))
    assert float(t) == end, (t, end)               # the base run must have finished at its endTime
    cd = re.sub(r'\bstartTime\s+[\d.]+;', f'startTime {t};', cd)
    cd = re.sub(r'\bendTime\s+[\d.]+;', f'endTime {float(t) + EXTRA_ITER:g};', cd)
    cd = cd.replace('functions\n{', 'functions\n{\n #includeFunc wakeLines\n', 1)
    assert '#includeFunc wakeLines' in cd and f'startTime {t};' in cd
    (case / 'system/controlDict').write_text(cd)
    params = dict(name=name, source_run=src, start_time=float(t), end_time=float(t) + EXTRA_ITER,
                  initial_condition=f'latest written time of {src} ({t}), kept under its own name; startFrom startTime',
                  write_interval=250, residual_control='unchanged from the source run',
                  U_hub_m_s=uhub, U_hub_method=f'OpenFOAM cellPoint interpolation of |U| at the monitor point {list(MONITOR)} from the no-turbine solution at time {t} (postProcess sets cloud)',
                  U_hub_vector_m_s=hub[3:6].tolist(), Ct=ct, Cp=cp, coefficient_table='scenes/turbine rotor_coefficients, locked v3 RotorPerformances_OF2.csv, linear interpolation at U_hub',
                  turbine=dict(model='SWiFT V27', tower_base_xy=list(BASE_XY), base_z_m=BASE_Z, hub_height_above_base_m=HUB_ABOVE,
                               hub_xyz=list(HUB), rotor_diameter_m=D, disk_thickness_m=D / 4, disk_area_m2=area, disk_dir=[1, 0, 0],
                               monitor_point=list(MONITOR), variant='variableScaling', sink=True, density_for_N_kg_m3=RHO),
                  mesh=dict(base_cell_m=bp['base_cell_m'], source_cell_m=bp['base_cell_m'] / 2 ** bp['turbine']['refinement_box']['level'],
                            note='rotor cells lie inside the level-2 wake zone'),
                  wake_lines=[dict(name=n, axis=a, start=list(s), end=list(e), n_points=k) for n, a, s, e, k in wake_lines()],
                  extra_iterations=EXTRA_ITER)
    (case / 'parameters.json').write_text(json.dumps(params, indent=2) + '\n')
    (case / 'cost.prepare.json').write_text(json.dumps(dict(stage='prepare', elapsed_wall_seconds=time.perf_counter() - started), indent=2) + '\n')
    print(json.dumps(dict(U_hub=uhub, Ct=ct, Cp=cp, start_time=t), indent=2))


def run(name, cpus=8, mem='4g'):
    case = ROOT / 'runs' / name
    for stage in ('tb-solve', 'tb-sample'):
        foamrun.run(name, stage, cpus, mem)
        if stage == 'tb-solve':
            print(json.dumps(foamrun.summarise(case, 'solve'), indent=1))


# ---- check ----
def num_rows(path):
    return [[float(v) for v in re.findall(r'[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?', line)] for line in path.read_text().splitlines()
            if line.strip() and not line.startswith('#')]


def line_xyz(case, time_name, line):
    f = case / 'postProcessing/wakeLines' / time_name / f'{line}_U.xy'
    return np.loadtxt(f)                                    # x y z Ux Uy Uz


def stations_at(case, time_name):
    f = next((case / 'postProcessing/sampleStations' / time_name).glob('stations*.xy'))
    return {(round(r[0], 2), round(r[1], 2), round(r[2], 2)): r[4:] for r in np.loadtxt(f)}


def half_width(s, d):
    """Half width at half maximum of the deficit d(s) (linear interpolation); None if it leaves the line."""
    m = int(np.argmax(d))
    h = d[m] / 2
    out = []
    for step in (-1, 1):
        i = m
        while 0 <= i + step < len(d) and d[i + step] > h:
            i += step
        j = i + step
        if not 0 <= j < len(d):
            return None, float(s[m])
        out.append(s[i] + (h - d[i]) * (s[j] - s[i]) / (d[j] - d[i]))
    return float((out[1] - out[0]) / 2), float(s[m])


def swift_deficit(wind, pts_hc, uhub):
    p = np.column_stack([pts_hc[:, 0] - BASE_XY[0], pts_hc[:, 1] - BASE_XY[1], pts_hc[:, 2] - BASE_Z])
    u, _ = wind.velocity(p, uhub, 270.0)
    far = p.copy()
    far[:, 0] = -5000.0                                      # outside the lookup box: undisturbed inflow profile
    u0, _ = wind.velocity(far, uhub, 270.0)
    return (u0[:, 0] - u[:, 0]) / uhub


def check(name, base_run):
    case, res = ROOT / 'runs' / name, ROOT / 'results' / name
    res.mkdir(parents=True, exist_ok=True)
    params = json.loads((case / 'parameters.json').read_text())
    swift = load_module('swift_prepare', SWIFT / 'scripts/prepare.py')
    lookup = load_module('swift_lookup', SWIFT / 'lookup.py')
    wind = lookup.SwiftWind.load()
    t0 = f'{params["start_time"]:g}'
    ts = [p.name for p in times(case / 'postProcessing/sampleStations')]
    t_last, t_prev = ts[-1], ts[-2]
    uhub, area, ct_applied = params['U_hub_m_s'], params['turbine']['disk_area_m2'], params['Ct']

    # 1. thrust check
    dat = sorted((case / 'postProcessing/rotor').glob('*/actuationDiskSource.dat'), key=lambda f: float(f.parent.name))[-1]
    row = num_rows(dat)[-1]                                  # t, Uref(3), Cp, Ct, Udisk(3), CpStar, CtStar, T, P
    uref, ct_log, cp_log, udisk, thrust = np.array(row[1:4]), row[5], row[4], np.array(row[6:9]), row[11]
    umon = float(np.linalg.norm(uref))
    cp_t, ct_t = swift.rotor_coefficients(SWIFT / 'data/raw', umon)
    expected = 0.5 * area * ct_t * umon ** 2
    expected_applied = 0.5 * area * ct_applied * umon ** 2
    thrust_err, blockage = abs(thrust - expected) / expected, abs(umon - uhub) / uhub
    thrust_check = dict(
        monitored_speed_m_s=umon, monitored_velocity_m_s=uref.tolist(), U_hub_no_turbine_m_s=uhub, applied_Ct=ct_applied, logged_Ct=ct_log,
        Ct_table_at_monitored_speed=ct_t, disk_mean_velocity_m_s=udisk.tolist(), logged_iteration=row[0],
        thrust_logged_kinematic_m4_s2=thrust, thrust_expected_kinematic=expected, thrust_expected_with_applied_Ct=expected_applied,
        thrust_relative_error=thrust_err, thrust_N_at_rho_1p02=thrust * RHO, expected_thrust_N_at_rho_1p02=expected * RHO,
        monitored_speed_relative_to_U_hub=blockage, thrust_pass=bool(thrust_err <= 0.02), blockage_pass=bool(blockage <= 0.03))
    thrust_check['pass'] = thrust_check['thrust_pass'] and thrust_check['blockage_pass']
    topo = (case / 'log.topoSet').read_text()
    n_cells = int(re.search(r'cellSet rotor now size (\d+)', topo)[1])
    cell = params['mesh']['source_cell_m']
    rotor = dict(cells=n_cells, cell_size_m=cell, volume_m3=n_cells * cell ** 3,
                 ideal_disk_volume_m3=area * D / 4, volume_over_ideal=n_cells * cell ** 3 / (area * D / 4),
                 note='volume = cells x cell_size^3 (all rotor cells are in the uniform level-2 zone)')

    # 2. wake comparison with SWiFT
    wake = dict(note='deficit = (U_noturbine - U_turbine) / U_hub, Ux component; SWiFT deficit = (lookup inflow - lookup field) / same hub speed')
    swift_ok = True
    try:
        wind.velocity([[10., 0, 30.]], uhub, 270.0)
    except ValueError as e:
        swift_ok, wake['swift_error'] = False, str(e)
    cl_b, cl_t = line_xyz(case, t0, 'centre'), line_xyz(case, t_last, 'centre')
    kb = {round(r[0], 2): r for r in cl_b}
    pairs = np.array([(r, kb[round(r[0], 2)]) for r in cl_t if round(r[0], 2) in kb])
    cx = pairs[:, 0, 0]
    d_hc = (pairs[:, 1, 3] - pairs[:, 0, 3]) / uhub
    d_sw = swift_deficit(wind, pairs[:, 0, :3], uhub) if swift_ok else np.full(len(cx), np.nan)
    centre = []
    for k in XD:
        i = int(np.argmin(np.abs(cx - (BASE_XY[0] + k * D))))
        centre.append(dict(x_over_D=k, x=float(cx[i]), hafencity_deficit=float(d_hc[i]), swift_deficit=float(d_sw[i]) if swift_ok else None))
    wake['hub_height_centreline'] = centre
    profiles = {}
    for kind, col in (('cross', 1), ('vert', 2)):
        for k in XD:
            b, tt = line_xyz(case, t0, f'{kind}{k}D'), line_xyz(case, t_last, f'{kind}{k}D')
            bk = {tuple(np.round(r[:3], 2)): r for r in b}
            pr = np.array([(r, bk[tuple(np.round(r[:3], 2))]) for r in tt if tuple(np.round(r[:3], 2)) in bk])
            s = pr[:, 0, col]
            dh = (pr[:, 1, 3] - pr[:, 0, 3]) / uhub
            ds = swift_deficit(wind, pr[:, 0, :3], uhub) if swift_ok else np.full(len(s), np.nan)
            profiles[(kind, k)] = (s, dh, ds)
    for k in (3,):
        s, dh, ds = profiles[('cross', k)]
        hh, ch = half_width(s, dh)
        hs, cs = half_width(s[np.isfinite(ds)], ds[np.isfinite(ds)]) if swift_ok else (None, None)
        wake[f'half_width_at_{k}D'] = dict(definition='half width at half maximum of the hub-height cross-stream deficit [m]',
                                          hafencity_m=hh, hafencity_peak_y=ch, hafencity_peak_deficit=float(dh.max()),
                                          swift_m=hs, swift_peak_y=cs, swift_peak_deficit=float(np.nanmax(ds)) if swift_ok else None)

    # 3. station effect and convergence
    meta = [m for m in json.loads((case / 'stations.json').read_text()) if not m['station'].startswith('INFLOW')]
    st0, st1, st2 = stations_at(case, t0), stations_at(case, t_last), stations_at(case, t_prev)
    proxy = [m for m in json.loads((case / 'stations.json').read_text()) if m['station'] == 'INFLOW_PROXY' and m['h'] == 50.][0]
    uref_proxy = float(np.hypot(*st0[(round(proxy['x'], 2), round(proxy['y'], 2), round(proxy['z'], 2))][:2]))
    keys = [(round(m['x'], 2), round(m['y'], 2), round(m['z'], 2)) for m in meta]
    M = lambda st: np.array([np.hypot(*st[k][:2]) for k in keys])
    d_on = M(st1) - M(st0)
    d_it = np.abs(M(st1) - M(st2))
    changed = [dict(station=m['station'], h=m['h'], dM_over_Uref=float(v / uref_proxy)) for m, v in zip(meta, d_on) if abs(v) / uref_proxy > 0.01]
    changed.sort(key=lambda c: -abs(c['dM_over_Uref']))
    j = int(np.argmax(np.abs(d_on)))
    stations = dict(n=len(keys), U_ref_proxy_m_s=uref_proxy, no_turbine_time=t0, turbine_time=t_last,
                    max_abs_dM_over_Uref=float(np.abs(d_on[j]) / uref_proxy), at=dict(station=meta[j]['station'], h=meta[j]['h']),
                    max_abs_dM_over_Uref_inlet=float(np.abs(d_on).max() / 10.0), n_above_0p01=len(changed), above_0p01=changed)
    conv = dict(times=[float(t_prev), float(t_last)], max_over_U_ref_proxy=float(d_it.max() / uref_proxy),
                mean_over_U_ref_proxy=float(d_it.mean() / uref_proxy), accept_max_below_0p005=bool(d_it.max() / uref_proxy < 0.005))
    solve = json.loads((case / 'cost.tb-solve.json').read_text())
    out = dict(run=name, base_run=base_run, U_hub_m_s=uhub, Ct=ct_applied, Cp=params['Cp'], rotor_cells=rotor, thrust_check=thrust_check,
               wake_vs_swift=wake, station_effect=stations, iterative_change=conv,
               solve=dict(iterations_run=EXTRA_ITER, last_iteration=foamrun.summarise(case, 'solve').get('iterations'),
                          final_residuals=foamrun.summarise(case, 'solve').get('final_residuals'), converged_flag=foamrun.summarise(case, 'solve').get('converged'),
                          wall_seconds=solve['elapsed_wall_seconds'], peak_memory_bytes=solve['peak_cgroup_memory_bytes'],
                          cpu_limit=solve['container_cpu_limit'], memory_limit=solve['container_memory_limit']))
    (res / 'turbine-check.json').write_text(json.dumps(out, indent=1) + '\n')

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.8), dpi=110)
    a = axs[0]
    a.plot((cx - BASE_XY[0]) / D, d_hc, 'r-', label='HafenCity')
    if swift_ok:
        a.plot((cx - BASE_XY[0]) / D, d_sw, 'k--', label='SWiFT lookup')
    a.set(xlim=(0, 14.8), xlabel='x / D downstream of the disk', ylabel='deficit / U_hub', title='hub-height centreline')
    a.legend(fontsize=8)
    s, dh, ds = profiles[('cross', 3)]
    axs[1].plot((s - BASE_XY[1]) / D, dh, 'r-', label='HafenCity')
    axs[1].plot((s - BASE_XY[1]) / D, ds, 'k--', label='SWiFT lookup')
    axs[1].set(xlabel='(y - y_hub) / D', title='cross-stream at 3 D (hub height)')
    s, dh, ds = profiles[('vert', 3)]
    axs[2].plot(dh, (s - HUB[2]) / D, 'r-')
    axs[2].plot(ds, (s - HUB[2]) / D, 'k--')
    axs[2].set(xlabel='deficit / U_hub', ylabel='(z - z_hub) / D', title='vertical at 3 D')
    for a in axs:
        a.grid(alpha=.3)
    fig.suptitle(f'{name}: U_hub {uhub:.2f} m/s, Ct {ct_applied:.3f}', fontsize=9)
    fig.tight_layout()
    fig.savefig(res / 'wake.png')
    plt.close(fig)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    a = sub.add_parser('prepare')
    a.add_argument('--from', dest='src', required=True)
    a.add_argument('--name', required=True)
    a = sub.add_parser('run')
    a.add_argument('--name', required=True)
    a.add_argument('--cpus', type=int, default=8)
    a.add_argument('--memory', default='4g')
    a = sub.add_parser('check')
    a.add_argument('--name', required=True)
    a.add_argument('--base-run', required=True)
    n = p.parse_args()
    if n.cmd == 'prepare':
        prepare(n.src, n.name)
    elif n.cmd == 'run':
        run(n.name, n.cpus, n.memory)
    else:
        check(n.name, n.base_run)
