"""Build the coarse steady-RANS reference case for Hamburg HafenCity, wind from 110 deg.

Usage (needs numpy + h5py, so use the local venv):
    scenes/hafencity/.venv-local/bin/python -I scenes/hafencity/scripts/prepare.py --name ref1

Creates scenes/hafencity/runs/<name>/ with the closed city STL (geometry.py),
blockMesh/snappyHexMesh dictionaries, realizableKE + SIMPLEC setup, an
atmBoundaryLayer inlet fitted to the wind-tunnel inflow profile, and
system/sampleStations (173 station points + 2 INFLOW points, z = h + 4.75 m
in the PALM frame, wind along +x).  Then run scripts/run.py mesh|solve|sample
and scripts/evaluate.py.

Atlas runs (--from-deg THETA): the city is the turntable disc only (geometry.TURNTABLE_*), rotated about its centre
by -(110 - THETA) deg so that a wind from THETA blows along +x of the run frame; domain, mesh and inflow stay as for 110.
No stations and no turbine box.  The rotation is recorded in parameters.json under `turntable`; height2m.npy is in the run frame.

Data (CC BY 3.0, Gronemeier et al. 2021, https://doi.org/10.25835/0015082):
put the wind-tunnel measurement and simulation-input zips in data/raw/ and
unzip them there and into data/extracted/ respectively (both git-ignored):
    unzip data/raw/measurement_data_wind_tunnel_palm6_evaluation_gmd_2021.zip -d data/raw
    unzip data/raw/simulation_input_data_palm6_evaluation_gmd_2021.zip -d data/extracted
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import geometry  # noqa: E402

RAW = ROOT / 'data/raw/wind_tunnel'
# Frame origin and rotation (PALM rotation_angle 200 deg); E_UTM/N_UTM arrays in the file are not used.
E0, N0 = 571029.51009157, 5932568.26692338
EX = (math.sin(math.radians(290)), math.cos(math.radians(290)))
EY = (math.sin(math.radians(200)), math.cos(math.radians(200)))
QUAY = 4.75                      # heights in the tunnel files are measured from quay level
UREF, ZREF, Z0, KAPPA, CMU = 10., 50. + QUAY, 0.66, 0.41, 0.09
Z0_GROUND = 0.01
# Domain: split at 3456 so that the rough `upstream` patch ends on a base-cell face (about x = 3450).
XS = [3296., 3456., 5600.]
YB_DEFAULT = (400., 2160.)
YB_ATLAS = (400., 2400.)          # atlas runs: symmetric about the turntable centre y = 1400
ZTOP = 400.
BASE = 16.
TURB_XY = (3600., 1360.)
TURB_BOX = ([3560., 1320., -1.], [3900., 1400., 80.])


def foam(kind, obj, body):
    return (f'FoamFile {{ version 2.0; format ascii; class {kind}; object {obj}; }}\n'
            + body.strip() + '\n')


def frame_xy(e, n):
    de, dn = e - E0, n - N0
    return de * EX[0] + dn * EX[1], de * EY[0] + dn * EY[1]


def stations():
    """name -> list of (height above quay, x, y) in the PALM frame."""
    out = {}
    for line in (RAW / 'Messpunkte_WR110.txt').read_text().splitlines():
        if line.startswith('#') or not line.strip():
            continue
        tag, e, n, h = line.split(',')
        x, y = frame_xy(float(e), float(n))
        out.setdefault(tag.split('_110')[0], []).append((float(h), x, y))
    return out


def fit_inflow():
    """Fit displacement d of U = u*/k ln((z-d+z0)/z0), z0 fixed, to the tunnel profile (z above quay)."""
    d = np.loadtxt(RAW / 'inflow_profile.txt', comments='#')
    z, u = d[:, 0] + QUAY, d[:, 10]                      # u_mean_adjust, normalised by the tunnel U_ref
    best = None
    for disp in np.arange(0., 40., 0.05):
        m = np.log((z - disp + Z0) / Z0)
        s = (m @ u) / (m @ m)                            # overall scale is free (U_ref is a free choice here)
        r = float(np.sqrt(np.mean((s * m - u) ** 2)))
        if best is None or r < best[0]:
            best = (r, float(disp), float(s))
    r, disp, s = best
    ustar = KAPPA * UREF / math.log((ZREF - disp + Z0) / Z0)
    return dict(d_m=disp, z0_m=Z0, ustar_m_s=ustar, rmse_normalised_speed=r,
                profile_scale_at_zref=s * math.log((ZREF - disp + Z0) / Z0),
                note='z = profile height + 4.75 m; fit over 17 points z 20-375 m; Uref 10 m/s imposed at 54.75 m')


PROBE_HEIGHTS = (20., 40., 80.)
PROBE_SPACING, PROBE_RADIUS = 170., 700.


def probe_points(h2):
    """Atlas convergence probes in the run frame: a regular 170 m grid inside the disc (radius 700 m), at z = 20, 40, 80 m.
    A point is kept at a height only if every 2 m cell within 6 m of it is lower than the height (not in or next to a solid)."""
    cx, cy = geometry.TURNTABLE_CENTRE
    n = int(PROBE_RADIUS // PROBE_SPACING)
    out = []
    for z in PROBE_HEIGHTS:
        for i in range(-n, n + 1):
            for j in range(-n, n + 1):
                x, y = cx + i * PROBE_SPACING, cy + j * PROBE_SPACING
                if math.hypot(x - cx, y - cy) > PROBE_RADIUS:
                    continue
                ix, iy = int((x - 3300) // 2), int((y - 400) // 2)
                if h2[iy - 3:iy + 4, ix - 3:ix + 4].max() < z:
                    out.append((x, y, z))
    return out


def probe_dict(h2):
    pts = probe_points(h2)
    sets = ''.join(f'\n {"z%02d" % z} {{type cloud; axis xyz; points (' + ' '.join(f'({x:.2f} {y:.2f} {z:.2f})' for x, y, zz in pts if zz == z) + ');}'
                   for z in PROBE_HEIGHTS)
    return ('type sets; libs (sampling); interpolationScheme cellPoint; setFormat raw; fields (U);\n'
            f'sets ({sets}\n);')


def main(name, base=BASE, from_deg=None):
    started = time.perf_counter()
    if Path(name).name != name:
        raise ValueError('Run name must be one directory name.')
    case = ROOT / 'runs' / name
    if case.exists():
        raise FileExistsError(f'Run exists: {case}; choose another --name')
    for sub in ['0', 'constant/triSurface', 'system']:
        (case / sub).mkdir(parents=True)

    def put(rel, kind, obj, text):
        (case / rel).write_text(foam(kind, obj, text))

    atlas = from_deg is not None
    YB = YB_ATLAS if atlas else YB_DEFAULT
    if atlas:
        h2r, clip = geometry.load_heights_turntable(from_deg)
        geo = geometry.main(case / 'constant/triSurface', h2r)
    else:
        geo = geometry.main(case / 'constant/triSurface')
    (case / 'constant/triSurface/height2m.npy').rename(case / 'height2m.npy')
    fit = fit_inflow()
    d, ustar = fit['d_m'], fit['ustar_m_s']
    k = ustar ** 2 / math.sqrt(CMU)
    eps = ustar ** 3 / (KAPPA * (ZREF - d + Z0))
    nx1, nx2, ny, nz = (max(1, round((XS[1] - XS[0]) / base)), max(1, round((XS[2] - XS[1]) / base)),
                        max(1, round((YB[1] - YB[0]) / base)), max(1, round(ZTOP / base)))
    actual = dict(dx_block1=(XS[1] - XS[0]) / nx1, dx_block2=(XS[2] - XS[1]) / nx2,
                  dy=(YB[1] - YB[0]) / ny, dz=ZTOP / nz)
    # Turbine wake refinement (turbine itself is OFF): planned tower base on the quay, 32.1 m hub, D 27 m.
    h2 = np.load(case / 'height2m.npy')                  # [ny, nx], 2 m cells, x0 3300, y0 400
    iy, ix = np.mgrid[0:h2.shape[0], 0:h2.shape[1]]
    near = np.hypot(3300 + 2 * ix + 1 - TURB_XY[0], 400 + 2 * iy + 1 - TURB_XY[1]) <= 30
    tall = near & (h2 > 6)
    turbine = dict(active=False, tower_base_xy=list(TURB_XY), base_z_m=5.0, hub_height_above_base_m=32.1, rotor_diameter_m=27.0,
                   refinement_box=dict(min=TURB_BOX[0], max=TURB_BOX[1], level=2),
                   clearance_check=dict(radius_m=30, threshold_m=6, cells_in_radius=int(near.sum()),
                                        cells_above_threshold=int(tall.sum()), max_height_in_radius_m=float(h2[near].max()),
                                        clear=not bool(tall.any()), note='height2m.npy values compared directly with 6 m'))
    params = dict(name=name, wind_from_deg=from_deg if atlas else 110, uref_m_s=UREF, zref_m=ZREF, quay_m=QUAY, inflow_fit=fit,
                  ground_z0_m=Z0_GROUND, upstream_z0_m=Z0, closure='realizableKE', scheme='upwind',
                  base_cell_m=base, base_cells=[nx1 + nx2, ny, nz], actual_cell_m=actual, turbine=turbine,
                  stopping=dict(endTime=4000, writeInterval=250, residualControl=1e-7), domain=dict(x=[XS[0], XS[2]], y=list(YB), z=[0, ZTOP]),
                  geometry=geo, k_inlet_ref=k, eps_inlet_ref=eps)
    if atlas:
        del params['turbine']
        alpha = 110. - from_deg
        params['turntable'] = dict(centre_xy=list(geometry.TURNTABLE_CENTRE), radius_m=geometry.TURNTABLE_RADIUS, from_deg=from_deg,
                                   alpha_deg=alpha, city_to_run_rotation_deg=-alpha, rotation='counter-clockwise positive, about centre_xy',
                                   height2m_frame='run frame', **clip)
    (case / 'parameters.json').write_text(json.dumps(params, indent=2) + '\n')

    put('system/blockMeshDict', 'dictionary', 'blockMeshDict', f'''
convertToMeters 1;
vertices (({XS[0]:g} {YB[0]:g} 0) ({XS[1]:g} {YB[0]:g} 0) ({XS[2]:g} {YB[0]:g} 0)
 ({XS[0]:g} {YB[1]:g} 0) ({XS[1]:g} {YB[1]:g} 0) ({XS[2]:g} {YB[1]:g} 0)
 ({XS[0]:g} {YB[0]:g} {ZTOP:g}) ({XS[1]:g} {YB[0]:g} {ZTOP:g}) ({XS[2]:g} {YB[0]:g} {ZTOP:g})
 ({XS[0]:g} {YB[1]:g} {ZTOP:g}) ({XS[1]:g} {YB[1]:g} {ZTOP:g}) ({XS[2]:g} {YB[1]:g} {ZTOP:g}));
blocks (hex (0 1 4 3 6 7 10 9) ({nx1} {ny} {nz}) simpleGrading (1 1 1)
        hex (1 2 5 4 7 8 11 10) ({nx2} {ny} {nz}) simpleGrading (1 1 1));
edges ();
boundary (
 inlet {{type patch; faces ((0 6 9 3));}}
 outlet {{type patch; faces ((2 5 11 8));}}
 sides {{type patch; faces ((0 1 7 6) (1 2 8 7) (3 9 10 4) (4 10 11 5));}}
 top {{type patch; faces ((6 7 10 9) (7 8 11 10));}}
 upstream {{type wall; faces ((0 3 4 1));}}
 ground {{type wall; faces ((1 4 5 2));}}
);
mergePatchPairs ();
''')
    # level-1 box: the 110 deg station region, or (atlas) the whole disc, since the rotated planning region can sit anywhere in it
    BOX = ('3450 500 -1', '5250 2300 90') if atlas else ('3450 600 -1', '5300 1950 90')
    turb_geom = '' if atlas else 'turbine {type searchableBox; min (3560 1320 -1); max (3900 1400 80);}\n'
    turb_region = '' if atlas else ' turbine {mode inside; levels ((1e15 2));}'
    put('system/snappyHexMeshDict', 'dictionary', 'snappyHexMeshDict', f'''
castellatedMesh true; snap true; addLayers false;
geometry {{
 city.stl {{type triSurfaceMesh; name city;}}
 box {{type searchableBox; min ({BOX[0]}); max ({BOX[1]});}}
 {turb_geom}}}
castellatedMeshControls
{{
 maxLocalCells 20000000; maxGlobalCells 20000000; minRefinementCells 0;
 nCellsBetweenLevels 2; maxLoadUnbalance 0.2; features ();
 refinementSurfaces {{city {{level (2 2); patchInfo {{type wall;}}}}}} resolveFeatureAngle 30;
 refinementRegions {{box {{mode inside; levels ((1e15 1));}}{turb_region}}}
 locationInMesh (3400 1000 200); allowFreeStandingZoneFaces true;
}}
snapControls {{nSmoothPatch 3; tolerance 2; nSolveIter 30; nRelaxIter 5; nFeatureSnapIter 10;
 implicitFeatureSnap false; explicitFeatureSnap false;}}
addLayersControls {{relativeSizes true; layers {{}} expansionRatio 1.2; finalLayerThickness .3; minThickness .1;
 nGrow 0; featureAngle 60; nRelaxIter 5; nSmoothSurfaceNormals 1; nSmoothNormals 3; nSmoothThickness 10;
 maxFaceThicknessRatio .5; maxThicknessToMedialRatio .3; minMedianAxisAngle 90; nBufferCellsNoExtrude 0; nLayerIter 50;}}
meshQualityControls {{maxNonOrtho 65; maxBoundarySkewness 4; maxInternalSkewness 4;
 maxConcave 80; minVol 1e-13; minTetQuality 1e-15; minArea -1; minTwist .02;
 minDeterminant .001; minFaceWeight .02; minVolRatio .01; minTriangleTwist -1;
 nSmoothScale 4; errorReduction .75;}}
writeFlags (); mergeTolerance 1e-6;
''')
    put('constant/transportProperties', 'dictionary', 'transportProperties',
        'transportModel Newtonian;\nnu [0 2 -1 0 0 0 0] 1.5e-5;')
    put('constant/turbulenceProperties', 'dictionary', 'turbulenceProperties',
        'simulationType RAS;\nRAS {RASModel realizableKE; turbulence on; printCoeffs on;}')
    # Inlet faces below the displacement height would take the log of a negative number (finest mesh only).
    # There d becomes the face height, so the profile gives zero wind; faces above d keep the fitted profile.
    abl = (f'flowDir (1 0 0); zDir (0 0 1); Uref {UREF}; Zref {ZREF}; z0 uniform {Z0}; '
           f'zGround uniform 0; d {{type expression; expression #{{ min({d:.6g}, pos().z()) #}};}}')
    walls = lambda extra: f'upstream {{{extra[0]}}} ground {{{extra[1]}}} city {{{extra[2]}}}'
    slip = 'sides {type slip;} top {type slip;}'
    zg = 'zeroGradient'
    fields = {
        'U': ('volVectorField', '[0 1 -1 0 0 0 0]', f'({0.9*UREF} 0 0)',
              f'inlet {{type atmBoundaryLayerInletVelocity; {abl} value uniform ({UREF} 0 0);}}\n'
              f'outlet {{type inletOutlet; inletValue uniform ({UREF} 0 0); value uniform ({UREF} 0 0);}}\n'
              + walls(['type noSlip;'] * 3) + '\n' + slip),
        'p': ('volScalarField', '[0 2 -2 0 0 0 0]', '0',
              f'inlet {{type {zg};}} outlet {{type fixedValue; value uniform 0;}}\n'
              + walls([f'type {zg};'] * 3) + f'\nsides {{type {zg};}} top {{type {zg};}}'),
        'k': ('volScalarField', '[0 2 -2 0 0 0 0]', f'{k}',
              f'inlet {{type atmBoundaryLayerInletK; {abl} value uniform {k};}}\n'
              f'outlet {{type inletOutlet; inletValue uniform {k}; value uniform {k};}}\n'
              + walls([f'type kqRWallFunction; value uniform {k};'] * 3) + f'\nsides {{type {zg};}} top {{type {zg};}}'),
        'epsilon': ('volScalarField', '[0 2 -3 0 0 0 0]', f'{eps}',
              f'inlet {{type atmBoundaryLayerInletEpsilon; {abl} value uniform {eps};}}\n'
              f'outlet {{type inletOutlet; inletValue uniform {eps}; value uniform {eps};}}\n'
              + walls([f'type epsilonWallFunction; value uniform {eps};'] * 3) + f'\nsides {{type {zg};}} top {{type {zg};}}'),
        'nut': ('volScalarField', '[0 2 -1 0 0 0 0]', '0',
              'inlet {type calculated; value uniform 0;} outlet {type calculated; value uniform 0;}\n'
              f'upstream {{type atmNutkWallFunction; z0 uniform {Z0}; value uniform 0;}}\n'
              f'ground {{type atmNutkWallFunction; z0 uniform {Z0_GROUND}; value uniform 0;}}\n'
              'city {type nutkWallFunction; value uniform 0;}\n'
              'sides {type calculated; value uniform 0;} top {type calculated; value uniform 0;}'),
    }
    for f, (kind, dims, value, bnd) in fields.items():
        put(f'0/{f}', kind, f, f'dimensions {dims};\ninternalField uniform {value};\nboundaryField {{\n{bnd}\n}}')
    put('system/fvSchemes', 'dictionary', 'fvSchemes', '''
ddtSchemes {default steadyState;}
gradSchemes {default Gauss linear;}
divSchemes {default none; div(phi,U) bounded Gauss upwind;
 div(phi,k) bounded Gauss upwind; div(phi,epsilon) bounded Gauss upwind;
 div((nuEff*dev2(T(grad(U))))) Gauss linear;}
laplacianSchemes {default Gauss linear corrected;}
interpolationSchemes {default linear;}
snGradSchemes {default corrected;}
wallDist {method meshWave;}
''')
    # residualControl 1e-7 is effectively off: on the finest mesh the 1e-4 stop fired at 453 iterations while the stations still moved 0.0067 U_ref.
    put('system/fvSolution', 'dictionary', 'fvSolution', '''
solvers {
 p {solver GAMG; tolerance 1e-7; relTol .05; smoother GaussSeidel;}
 "(U|k|epsilon)" {solver smoothSolver; smoother symGaussSeidel; tolerance 1e-8; relTol .1;}
}
SIMPLE {nNonOrthogonalCorrectors 1; consistent yes;
 residualControl {p 1e-7; U 1e-7; "(k|epsilon)" 1e-7;}}   // effectively off: always run the full endTime, judge convergence at the sampled points
relaxationFactors {equations {U .9; ".*" .9;}}
''')
    put('system/decomposeParDict', 'dictionary', 'decomposeParDict',
        'numberOfSubdomains 8;\nmethod scotch;')
    # Station points: per height, z = h + quay, frame coordinates.
    st = stations()
    pts, index = [], []
    for sname, rows in st.items():
        for h, x, y in rows:
            pts.append(f'({x:.4f} {y:.4f} {h + QUAY:.4f})')
            index.append(dict(station=sname, h=h, x=x, y=y, z=h + QUAY))
    # The tunnel INFLOW station (x about 2417) lies upstream of this domain: sample a proxy line at x = 3400.
    for h in (25., 50.):
        pts.append(f'(3400 {st["INFLOW"][0][2]:.4f} {h + QUAY:.4f})')
        index.append(dict(station='INFLOW_PROXY', h=h, x=3400., y=st['INFLOW'][0][2], z=h + QUAY))
    if not atlas:                                    # station sampling is only defined for the 110 deg wind-tunnel case
        (case / 'stations.json').write_text(json.dumps(index) + '\n')
        put('system/sampleStations', 'dictionary', 'sampleStations', '''
type sets; libs (sampling); interpolationScheme cellPoint; setFormat raw; fields (U k);
sets {stations {type cloud; axis xyz; points (
''' + '\n'.join(pts) + ');}}')
    probes = [f'({r[0][1]:.2f} {r[0][2]:.2f} {r[0][0] + QUAY + 20:.2f})'
              for s, r in st.items() if s in ('FG1_05', 'FG1_15', 'FG1_20', 'INFLOW')]
    if atlas:                                        # probes around the turntable centre, 100 m up
        cx, cy = geometry.TURNTABLE_CENTRE
        probes = [f'({cx + dx:.2f} {cy:.2f} 100.00)' for dx in (-400., 0., 400.)]
    if atlas:
        put('system/sampleProbes', 'dictionary', 'sampleProbes', probe_dict(h2))
    put('system/controlDict', 'dictionary', 'controlDict', f'''
application simpleFoam; startFrom startTime; startTime 0; stopAt endTime;
endTime 4000; deltaT 1; writeControl timeStep; writeInterval 250;
purgeWrite 2; writeFormat binary; writePrecision 8; timeFormat general; timePrecision 8;
runTimeModifiable true;
functions
{{
 probes {{type probes; libs (sampling); fields (U); writeControl timeStep; writeInterval 10;
 probeLocations ({' '.join(probes)});}}
 inletFlux {{type surfaceFieldValue; libs (fieldFunctionObjects); regionType patch; name inlet;
 operation sum; fields (phi); writeControl timeStep; writeInterval 50; writeFields false;}}
 outletFlux {{type surfaceFieldValue; libs (fieldFunctionObjects); regionType patch; name outlet;
 operation sum; fields (phi); writeControl timeStep; writeInterval 50; writeFields false;}}
}}
''')
    (case / 'case.foam').touch()
    (case / 'cost.prepare.json').write_text(json.dumps(dict(stage='prepare', elapsed_wall_seconds=time.perf_counter() - started), indent=2) + '\n')
    print(json.dumps(params, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--name', required=True)
    p.add_argument('--from-deg', type=float, default=None,
                   help='atlas run: wind direction in deg (compass, from); keeps only the turntable disc, rotated so the wind blows along +x')
    p.add_argument('--base', type=float, default=BASE, help='blockMesh base cell size in m (refinement levels unchanged)')
    a = p.parse_args()
    main(a.name, a.base, a.from_deg)
