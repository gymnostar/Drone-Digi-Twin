"""Step 2: build one OpenFOAM case for one city tile.

Usage:
    python3 windtiles/case.py --tile blocks_0000 --h 2 [--rot 0] [--down 8] [--iters 3000] [--np 8]
Then run it with windtiles/run_case.sh <run name>, and extract the wind with windtiles/extract.py.

Choices (decided 5 Dec 2026, see docs/2026-12-05-status/step2-meshing.html):
- Solver setup copied from Fausto's validated HafenCity case (scenes/hafencity/scripts/prepare.py): steady RANS,
  realizable k-epsilon, upwind, wall functions, atmospheric log-law inlet, slip sides and top.
- Domain sized by the tile's tallest building H (D3): 5H upstream, 5H to each side, top max(6H, 120 m), `--down` H downstream.
- Inflow (D4, simplified 5 Dec): a log-law wind profile at the inlet, and the same roughness z0 = 0.1 m on all the
  ground, so the profile arrives unchanged at the tile (one number, no roughness change inside the domain).
- Mesh (D1): 16 m background cells, halved per level. Building surfaces get cell size h (`--h`), the "near zone"
  around the tile (where the drone planes are) gets 2h. h must be 16 / 2^k: 4, 2, 1 or 0.5 m.
- Wind always blows along +x. `--rot k` turns the tile k quarter turns counter-clockwise first, which gives the
  other wind directions; extract.py turns the wind back into the tile frame. Quarter turns keep the 1 m grid exact.
- Output: u, v, w at 15, 30, 45 and 60 m above the ground, at the 128 x 128 cell centres of the tile.
"""
import argparse
import json
import math
import struct
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TILES = HERE / 'data/tiles'
RUNS = HERE / 'data/runs'

BASE = 16.0                       # m, background cell
UREF, ZREF = 10.0, 60.0           # m/s at 60 m (results are divided by UREF; Reynolds independence)
Z0 = 0.1                          # m, ground roughness and inlet profile
KAPPA, CMU = 0.41, 0.09
PLANES = (15.0, 30.0, 45.0, 60.0) # m, the radio team's drone altitudes
HALF, N = 64.0, 128               # tile half-side, cells per side (1 m)


def read_ply(path):
    """Vertices (n, 3) and triangles (m, 3) of a binary little-endian PLY with float xyz and uchar/int face lists."""
    raw = path.read_bytes()
    end = raw.index(b'end_header\n') + len(b'end_header\n')
    head = raw[:end].decode().splitlines()
    nv = int(next(l for l in head if l.startswith('element vertex')).split()[-1])
    nf = int(next(l for l in head if l.startswith('element face')).split()[-1])
    v = np.frombuffer(raw, '<f4', nv * 3, end).reshape(nv, 3).astype(float)
    rec = np.frombuffer(raw, np.dtype([('n', 'u1'), ('i', '<i4', 3)]), nf, end + nv * 12)
    if (rec['n'] != 3).any():
        raise ValueError(f'{path}: only triangles are supported')
    return v, rec['i'].astype(int)


def write_stl(path, v, f, name):
    """ASCII STL; normals from the triangle winding (the generator writes outward-facing closed meshes)."""
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    n = np.cross(b - a, c - a)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    out = [f'solid {name}']
    for k in range(len(f)):
        out.append(f' facet normal {n[k,0]:.6e} {n[k,1]:.6e} {n[k,2]:.6e}\n  outer loop')
        out += [f'   vertex {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}' for p in (a[k], b[k], c[k])]
        out.append('  endloop\n endfacet')
    out.append(f'endsolid {name}')
    path.write_text('\n'.join(out) + '\n')


RAMP = 32.0                       # m, the tile terrain is blended linearly to z = 0 over this distance outside the tile


def write_terrain(path, ground_ply, rot, x0, x1, y1):
    """Terrain sheet for snappyHexMesh: the tile's ground grid, a ramp to z = 0 around it, and flat ground out to the
    domain edges (so the inflow profile still starts at z = 0, and there is no step at the tile border)."""
    v, _ = read_ply(ground_ply)
    n = int(round(np.sqrt(len(v))))
    order = np.lexsort((v[:, 0], v[:, 1]))
    z = v[order, 2].reshape(n, n)                        # [iy, ix] on x, y = -64..64 step 128/(n-1)
    step = 2 * HALF / (n - 1)
    m = int(round(RAMP / step))
    c = np.arange(-m, n + m) * step - HALF               # extended grid coordinates
    X, Y = np.meshgrid(c, c)
    ix = np.clip(np.arange(-m, n + m), 0, n - 1)
    Z = z[np.ix_(ix, ix)]                                # nearest edge value outside the tile
    dx = np.maximum(np.abs(X) - HALF, 0)
    dy = np.maximum(np.abs(Y) - HALF, 0)
    Z = Z * np.clip(1 - np.hypot(dx, dy) / RAMP, 0, 1)
    P = np.stack([X, Y, Z], -1)
    P[..., :2] = rot2(P[..., :2], rot)
    k = len(c)
    idx = np.arange(k * k).reshape(k, k)
    a, b, cc, d = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, 1:].ravel(), idx[1:, :-1].ravel()
    tris = [np.stack([a, b, cc], 1), np.stack([a, cc, d], 1)]
    pts = P.reshape(-1, 3)
    # flat frame from the ramp square (z = 0 on its border) to beyond the domain edges
    e = HALF + RAMP
    X0, X1, Y1 = x0 - 50, x1 + 50, y1 + 50
    frame = np.array([[X0, -Y1, 0], [X1, -Y1, 0], [X1, Y1, 0], [X0, Y1, 0], [-e, -e, 0], [e, -e, 0], [e, e, 0], [-e, e, 0]])
    o = len(pts)
    q = [(0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    ft = np.array([[o + i, o + j, o + kk] for i, j, kk, l in q] + [[o + i, o + kk, o + l] for i, j, kk, l in q])
    write_stl(path, np.vstack([pts, frame]), np.vstack(tris + [ft]), 'terrain')


def rot2(xy, k):
    """Rotate points k quarter turns counter-clockwise about the origin."""
    c, s = [(1, 0), (0, 1), (-1, 0), (0, -1)][k % 4]
    return np.stack([c * xy[..., 0] - s * xy[..., 1], s * xy[..., 0] + c * xy[..., 1]], -1)


def foam(kind, obj, body):
    return f'FoamFile {{ version 2.0; format ascii; class {kind}; object {obj}; }}\n' + body.strip() + '\n'


def up(x):
    return math.ceil(x / BASE) * BASE


def build(tile, h, rot=0, down=8.0, iters=3000, nproc=8, name=None, uref=UREF):
    level = round(math.log2(BASE / h))
    if not (1 <= level <= 6 and abs(BASE / 2 ** level - h) < 1e-9):
        raise ValueError('h must be 16 / 2^k, e.g. 4, 2, 1 or 0.5 m')
    tdir = TILES / tile
    hm = np.load(tdir / 'height_map.npz')
    hilly = np.ptp(hm['terrain']) > 1e-6
    H = float(hm['surface'].max() - hm['terrain'].min())
    name = name or f'{tile}_h{h:g}_r{rot}'
    case = RUNS / name
    if case.exists():
        raise FileExistsError(f'{case} exists; delete it or choose another --name')
    for sub in ('0', 'constant/triSurface', 'system'):
        (case / sub).mkdir(parents=True)

    def put(rel, kind, obj, text):
        (case / rel).write_text(foam(kind, obj, text))

    # geometry, turned so that the wind (+x) meets the tile from the chosen side
    v, f = read_ply(tdir / 'meshes/buildings.ply')
    v[:, :2] = rot2(v[:, :2], rot)
    write_stl(case / 'constant/triSurface/buildings.stl', v, f, 'buildings')

    # domain (D3), rounded outward to whole background cells
    x0, x1 = -up(HALF + 5 * H), up(HALF + down * H)
    y1 = up(HALF + 5 * H)
    zt = up(max(6 * H, 2 * ZREF))
    ztop_near = max(1.5 * H, PLANES[-1] + 6)
    near = (-(HALF + H), -(HALF + H), -1.0, HALF + 3 * H, HALF + H, ztop_near)
    zb = -BASE if hilly else 0.0                      # hilly: start one cell lower, the terrain sheet cuts the mesh
    nx, ny, nz = round((x1 - x0) / BASE), round(2 * y1 / BASE), round((zt - zb) / BASE)
    if hilly:
        write_terrain(case / 'constant/triSurface/terrain.stl', tdir / 'meshes/ground.ply', rot, x0, x1, y1)

    put('system/blockMeshDict', 'dictionary', 'blockMeshDict', f'''
convertToMeters 1;
vertices (({x0:g} {-y1:g} {zb:g}) ({x1:g} {-y1:g} {zb:g}) ({x1:g} {y1:g} {zb:g}) ({x0:g} {y1:g} {zb:g})
 ({x0:g} {-y1:g} {zt:g}) ({x1:g} {-y1:g} {zt:g}) ({x1:g} {y1:g} {zt:g}) ({x0:g} {y1:g} {zt:g}));
blocks (hex (0 1 2 3 4 5 6 7) ({nx} {ny} {nz}) simpleGrading (1 1 1));
edges ();
boundary (
 inlet {{type patch; faces ((0 4 7 3));}}
 outlet {{type patch; faces ((1 2 6 5));}}
 sides {{type patch; faces ((0 1 5 4) (3 7 6 2));}}
 top {{type patch; faces ((4 5 6 7));}}
 ground {{type wall; faces ((0 3 2 1));}}
);
mergePatchPairs ();
''')
    terrain_geom = ' terrain.stl {type triSurfaceMesh; name terrain;}\n' if hilly else ''
    terrain_ref = f' terrain {{level ({level - 1} {level - 1}); patchInfo {{type wall;}}}}' if hilly else ''
    put('system/snappyHexMeshDict', 'dictionary', 'snappyHexMeshDict', f'''
castellatedMesh true; snap true; addLayers false;
geometry {{
 buildings.stl {{type triSurfaceMesh; name buildings;}}
{terrain_geom} near {{type searchableBox; min ({near[0]:g} {near[1]:g} {near[2]:g}); max ({near[3]:g} {near[4]:g} {near[5]:g});}}
}}
castellatedMeshControls
{{
 maxLocalCells 50000000; maxGlobalCells 50000000; minRefinementCells 0;
 nCellsBetweenLevels 3; maxLoadUnbalance 0.2; features ();
 refinementSurfaces {{buildings {{level ({level} {level}); patchInfo {{type wall;}}}}{terrain_ref}}} resolveFeatureAngle 30;
 refinementRegions {{near {{mode inside; levels ((1e15 {level - 1}));}}}}
 locationInMesh ({x0 + 5.3:g} 0.37 {zt - 5.3:g}); allowFreeStandingZoneFaces true;
}}
snapControls {{nSmoothPatch 3; tolerance 2; nSolveIter 30; nRelaxIter 5; nFeatureSnapIter 10;
 implicitFeatureSnap true; explicitFeatureSnap false;}}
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

    ustar = KAPPA * uref / math.log((ZREF + Z0) / Z0)
    k_in = ustar ** 2 / math.sqrt(CMU)
    eps_in = ustar ** 3 / (KAPPA * (ZREF + Z0))
    abl = f'flowDir (1 0 0); zDir (0 0 1); Uref {uref}; Zref {ZREF}; z0 uniform {Z0}; zGround uniform 0; d uniform 0;'
    walls = lambda t: f'ground {{{t}}} buildings {{{t}}}' + (f' terrain {{{t}}}' if hilly else '')
    zg, slip = 'zeroGradient', 'sides {type slip;} top {type slip;}'
    fields = {
        'U': ('volVectorField', '[0 1 -1 0 0 0 0]', f'({0.9 * uref} 0 0)',
              f'inlet {{type atmBoundaryLayerInletVelocity; {abl} value uniform ({uref} 0 0);}}\n'
              f'outlet {{type inletOutlet; inletValue uniform (0 0 0); value uniform ({uref} 0 0);}}\n'
              + walls('type noSlip;') + '\n' + slip),
        'p': ('volScalarField', '[0 2 -2 0 0 0 0]', '0',
              f'inlet {{type {zg};}} outlet {{type fixedValue; value uniform 0;}}\n'
              + walls(f'type {zg};') + f'\nsides {{type {zg};}} top {{type {zg};}}'),
        'k': ('volScalarField', '[0 2 -2 0 0 0 0]', f'{k_in}',
              f'inlet {{type atmBoundaryLayerInletK; {abl} value uniform {k_in};}}\n'
              f'outlet {{type inletOutlet; inletValue uniform {k_in}; value uniform {k_in};}}\n'
              + walls(f'type kqRWallFunction; value uniform {k_in};') + f'\nsides {{type {zg};}} top {{type {zg};}}'),
        'epsilon': ('volScalarField', '[0 2 -3 0 0 0 0]', f'{eps_in}',
              f'inlet {{type atmBoundaryLayerInletEpsilon; {abl} value uniform {eps_in};}}\n'
              f'outlet {{type inletOutlet; inletValue uniform {eps_in}; value uniform {eps_in};}}\n'
              + walls(f'type epsilonWallFunction; value uniform {eps_in};') + f'\nsides {{type {zg};}} top {{type {zg};}}'),
        'nut': ('volScalarField', '[0 2 -1 0 0 0 0]', '0',
              'inlet {type calculated; value uniform 0;} outlet {type calculated; value uniform 0;}\n'
              f'ground {{type atmNutkWallFunction; z0 uniform {Z0}; value uniform 0;}}\n'
              'buildings {type nutkWallFunction; value uniform 0;}\n'
              + (f'terrain {{type atmNutkWallFunction; z0 uniform {Z0}; value uniform 0;}}\n' if hilly else '')
              +
              'sides {type calculated; value uniform 0;} top {type calculated; value uniform 0;}'),
    }
    for fld, (kind, dims, val, bnd) in fields.items():
        put(f'0/{fld}', kind, fld,
            f'dimensions {dims};\ninternalField uniform {val};\nboundaryField {{\n{bnd}\n}}')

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
    put('system/fvSolution', 'dictionary', 'fvSolution', '''
solvers {
 p {solver GAMG; tolerance 1e-7; relTol .05; smoother GaussSeidel;}
 "(U|k|epsilon)" {solver smoothSolver; smoother symGaussSeidel; tolerance 1e-8; relTol .1;}
}
SIMPLE {nNonOrthogonalCorrectors 1; consistent yes;
 residualControl {p 1e-7; U 1e-7; "(k|epsilon)" 1e-7;}}   // effectively off: run all iterations, judge convergence at the probes
relaxationFactors {equations {U .9; ".*" .9;}}
''')
    put('system/decomposeParDict', 'dictionary', 'decomposeParDict', f'numberOfSubdomains {nproc};\nmethod scotch;')

    # convergence probes: 3 x 3 over the tile at 30 m and 65 m (in the run frame); points inside buildings are skipped
    probes = [(x, y, z) for z in (30.0, 65.0) for x in (-40, 0, 40) for y in (-40, 0, 40)]
    put('system/controlDict', 'dictionary', 'controlDict', f'''
application simpleFoam; startFrom latestTime; startTime 0; stopAt endTime;
endTime {iters}; deltaT 1; writeControl timeStep; writeInterval {iters};
purgeWrite 1; writeFormat ascii; writePrecision 7; timeFormat general; timePrecision 8;
runTimeModifiable true;
functions
{{
 // mean over the last 300 iterations: equals U when the run is steady; smooths the few runs whose wake oscillates
 // (steady RANS limit cycle, e.g. canyon_0028: one probe swinging 0.17-0.24 U_ref, period ~300 iterations)
 fieldAverage {{type fieldAverage; libs (fieldFunctionObjects); writeControl writeTime; timeStart {max(iters - 300, 0)};
 fields (U {{mean on; prime2Mean off; base iteration;}});}}
 probes {{type probes; libs (sampling); fields (U); writeControl timeStep; writeInterval 10;
 probeLocations ({' '.join(f'({x:g} {y:g} {z:g})' for x, y, z in probes)});}}
}}
''')
    # sampling points: the tile's 128 x 128 cell centres at each plane height, turned into the run frame
    c = np.arange(N) - HALF + 0.5
    X, Y = np.meshgrid(c, c)                             # [iy, ix] like height_map.npz
    run_xy = rot2(np.stack([X, Y], -1), rot)
    pts = '\n'.join(f'({run_xy[i, j, 0]:g} {run_xy[i, j, 1]:g} {z:g})'
                    for z in PLANES for i in range(N) for j in range(N))
    put('system/samplePlanes', 'dictionary', 'samplePlanes',
        'type sets; libs (sampling); interpolationScheme cellPoint; setFormat raw; fields (U UMean);\n'
        f'sets {{planes {{type cloud; axis xyz; points (\n{pts}\n);}}}}')
    (case / 'Allrun').write_text(ALLRUN.replace('@NP@', str(nproc)))
    (case / 'Allrun').chmod(0o755)
    (case / 'case.foam').touch()

    params = dict(name=name, tile=tile, h_m=h, level=level, rot_quarter_turns=rot, H_m=H, down_H=down, iterations=iters,
                  nproc=nproc, domain=dict(x=[x0, x1], y=[-y1, y1], z=[0, zt]),
                  near_zone=dict(min=near[:3], max=near[3:], cell_m=2 * h), base_cell_m=BASE,
                  inflow=dict(Uref=uref, Zref=ZREF, z0=Z0, ustar=ustar),
                  planes_m=PLANES, background_cells=nx * ny * nz, hilly=bool(hilly))
    (case / 'parameters.json').write_text(json.dumps(params, indent=2) + '\n')
    return case, params


ALLRUN = r'''#!/bin/bash
# mesh -> solve -> sample, timing each stage into cost.json. Run inside the OpenFOAM environment (run_case.sh does that).
cd "${0%/*}" || exit 1
. $WM_PROJECT_DIR/bin/tools/RunFunctions
t0=$(date +%s)
runApplication blockMesh && runApplication snappyHexMesh -overwrite && runApplication checkMesh || exit 1
t1=$(date +%s)
runApplication decomposePar -force && runParallel -np @NP@ simpleFoam && runApplication reconstructPar -latestTime || exit 1
rm -rf processor*
t2=$(date +%s)
runApplication postProcess -func samplePlanes -latestTime || exit 1
runApplication -s cellsizes postProcess -funcs '(writeCellCentres writeCellVolumes)' -time 0
t3=$(date +%s)
printf '{"mesh_s": %d, "solve_s": %d, "sample_s": %d}\n' $((t1-t0)) $((t2-t1)) $((t3-t2)) > cost.json
'''

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--tile', required=True)
    p.add_argument('--h', type=float, default=2.0, help='cell size at building surfaces, m (16/2^k)')
    p.add_argument('--rot', type=int, default=0, help='quarter turns of the tile before the wind (+x) hits it')
    p.add_argument('--down', type=float, default=8.0, help='downstream domain length in H')
    p.add_argument('--iters', type=int, default=3000)
    p.add_argument('--np', type=int, default=8)
    p.add_argument('--name')
    p.add_argument('--uref', type=float, default=UREF, help='inflow speed at 60 m, m/s (Reynolds-independence check)')
    a = p.parse_args()
    case, params = build(a.tile, a.h, a.rot, a.down, a.iters, a.np, a.name, a.uref)
    print(case)
    print(json.dumps(params, indent=2))
