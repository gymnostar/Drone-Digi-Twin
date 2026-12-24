"""The whole chain on a real place: a 128 x 128 m piece of the DLR campus in Oberpfaffenhofen.

    .venv/bin/python planner/demo.py tile      # height map and meshes from reference/dlr/geometry/
    (wind: copy the tile folder to wind/data/tiles/, then wind/case.py --tile dlr_campus --h 2 --name dev_dlr_campus_r0,
     wind/run_case.sh and wind/extract.py with the same name)
    .venv/bin/python planner/demo.py signal    # ray-traced signal of all 24 candidates; needs sionna-rt
    .venv/bin/python planner/demo.py locate    # routes, positions found, results/demo.json and demo.png

`tile` and `signal` need trimesh and the radio group's dataset-generation/ folder (--radio-repo), so that meshes, materials
and ray tracing are the same as in their tiles. The measured signal is ray-traced, not flown: it tests the chain on real
buildings, not on real radio waves.
The 24 candidates are split at random into 8 groups of 3. For each group the route is planned for the other 21, and the
3 hidden ones are then located from the signal along it.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

import fields
import locate
import mission
import planners
import tiles
from run import OUT, make_wind

NAME = 'dlr_campus'
CORNER = (-332.0, 372.0)         # m, south-west corner in the frame of the DLR geometry (x = east, y = north)
FOLDER = tiles.DATA / 'scenes' / NAME
SEED = 2026
RAYS = 3e7                       # per map; repeats the radio group's maps to 0.3-0.5 dB
SPARE = 3.0                      # m of extra building below the ground, so that no gap opens under a wall


def heights(triangles, x, y):
    """Highest surface at every point of the grid x, y; NaN where there is none."""
    out = np.full((len(y), len(x)), np.nan)
    for a, b, c in triangles:
        area = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
        cols = slice(*np.searchsorted(x, (min(a[0], b[0], c[0]), max(a[0], b[0], c[0]) + 1e-9)))
        rows = slice(*np.searchsorted(y, (min(a[1], b[1], c[1]), max(a[1], b[1], c[1]) + 1e-9)))
        if abs(area) < 1e-9:
            continue
        X, Y = np.meshgrid(x[cols], y[rows])
        u = ((X - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (Y - a[1])) / area
        v = ((b[0] - a[0]) * (Y - a[1]) - (X - a[0]) * (b[1] - a[1])) / area
        z = np.where((u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9), a[2] + u * (b[2] - a[2]) + v * (c[2] - a[2]), np.nan)
        out[rows, cols] = np.fmax(out[rows, cols], z)
    return out


def make_tile():
    import trimesh
    import generate_city_scenes as gen
    geometry = Path(__file__).resolve().parents[1] / 'reference/dlr/geometry'
    ground, houses = (trimesh.load(geometry / f'{n}_mm.stl') for n in ('terrain', 'buildings'))
    for m in (ground, houses):
        m.apply_scale(1e-3)                                              # mm to m
        m.apply_translation((-CORNER[0] - tiles.EDGE, -CORNER[1] - tiles.EDGE, 0))
    corners = np.arange(tiles.N + 1) - tiles.EDGE
    terrain = heights(ground.triangles, corners, corners)
    kept = []
    for house in houses.split(only_watertight=False):                    # whole buildings, also where they leave the tile
        inside = np.isfinite(heights(house.triangles, tiles.AXIS, tiles.AXIS)).sum()
        if inside:
            kept.append(house)
            print(f'building {len(kept)}: {inside} of {house.area_faces[house.face_normals[:, 2] > 0.1].sum():.0f} m2 roof in the tile, closed {house.is_watertight}')
    surface = np.fmax.reduce([heights(h.triangles, tiles.AXIS, tiles.AXIS) for h in kept])
    built = np.isfinite(surface)
    centre = heights(ground.triangles, tiles.AXIS, tiles.AXIS)
    zero = np.percentile(centre[~built], 5)                              # height 0 = low ground: the ground then lies at 0 to 2 m
                                                                         # and no roof within 1 m of 15 or 30 m, as in the group's tiles
    terrain, centre, surface = terrain - zero, centre - zero, surface - zero
    vertices, faces, n = [], [], 0
    for house in kept:
        v = house.vertices - (0, 0, zero)
        v[v[:, 2] < v[:, 2].min() + 0.01, 2] -= SPARE
        house.fix_normals()
        vertices.append(v)
        faces.append(house.faces + n)
        n += len(v)
    (FOLDER / 'meshes').mkdir(parents=True, exist_ok=True)
    gen.write_ply(FOLDER / 'meshes/ground.ply', *gen.ground_mesh(corners, corners, terrain, False))
    gen.write_ply(FOLDER / 'meshes/buildings.ply', np.vstack(vertices), np.vstack(faces))
    gen.write_xml(FOLDER / f'{NAME}.xml')
    np.savez(FOLDER / 'height_map.npz', x=tiles.AXIS, y=tiles.AXIS, terrain=centre, surface=np.where(built, surface, centre),
             occupancy=built.astype(np.float32))

    # candidate transmitters by the rules of the radio group's tiles
    rng = np.random.default_rng(SEED)
    wall = ndimage.distance_transform_edt(~built)
    places = []
    for x, y in rng.uniform(-tiles.EDGE + gen.EDGE_MARGIN, tiles.EDGE - gen.EDGE_MARGIN, (4000, 2)):
        cell = tiles.cell(y), tiles.cell(x)
        top = min(gen.STATION_HEIGHT_AGL[1], 15.0 - gen.PLANE_CLEARANCE - centre[cell])
        if wall[cell] >= gen.BUILDING_MARGIN + 1 and all(np.hypot(x - p[0], y - p[1]) >= gen.STATION_MIN_SPACING for p in places):
            places.append((x, y, centre[cell] + rng.uniform(gen.STATION_HEIGHT_AGL[0], top)))
        if len(places) == gen.N_STATIONS:
            break
    np.savez(FOLDER / 'sources.npz', positions=np.array(places))
    roof = (surface - centre)[built]
    (FOLDER / 'meta.json').write_text(json.dumps(dict(family='real', corner=CORNER, zero_height=float(zero), buildings=len(kept))))
    print(f'{len(kept)} buildings, {built.mean():.0%} built, roofs {np.percentile(roof, (5, 50, 100)).round(1)} m above ground,'
          f' open ground {np.percentile(centre[~built], (0, 5, 95, 100)).round(1)} m, {len(places)} candidates')


def trace_signal():
    import mitsuba
    mitsuba.set_variant('llvm_ad_mono_polarized')
    from common import RT_DEFAULTS, load_radio_scene, radio_map
    from sionna.rt import RadioMapSolver, Transmitter
    scene, solver = load_radio_scene(FOLDER / f'{NAME}.xml', RT_DEFAULTS['frequency']), RadioMapSolver()
    source = Transmitter(name='source', position=[0.0, 0.0, 5.0])
    scene.add(source)
    out = {}
    for h in mission.ALTITUDES:
        gain = []
        for place in tiles.load(NAME).sources:
            source.position = [float(v) for v in place]
            m = radio_map(solver, scene, h, 2 * tiles.EDGE, tiles.CELL, RAYS, RT_DEFAULTS['max_depth'], True, True)
            gain.append(10 * np.log10(np.maximum(np.array(m.path_gain)[0], 1e-15)))
        out[f'{h:g}'] = np.array(gain, np.float32)
        print(h, 'm traced', flush=True)
    np.savez_compressed(FOLDER / 'traced.npz', **out)


def locate_hidden():
    tile = tiles.load(NAME)
    grid = locate.possible_positions(tile)
    truth, groups = tile.sources, np.random.default_rng(SEED).permutation(len(tile.sources)).reshape(-1, 3)
    out, flights = {}, {}
    for h in mission.ALTITUDES:
        air, wind = mission.Airspace(tile, h), make_wind('cfd', 'dev_', tile, h, 0)
        with np.load(FOLDER / 'traced.npz') as d:
            traced = d[f'{h:g}'].astype(float)
        maps = locate.predictions(tile, h, np.concatenate([truth, grid]))
        candidate, maps = maps[:len(truth)], maps[len(truth):]
        real, predicted = traced[:, air.legal], candidate[:, air.legal]
        either = mission.heard(real) | mission.heard(predicted)
        belief, rng, rows = planners.Belief(air, wind), np.random.default_rng([SEED, int(h)]), []
        for hidden in groups:
            problem = planners.Problem(air, mission.heard(candidate[np.setdiff1d(np.arange(len(truth)), hidden)]), belief.reachable)
            orders = dict(greedy=planners.greedy(problem, belief), lawnmower=planners.best_lawnmower(belief))
            orders['search'] = planners.energy_search(problem, belief, planners.cover_tour(problem, belief)[0])
            row = {}
            for key, order in orders.items():
                path, speeds = planners.build(belief, order)
                pts = mission.listen(path, np.zeros((1, tiles.N, tiles.N), bool))[0]
                flown = mission.score(path, speeds, mission.heard(traced), wind)
                found = []
                for k in hidden:
                    level = locate.measure(locate.along(traced[k][None], pts)[0], rng)
                    if np.isnan(level).all():
                        found.append(dict(source=int(k), heard=0, error_m=None))
                        continue
                    place = grid[locate.misfit(level, locate.along(maps, pts), locate.ANY_POWER).argmin()]
                    if_known = grid[locate.misfit(level, locate.along(maps, pts)).argmin()]          # transmit power known
                    loudest = pts[np.nanargmax(level)]
                    found.append(dict(source=int(k), heard=int((~np.isnan(level)).sum()), true=truth[k].round(1).tolist(), found=place.round(1).tolist(),
                                      error_m=round(float(np.hypot(*(place - truth[k])[:2])), 1),
                                      known_power_error_m=round(float(np.hypot(*(if_known - truth[k])[:2])), 1), loudest_error_m=round(float(np.hypot(*(loudest - truth[k][:2]))), 1)))
                row[key] = dict(energy_J=round(flown['energy_J']), time_s=round(flown['time_s'], 1), length_m=round(flown['length_m']), stops=len(order),
                                over_airspeed=flown['over_airspeed'], battery_left=round(flown['soc'], 3), points=len(pts), hidden=found)
                if key == 'search' and not rows:
                    flights[h] = path, belief.air.xyz[order], wind.field, air, found
            rows.append(row)
            print(h, {k: (v['energy_J'], [f['error_m'] for f in v['hidden']]) for k, v in row.items()}, flush=True)
        table = {}

        def median(key, name):
            return float(np.median([f[name] for r in rows for f in r[key]['hidden'] if f['heard']]))
        for key in rows[0]:
            error = [f['error_m'] for r in rows for f in r[key]['hidden']]
            heard = [e for e in error if e is not None]
            table[key] = dict(energy_kJ=round(float(np.median([r[key]['energy_J'] for r in rows])) / 1000, 2), time_s=float(np.median([r[key]['time_s'] for r in rows])),
                              transmitters=len(error), heard=len(heard), median_error_m=median(key, 'error_m'), within_10_m=sum(e <= 10 for e in heard),
                              known_power_median_error_m=median(key, 'known_power_error_m'),
                              known_power_within_10_m=sum(f['heard'] > 0 and f['known_power_error_m'] <= 10 for r in rows for f in r[key]['hidden']),
                              median_loudest_error_m=median(key, 'loudest_error_m'),
                              over_airspeed=sum(r[key]['over_airspeed'] for r in rows))
        out[f'{h:g} m'] = dict(network_mean_error_dB=round(float(np.abs(real - predicted)[either].mean()), 1), positions_tried=len(grid),
                               network_agrees_on_heard=round(float((mission.heard(real) == mission.heard(predicted)).mean()), 3), planners=table, groups=rows)
        print(h, json.dumps({k: v for k, v in out[f'{h:g} m'].items() if k != 'groups'}, indent=1))
    OUT.mkdir(exist_ok=True)
    (FOLDER / 'cases.json').write_text(json.dumps(out))                  # every flight and position, too long for Git
    summary = {h: {k: v for k, v in r.items() if k != 'groups'} for h, r in out.items()}
    (OUT / 'demo.json').write_text(json.dumps(dict(place='DLR Oberpfaffenhofen', corner=CORNER, wind_m_s_at_60_m=fields.U_REF,
                                                   noise_dB=locate.NOISE_DB, results=summary), indent=1) + '\n')
    plot(tile, flights, out, OUT / 'demo.png')


def plot(tile, flights, out, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    ink, muted = '#0b0b0b', '#52514e'
    plt.rcParams.update({'font.size': 11, 'text.color': ink, 'axes.edgecolor': muted, 'xtick.color': muted, 'ytick.color': muted})
    fig, axes = plt.subplots(1, len(flights), figsize=(1.9 + 6.4 * len(flights), 7.6), layout='constrained', squeeze=False)
    axes = axes[0]
    side = dict(origin='lower', extent=(-64, 64, -64, 64))
    for ax, (h, (route, stops, wind, air, found)) in zip(axes, flights.items()):
        speed = np.hypot(wind[..., 0], wind[..., 1])
        shade = ax.imshow(np.where(tile.building & (tile.surface > h), np.nan, speed), cmap='Blues', vmin=0, vmax=10, alpha=0.75, **side)
        house = ax.imshow(np.where(tile.building, tile.surface - tile.terrain, np.nan), cmap='Greys', vmin=-12, vmax=36, **side)
        at = np.arange(4, tiles.N, 9)
        X, Y = np.meshgrid(tiles.AXIS[at], tiles.AXIS[at])
        arrow = wind[np.ix_(at, at)] * (~tile.building[np.ix_(at, at)])[..., None]
        arrow = np.where(np.abs(arrow).sum(2, keepdims=True) > 0, arrow, np.nan)
        ax.quiver(X, Y, arrow[..., 0], arrow[..., 1], color='#1c4678', scale=190, width=0.0024)
        ax.plot(route[:, 0], route[:, 1], color='#4a3aa7', lw=3, solid_joinstyle='round')
        ax.plot(stops[:, 0], stops[:, 1], 'o', color='#4a3aa7', ms=8, mec='white')
        ax.plot(*route[0, :2], 's', color=ink, ms=11, mec='white')
        for f in found:
            if f['heard']:
                ax.plot(*zip(f['true'][:2], f['found'][:2]), color='#eb6834', lw=1.5)
                ax.plot(*f['true'][:2], '*', color='#eda100', ms=20, mec=ink)
                ax.plot(*f['found'][:2], 'X', color='#eb6834', ms=11, mec='white')
                ax.annotate(f"{f['error_m']:.0f} m off", f['true'][:2], (0, -26), textcoords='offset points', weight='bold', ha='center',
                            bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='none', alpha=0.85))
        best = out[f'{h:g} m']['groups'][0]['search']
        ax.set_title(f"Drone at {h:g} m: {best['energy_J'] / 1000:.1f} kJ, {best['time_s']:.0f} s, {best['length_m']} m flown", loc='left', weight='bold')
        ax.set(xlim=(-64, 64), ylim=(-64, 64), xlabel='metres east')
    axes[0].set_ylabel('metres north')
    fig.colorbar(house, ax=axes[-1], shrink=0.7, pad=0.02, label='building height (m)', boundaries=np.arange(0, 31), ticks=(0, 10, 20, 30))
    fig.colorbar(shade, ax=axes[-1], shrink=0.7, pad=0.02, label='wind speed (m/s)')
    marks = [Line2D([], [], color='#4a3aa7', lw=3, marker='o', ms=8, mec='white', label='planned route and stops'),
             Line2D([], [], color=ink, lw=0, marker='s', ms=11, label='launch and landing'),
             Line2D([], [], color='#eda100', lw=0, marker='*', ms=18, mec=ink, label='hidden transmitter'),
             Line2D([], [], color='#eb6834', lw=0, marker='X', ms=11, mec='white', label='position we found')]
    fig.legend(handles=marks, loc='outside lower center', ncols=4 if len(flights) > 1 else 2, frameon=False)
    fig.savefig(path, dpi=160)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('step', choices=('tile', 'signal', 'locate'))
    ap.add_argument('--radio-repo', type=Path, help="the radio group's repository")
    a = ap.parse_args()
    if a.radio_repo:
        sys.path.insert(0, str(a.radio_repo / 'dataset-generation'))
    dict(tile=make_tile, signal=trace_signal, locate=locate_hidden)[a.step]()
