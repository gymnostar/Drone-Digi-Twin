"""Headroom probe for the RL planner: before building an RL agent, check how much the wind map can save.

A coarse version of the planned environment, on the test + held-out tiles:
- 16 x 16 grid of 8 m cells at one flight altitude (30 m), cells inside buildings blocked;
- wind = the wind network's prediction (wind.api.WindModel), scaled to U_REF m/s;
- move cost = Zeng 2019 energy to fly 8 m at V_GROUND through the local wind (planner/energy.py);
- coverage = "hear" each of the tile's 24 ground stations; a station is heard from a cell if the straight
  line between them clears every building and is shorter than R_HEAR (stand-in for the RF network).

Policies compared (all evaluated with the TRUE wind energy):
- greedy_blind: picks the next cell by (new stations) / (still-air cost), routes by still-air cost;
- greedy_wind : same rule, but with the wind cost for both choice and routing;
- lawnmower_x / lawnmower_y: visit every free cell row by row along x or along y (area coverage).

Output: reference/coverage_probe/results/headroom.json and the demo tile export reference/coverage_probe/results/demo_tile.json.
"""
import heapq
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'wind'))
sys.path.insert(0, str(ROOT / 'planner'))
from api import WindModel  # noqa: E402
from energy import segment_power  # noqa: E402

TILES = ROOT / 'wind/data/tiles'
OUT = Path(__file__).resolve().parent / 'results'
N, CELL, ALT, PLANE = 16, 8.0, 30.0, 1          # grid, m, flight altitude, index of the 30 m plane
U_REF, V_GROUND, R_HEAR = 8.0, 10.0, 60.0
MODEL = 'dev_b16_d4_s0'
DEMO = 'blocks_0144'
NB = [(1, 0), (-1, 0), (0, 1), (0, -1)]


def coarse(tile, wm, rot):
    h = np.load(TILES / tile / 'height_map.npz')
    surf, terr = h['surface'], h['terrain']
    w = wm.predict(surf, terr, rot)[PLANE] * U_REF                      # (128, 128, 3) m/s, NaN in buildings
    blk = w.reshape(N, 8, N, 8, 3)
    with np.errstate(all='ignore'):
        wc = np.nanmean(blk, axis=(1, 3))                               # (16, 16, 3)
    free = (np.isfinite(blk[..., 0]).mean(axis=(1, 3)) > 0.5) & np.isfinite(wc[..., 0])
    return surf, h['x'], h['y'], wc, free


def hear_sets(tile, surf, xs, ys):
    """For every coarse cell, the set of stations with a clear line of sight within R_HEAR."""
    st = np.load(TILES / tile / 'sources.npz')['positions']             # (24, 3) in tile metres
    x0, dx = xs[0], xs[1] - xs[0]
    y0, dy = ys[0], ys[1] - ys[0]
    cx = x0 + (np.arange(N) + 0.5) * CELL - 0.5 * dx
    cy = y0 + (np.arange(N) + 0.5) * CELL - 0.5 * dy
    t = np.linspace(0, 1, 80)[1:-1]
    heard = np.zeros((N, N, len(st)), bool)
    for j in range(N):            # row = y
        for i in range(N):        # col = x
            p = np.array([cx[i], cy[j], ALT])
            for k, s in enumerate(st):
                if np.linalg.norm(p - s) > R_HEAR:
                    continue
                q = s[None] + t[:, None] * (p - s)[None]
                ii = np.clip(((q[:, 0] - x0) / dx).round().astype(int), 0, 127)
                jj = np.clip(((q[:, 1] - y0) / dy).round().astype(int), 0, 127)
                heard[j, i, k] = np.all(surf[jj, ii] < q[:, 2] - 0.5)
    return heard, st, (x0, y0, dx, dy)


def edge_cost(wc, wind_on):
    """cost[j, i, d] = J to move from cell (j, i) to its neighbour NB[d] (inf if blocked)."""
    cost = np.full((N, N, 4), np.inf)
    for j in range(N):
        for i in range(N):
            for d, (di, dj) in enumerate(NB):
                jj, ii = j + dj, i + di
                if 0 <= jj < N and 0 <= ii < N:
                    w = 0.5 * (wc[j, i] + wc[jj, ii]) if wind_on else np.zeros(3)
                    cost[j, i, d] = segment_power(np.array([di, dj, 0.]), V_GROUND, w) * CELL / V_GROUND
    return cost


def dijkstra(src, cost, free):
    dist = np.full((N, N), np.inf)
    prev = {}
    dist[src] = 0
    pq = [(0.0, src)]
    while pq:
        d0, (j, i) = heapq.heappop(pq)
        if d0 > dist[j, i]:
            continue
        for k, (di, dj) in enumerate(NB):
            jj, ii = j + dj, i + di
            if 0 <= jj < N and 0 <= ii < N and free[jj, ii]:
                nd = d0 + cost[j, i, k]
                if nd < dist[jj, ii]:
                    dist[jj, ii], prev[(jj, ii)] = nd, (j, i)
                    heapq.heappush(pq, (nd, (jj, ii)))
    return dist, prev


def path_to(prev, src, dst):
    p = [dst]
    while p[-1] != src:
        p.append(prev[p[-1]])
    return p[::-1]


def true_energy(path, cost_true):
    e = 0.0
    for (j, i), (jj, ii) in zip(path[:-1], path[1:]):
        e += cost_true[j, i, NB.index((ii - i, jj - j))]
    return e


def start_cell(free):
    for s in range(2 * N):
        for j in range(N):
            i = s - j
            if 0 <= i < N and free[j, i]:
                return (j, i)


def greedy(free, heard, cost_plan, cost_true):
    pos = start_cell(free)
    _, comp = dijkstra(pos, cost_plan, free)
    reach = np.zeros((N, N), bool)
    reach[pos] = True
    for c in comp:
        reach[c] = True
    target = heard[reach].any(axis=0)                                   # stations hearable from reachable cells
    got = heard[pos].copy()
    path = [pos]
    while (got | ~target).sum() < len(target):
        dist, prev = dijkstra(pos, cost_plan, free)
        gain = (heard & ~got).sum(axis=2)
        score = np.where((gain > 0) & np.isfinite(dist) & (dist > 0), gain / np.maximum(dist, 1e-9), -1)
        nxt = np.unravel_index(np.argmax(score), score.shape)
        seg = path_to(prev, pos, nxt)
        for c in seg[1:]:
            got |= heard[c]
        path += seg[1:]
        pos = nxt
    return path, true_energy(path, cost_true), int(target.sum())


def lawnmower(free, cost_true, axis):
    """Serpentine over all reachable free cells, connecting consecutive cells by the cheapest still-air route."""
    order = []
    for a in range(N):
        line = [(a, b) if axis == 'x' else (b, a) for b in range(N)]
        order += line if a % 2 == 0 else line[::-1]
    pos = start_cell(free)
    cost_still = edge_cost(np.zeros((N, N, 3)), False)
    dist0, _ = dijkstra(pos, cost_still, free)
    order = [c for c in order if free[c] and np.isfinite(dist0[c])]
    path = [pos]
    for c in order:
        if c == pos:
            continue
        _, prev = dijkstra(pos, cost_still, free)
        path += path_to(prev, pos, c)[1:]
        pos = c
    return true_energy(path, cost_true)


def main():
    OUT.mkdir(exist_ok=True)
    wm = WindModel(MODEL)
    idx = json.loads((TILES / 'index.json').read_text())
    tiles = [t['name'] for t in idx if t['split'] in ('test', 'ood')]
    if '--demo' in sys.argv:                      # only rebuild the demo tile export
        tiles = [DEMO]
    rows = []
    demo = None
    for n, tile in enumerate(tiles):
        surf = None
        for rot in range(4):
            surf, xs, ys, wc, free = coarse(tile, wm, rot)
            if rot == 0:
                heard, st, frame = hear_sets(tile, surf, xs, ys)
            heard_f = heard & free[..., None]
            c_true = edge_cost(wc, True)
            c_still = edge_cost(wc, False)
            pb, eb, nt = greedy(free, heard_f, c_still, c_true)
            pw, ew, _ = greedy(free, heard_f, c_true, c_true)
            lx, ly = lawnmower(free, c_true, 'x'), lawnmower(free, c_true, 'y')
            fam = next(t['family'] for t in idx if t['name'] == tile)
            rows.append(dict(tile=tile, family=fam, rot=rot, stations=nt, free=int(free.sum()),
                             greedy_blind=eb, greedy_wind=ew, steps_blind=len(pb) - 1, steps_wind=len(pw) - 1,
                             lawn_x=lx, lawn_y=ly))
            if tile == DEMO:
                demo = demo or dict(tile=tile, n=N, cell=CELL, alt=ALT, u_ref=U_REF, v_ground=V_GROUND,
                                    r_hear=R_HEAR, surface=surf[::2, ::2].round(1).tolist(),
                                    stations=[[(s[0] - frame[0]) / frame[2] / 8, (s[1] - frame[1]) / frame[3] / 8]
                                              for s in st],
                                    free=free.astype(int).tolist(),
                                    heard=[[np.flatnonzero(heard_f[j, i]).tolist() for i in range(N)] for j in range(N)],
                                    rots={})
                demo['rots'][rot] = dict(wind=np.nan_to_num(wc[..., :2]).round(2).tolist(),
                                         path_blind=[list(c) for c in pb], path_wind=[list(c) for c in pw],
                                         e_blind=eb, e_wind=ew)
        print(f'{n + 1}/{len(tiles)} {tile}', flush=True)
    if '--demo' in sys.argv:
        (OUT / 'demo_tile.json').write_text(json.dumps(demo, default=float))
        return
    (OUT / 'headroom.json').write_text(json.dumps(rows, indent=1, default=float))
    (OUT / 'demo_tile.json').write_text(json.dumps(demo, default=float))

    r = rows
    sav = np.array([1 - x['greedy_wind'] / x['greedy_blind'] for x in r])
    lawn = np.array([abs(x['lawn_x'] - x['lawn_y']) / max(x['lawn_x'], x['lawn_y']) for x in r])
    print(f'greedy wind vs blind: mean {sav.mean():.3%}, median {np.median(sav):.3%}, '
          f'p10 {np.percentile(sav, 10):.3%}, p90 {np.percentile(sav, 90):.3%}, n={len(r)}')
    print(f'lawnmower orientation gap: mean {lawn.mean():.3%}, max {lawn.max():.3%}')
    for fam in sorted({x['family'] for x in r}):
        s = np.array([1 - x['greedy_wind'] / x['greedy_blind'] for x in r if x['family'] == fam])
        print(f'  {fam:10s} {s.mean():.3%} (n={len(s)})')


if __name__ == '__main__':
    main()
