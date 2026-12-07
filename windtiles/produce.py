"""Step 3: produce the wind dataset with the mesh chosen by the mesh study (data/mesh_choice.json).

Usage: python3 windtiles/produce.py            (resumable: finished samples are skipped)
Stop cleanly after the current case:  touch windtiles/data/STOP

Order: every tile with the wind from the first direction (rot 0), in a fixed shuffled order so that any prefix of the
dataset is balanced across families and splits; then rot 2 (opposite side), then rot 1 and rot 3.
Hilly tiles included (terrain meshed since 6 Dec). Output: data/wind/ds_<tile>_r<rot>.npz/.json; failures in
data/failures.txt.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from meshstudy import one  # noqa: E402

ITERS = 600          # the 2 m pilot settled by ~150 iterations; every sample still records its own convergence


def order():
    idx = json.loads((HERE / 'data/tiles/index.json').read_text())
    tiles = [s['name'] for s in idx]
    rng = np.random.default_rng(2026)
    tiles = [tiles[i] for i in rng.permutation(len(tiles))]
    return [(t, r) for r in (0, 2, 1, 3) for t in tiles]


def main(h=None, prefix='ds_', rots=(0, 2, 1, 3)):
    """h=None: the mesh chosen by the study. A different h/prefix makes a separate set (e.g. the 2 m dev set)."""
    if h is None:
        choice = json.loads((HERE / 'data/mesh_choice.json').read_text())
        h, reason = choice['h'], choice['reason']
    else:
        reason = 'set by hand (development set)'
    iters = ITERS if h >= 2 else 1000
    todo = [(t, r) for t, r in order() if r in rots]
    print(f'mesh h = {h:g} m ({reason}), {iters} iterations, {len(todo)} samples planned, prefix {prefix}', flush=True)
    t0, done = time.time(), 0
    for tile, rot in todo:
        if (HERE / 'data/STOP').exists():
            print('STOP file found, stopping', flush=True)
            break
        name = f'{prefix}{tile}_r{rot}'
        if (HERE / f'data/wind/{name}.npz').exists():
            continue
        if one(tile, h, name, iters, rot=rot):
            done += 1
            print(f'--- {done} new samples, {(time.time() - t0) / done / 60:.1f} min each', flush=True)


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--h', type=float, help='wall cell size (default: data/mesh_choice.json)')
    ap.add_argument('--prefix', default='ds_')
    ap.add_argument('--rots', default='0,2,1,3')
    a = ap.parse_args()
    main(a.h, a.prefix, tuple(int(r) for r in a.rots.split(',')))
