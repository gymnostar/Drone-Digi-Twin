"""The radio group's city tiles: download, geometry and the radio maps they ray-traced.

Source: Hugging Face dataset TYessine/airwise-rf-coverage-maps (public, CC BY 4.0), pinned to one revision.
Files go to coverage/data/ (ignored by Git) and are fetched on first use only.

Grid of every tile: 128 x 128 cells of 1 m, origin at the tile centre, arrays indexed [row = y, col = x], cell centres
at -63.5 ... 63.5 m. Heights are absolute (z = 0 is the dataset's datum, not the local ground).
"""
import os
import urllib.request
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

URL = 'https://huggingface.co/datasets/TYessine/airwise-rf-coverage-maps/resolve'
REVISION = 'c00b7ff8873213ed9e083125b2c101de5a6f4808'
DATA = Path(__file__).resolve().parent / 'data'
N, CELL, EDGE = 128, 1.0, 64.0                  # cells per side, cell size (m), half width of the tile (m)
AXIS = np.arange(N) - 63.5                      # cell centres, m


def fetch(path, source=f'{URL}/{REVISION}'):
    """Local copy of one file of the dataset (or of another source).
    The download goes to a temporary name, so a broken one is never reused."""
    out = DATA / path
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        part = out.with_suffix(f'.part{os.getpid()}')
        urllib.request.urlretrieve(f'{source}/{path}', part)
        os.replace(part, out)
    return out


def cell(v):
    """Index of the 1 m cell that holds coordinate v (m); points on the outer edge go to the last cell."""
    return np.clip(np.floor(np.asarray(v) + EDGE).astype(int), 0, N - 1)


@dataclass(frozen=True)
class Tile:
    name: str
    surface: np.ndarray      # (128, 128) terrain + buildings, m
    building: np.ndarray     # (128, 128) bool, True where a building stands
    sources: np.ndarray      # (24, 3) candidate transmitter positions x, y, z, m
    terrain: np.ndarray = None   # (128, 128) ground without buildings, m; Henry's wind network needs it


def load(name):
    with np.load(fetch(f'scenes/{name}/height_map.npz')) as h, np.load(fetch(f'scenes/{name}/sources.npz')) as s:
        return Tile(name, h['surface'].astype(float), h['occupancy'].astype(bool), s['positions'].astype(float),
                    h['terrain'].astype(float))


@lru_cache(maxsize=1)
def _split(split):
    with np.load(fetch(f'{split}.npz')) as d:
        return {k: d[k] for k in ('scene_names', 'scene_idx', 'station_pos', 'altitude', 'target_db')}


def names(split='test'):
    return [str(n) for n in _split(split)['scene_names']]


def traced(name, altitude, split='test'):
    """The 3 ray-traced stations of one tile: positions (3, 3) and path gain (3, 128, 128) in dB, floored at -150."""
    d = _split(split)
    k = np.flatnonzero((d['scene_names'][d['scene_idx']] == name) & (d['altitude'] == altitude))
    return d['station_pos'][k].astype(float), d['target_db'][k].astype(float)
