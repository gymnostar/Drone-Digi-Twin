# Wind tiles: map → wind field dataset

Goal (1 Dec 2026 sync): run the wind CFD on the radio-map team's small city tiles and train a network that predicts the wind field from the map. Its inner layer feeds the RL mission planner, together with the RF network's.

## Step 1: the tiles (done)

`./get_tiles.sh` clones the radio-map team's generator at a pinned commit and rebuilds their tiles into `data/tiles/` (git-ignored, ~200 MB, ~35 s on 8 cores).

- 540 tiles of 128 × 128 m, 1 m cells, buildings 6–55 m (tallest building per tile: 13–63 m, median 37 m).
- Families: `blocks`, `grid`, `downtown` (split 360 train / 45 val / 45 test) and held-out `canyon`, `courtyard`, `hilly` (90, split `ood`).
- Per tile: `height_map.npz` (128 × 128 `terrain`, `surface`, `occupancy`), `meshes/buildings.ply` (closed meshes), `meta.json`. The split is in `data/tiles/index.json`.
- `./get_tiles.sh --n-id 450 --n-ood 90` builds all 1620 published tiles (the wind release covers 630 of them, 90 test tiles beyond the 540). The split in `index.json` is the published one either way.
- Radio maps are computed at drone altitudes 15, 30, 45 and 60 m. The wind is sampled at the same heights.

## Step 2: CFD per tile (done)

`case.py` (tile → OpenFOAM case) → `run_case.sh` (OpenFOAM v2306: the macOS app, or Docker elsewhere) → `extract.py` (wind on 15/30/45/60 m, 128 × 128, NaN in buildings, ~0.7 MB). Steady RANS, realizable k-ε, log-law inflow, domain sized by the tallest building, hilly terrain supported. The mesh study (`meshstudy.py`, rule fixed in advance) picked **1 m wall cells**: `results/meshstudy/`.

## Step 3: dataset

`produce.py` runs every tile (and rotations) with the chosen mesh, resumable; stop with `touch data/STOP`. The final 1 m set needs HPC time (≈ 2 000 core-hours per wind direction). A 2 m development set (`--h 2 --prefix dev_`) runs on the laptop. It is enough for the planners: on 14 tiles flown in the 1 m wind, plans made on the 2 m maps cost a median of 0 % extra energy at 8 and 14 m/s, and 0.8 % at 14 m/s once they keep the 1 m/s airspeed margin that windy days need.

## Step 4: network

Setup, in this folder: `python3 -m venv .venv && .venv/bin/pip install -r requirements.txt` (torch 2.2.2 on Intel Macs, the current one elsewhere).
`dataset.py` (canonical frame, exact rotations, mirror), `model.py` (U-Net, skips switchable, `embed()`), `train.py`, `sweep.py` (sizes + error-vs-parameters plot). First results on the dev set: `results/sweep_dev/`.

## For the RL planner

```python
from wind.api import WindModel
wm = WindModel('dev_b16_d4_s0')
w = wm.predict(surface, terrain, rot=0)   # (4, 128, 128, 3) u, v, w / U_ref at 15/30/45/60 m, tile frame, NaN in buildings
e = wm.embed(surface, terrain, rot=0)     # embedding vector for the RL
```

Every decision, its reason and its evidence: `DECISIONS.md`.
