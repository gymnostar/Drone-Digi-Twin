#!/bin/sh
# Step 1: reproduce the radio-map team's city tiles, so the wind dataset uses exactly their maps.
# Their generator is deterministic (seed 2026, one RNG per scene), so a pinned commit gives the same tiles.
# Tiles 0-149 of blocks/grid/downtown and 0-29 of the held-out families by default. The published test split and the wind
# release also use higher numbers: ./get_tiles.sh --n-id 450 --n-ood 90 builds all 1620 published tiles.
# Needs Python with numpy and matplotlib. Output: windtiles/data/tiles/<scene>/{buildings mesh, height_map.npz, meta.json} + index.json (split).
set -e
cd "$(dirname "$0")"
REPO=https://github.com/YessineT/Neural-Prediction-of-RF-Coverage-Maps-for-Drone-Missions.git
SHA=40f59cbbba7aa65c20fc378951a11219f97fb6ec   # their main on 5 Dec 2026
if [ ! -d external/rf-coverage ]; then
    git clone -q "$REPO" external/rf-coverage
fi
git -C external/rf-coverage checkout -q "$SHA"
mkdir -p data
# Defaults = their dataset: 150 scenes per in-distribution family (blocks, grid, downtown), 30 per held-out family.
python3 "external/rf-coverage/dataset-generation/1st batch/generate_city_scenes.py" --out "$(pwd)/data/tiles" "$@"
# The published tiles were split 80/10/10 within each batch of 150 numbers. The generator splits over the whole range instead,
# which would put published test tiles into training as soon as more than 150 are built.
python3 - <<'EOF'
import json
path = 'data/tiles/index.json'
index = json.load(open(path))
for tile in index:
    n = int(tile['name'][-4:]) % 150
    if tile['split'] != 'ood':
        tile['split'] = 'train' if n < 120 else 'val' if n < 135 else 'test'
json.dump(index, open(path, 'w'), indent=1)
EOF
