#!/bin/sh
# Step 1: reproduce the radio-map team's city tiles, so the wind dataset uses exactly their maps.
# Their generator is deterministic (seed 2026, one RNG per scene), so a pinned commit gives the same tiles.
# Output: windtiles/data/tiles/<scene>/{buildings mesh, height_map.npz, meta.json} + index.json (split).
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
