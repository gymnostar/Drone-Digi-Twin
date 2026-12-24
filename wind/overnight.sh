#!/bin/sh
# Unattended run (night + day, 5-6 Dec 2026): mesh study -> pick the mesh -> produce the dataset until stopped.
# Start:  nohup wind/overnight.sh > wind/data/overnight.log 2>&1 &
# Stop:   touch wind/data/STOP   (finishes the current case first)
cd "$(dirname "$0")" || exit 1
exec caffeinate -i sh -c '
python3 meshstudy.py run &&
python3 meshstudy.py report &&
python3 meshstudy.py choose || exit 1
if grep -q "\"needs_refs\": true" data/mesh_choice.json; then
    python3 meshstudy.py run --refs && python3 meshstudy.py report && python3 meshstudy.py choose
fi
python3 produce.py
echo "OVERNIGHT DONE $(date)"
'
