#!/bin/sh
# Day of 6 Dec 2026 (DECISIONS.md #19-22): finish the 1 m study runs, record the official mesh decision (1 m by the
# pre-registered rule), then use the laptop for a 2 m DEVELOPMENT set (prefix dev_, wind from one side) for the
# training pipeline. The final 1 m dataset and the 0.5 m references go to the HPC.
# Start: nohup windtiles/day.sh <pid of the running study> > windtiles/data/day.log 2>&1 &    Stop: touch windtiles/data/STOP
cd "$(dirname "$0")" || exit 1
exec caffeinate -i sh -c "
while kill -0 $1 2>/dev/null; do sleep 20; done
python3 meshstudy.py report && python3 meshstudy.py choose
python3 produce.py --h 2 --prefix dev_ --rots 0
echo DAY DONE \$(date)
"
