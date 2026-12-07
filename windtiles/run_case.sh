#!/bin/sh
# Run one prepared case (windtiles/data/runs/<name>) in the OpenFOAM v2306 macOS app, without letting the Mac sleep.
# Usage: windtiles/run_case.sh <name>
set -e
CASE="$(cd "$(dirname "$0")" && pwd)/data/runs/$1"
[ -x "$CASE/Allrun" ] || { echo "no case $CASE"; exit 1; }
caffeinate -i /Applications/OpenFOAM-v2306.app/Contents/MacOS/openfoam -c "$CASE/Allrun"
