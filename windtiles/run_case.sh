#!/bin/sh
# Run one prepared case (windtiles/data/runs/<name>) in OpenFOAM v2306: the macOS app if it is installed (without letting the
# Mac sleep), otherwise the official Docker image.
# Usage: windtiles/run_case.sh <name>
set -e
CASE="$(cd "$(dirname "$0")" && pwd)/data/runs/$1"
APP=/Applications/OpenFOAM-v2306.app/Contents/MacOS/openfoam
[ -x "$CASE/Allrun" ] || { echo "no case $CASE"; exit 1; }
if [ -x "$APP" ]; then
    caffeinate -i "$APP" -c "$CASE/Allrun"
else
    docker run --rm -v "$CASE:/case" -e OMPI_ALLOW_RUN_AS_ROOT=1 -e OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1 --entrypoint /bin/bash \
        opencfd/openfoam-default:2306 -c '. /usr/lib/openfoam/openfoam2306/etc/bashrc; /case/Allrun'
fi
