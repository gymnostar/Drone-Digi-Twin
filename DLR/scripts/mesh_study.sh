#!/bin/sh
# Mesh-independence study, DLR campus, west wind 5 m/s, no turbine.
#
# Same domain, inflow and solver as windCase. ONLY ONE THING CHANGES: the cell size in a
# "focus box" around a small cluster of buildings (x -90..-15, y -55..25, ground to 45 m):
#   coarse = 2 m (level 3)   medium = 1 m (level 4)   fine = 0.5 m (level 5)
# Each step halves the cell size (refinement ratio r = 2), so a GCI can be computed.
# Outside the box the mesh is the same in all three runs: the upstream and "above" probes
# act as controls (they should not move).
#
# Usage:  sh DLR/scripts/mesh_study.sh [coarse medium fine]
# Needs windCase to have been meshed once (constant/triSurface, system/caseParams).
# Output: DLR/meshStudy/<level>/ (git-ignored) and DLR/meshStudy/report.html (refreshed after each run).

set -e
HERE="$(cd "$(dirname "$0")/.." && pwd)"          # .../DLR
SRC="$HERE/windCase"
STUDY="$HERE/meshStudy"
OF=/Applications/OpenFOAM-v2306.app/Contents/Resources/etc/openfoam
PY="$HERE/../.venv/bin/python3"
LEVELS="${*:-coarse medium fine}"

level_of() { case "$1" in coarse) echo 3;; medium) echo 4;; fine) echo 5;; *) echo "bad level $1" >&2; exit 1;; esac; }

for name in $LEVELS; do
    lev=$(level_of "$name")
    C="$STUDY/$name"
    if [ -f "$C/DONE" ]; then echo "== $name already done, skipping"; continue; fi
    echo "== $name: focus box at level $lev  ($(date '+%H:%M'))"
    rm -rf "$C"; mkdir -p "$C/constant"
    cp -r "$SRC/system" "$SRC/0.orig" "$C/"
    cp "$SRC/constant/turbulenceProperties" "$SRC/constant/transportProperties" "$C/constant/"
    cp -r "$SRC/constant/triSurface" "$C/constant/"
    [ -d "$SRC/constant/extendedFeatureEdgeMesh" ] && cp -r "$SRC/constant/extendedFeatureEdgeMesh" "$C/constant/"
    cp "$STUDY/probes" "$C/system/probes"
    "$PY" "$HERE/scripts/mesh_study_setup.py" "$C" "$lev"
    touch "$C/case.foam"

    "$OF" -c "cd '$C' && . \$WM_PROJECT_DIR/bin/tools/RunFunctions && \
        runApplication blockMesh && \
        runApplication snappyHexMesh -overwrite && \
        runApplication -s inletOutlet topoSet -dict system/topoSetDict.inletOutlet && \
        runApplication createPatch -overwrite && \
        runApplication checkMesh && \
        cp -r 0.orig 0 && \
        runApplication decomposePar && \
        runParallel simpleFoam && \
        runApplication reconstructPar -latestTime && \
        rm -rf processor*"
    touch "$C/DONE"
    "$PY" "$HERE/scripts/mesh_study_report.py" "$STUDY"
    echo "== $name done ($(date '+%H:%M'))"
done
echo "ALL DONE"
