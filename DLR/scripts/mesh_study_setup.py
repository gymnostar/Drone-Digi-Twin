"""Edit a copied windCase for one mesh-study level: add the focus box and the probes.

usage: mesh_study_setup.py <case> <level>
"""
import re, sys
from pathlib import Path

case, lev = Path(sys.argv[1]), int(sys.argv[2])
FOCUS_MIN, FOCUS_MAX = "(-90 -55 10)", "(-15 25 45)"


def edit(path, old, new):
    s = path.read_text()
    assert old in s, f"{old!r} not found in {path}"
    path.write_text(s.replace(old, new, 1))


shm = case / "system/snappyHexMeshDict"
# 1. geometry: a box around 2-3 buildings
edit(shm, "    siteRefine    { type searchableBox;",
     f"    focusBox      {{ type searchableBox;    min {FOCUS_MIN}; max {FOCUS_MAX}; }}\n"
     "    siteRefine    { type searchableBox;")
# 2. every cell inside the box is split down to this level (16 m / 2^level)
edit(shm, "        siteRefine    { mode inside; levels ((1e15 2)); }",
     f"        focusBox      {{ mode inside; levels ((1e15 {lev})); }}\n"
     "        siteRefine    { mode inside; levels ((1e15 2)); }")
# (refinementSurfaces stays at level 3 on purpose: raising it would refine EVERY building on
#  campus. The box alone already splits the wall cells inside it.)

cd = case / "system/controlDict"
s = cd.read_text()
s = re.sub(r"endTime\s+\d+;", "endTime         800;", s)
s = re.sub(r"writeInterval\s+\d+;", "writeInterval   200;", s)
s = re.sub(r"purgeWrite\s+\d+;", "purgeWrite      1;", s)   # keep only the latest time: disk is tight
s += "\nfunctions\n{\n    #include \"probes\"\n}\n"
cd.write_text(s)
print(f"{case.name}: focus box level {lev} = {16 / 2**lev:g} m cells")
