"""Extract the planes of one recheck run into this folder as u/U_ref (using the run's own U_ref), then delete the case."""
import json, shutil, sys
from pathlib import Path
import numpy as np
OUT = Path(__file__).resolve().parent; W = OUT.parent
sys.path.insert(0, str(W))
from case import RUNS, UREF, PLANES
import extract
name = sys.argv[1]; case = RUNS / name
p = json.loads((case / 'parameters.json').read_text()); u = p['inflow']['Uref']
wind = extract.load_planes(case, 0) * (UREF / u)          # load_planes divides by the module's 10 m/s
conv = extract.convergence(case)
if conv:  # probe change was divided by 10 m/s too
    conv['probe_change_last250'] *= UREF / u; conv['converged'] = conv['solver_converged'] or conv['probe_change_last250'] < 0.005
np.savez_compressed(OUT / f'{name}.npz', wind=wind, planes_m=np.array(PLANES), uref=u)
info = dict(p, **extract.cells(case), cost=json.loads((case / 'cost.json').read_text()), convergence=conv)
(OUT / f'{name}.json').write_text(json.dumps(info, indent=2) + '\n')
shutil.rmtree(case)
print(name, info['cells'], info['cost'], conv)
