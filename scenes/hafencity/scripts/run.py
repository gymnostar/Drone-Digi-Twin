"""Run one OpenFOAM stage of a HafenCity case in the pinned v2306 image; record costs.

Usage: python scripts/run.py mesh|solve|sample --name <run>
(stages: mesh = surfaceCheck+blockMesh+snappyHexMesh+checkMesh; solve = 8-rank simpleFoam
+ reconstruct; sample = station sampling on the last two written times.)
"""
import argparse
import json
import platform
import re
import shutil
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IMAGE = 'opencfd/openfoam-default@sha256:2edfb404e80cf58bc70634db4c30e19e5feab838cb9dd0f908a0b1996fc55f53'    # tag 2306
DOCKER = shutil.which('docker') or '/usr/local/bin/docker'
CPUS, MEM = 8, '10g'        # defaults; override with --cpus/--memory (solve always uses 8 ranks, as decomposeParDict)
STAGES = {
    'mesh': ('surfaceCheck constant/triSurface/city.stl > log.surfaceCheck 2>&1; '
             'grep -Fq "Surface is closed" log.surfaceCheck && blockMesh > log.blockMesh 2>&1 && '
             'snappyHexMesh -overwrite > log.snappyHexMesh 2>&1 && checkMesh > log.checkMesh 2>&1 && '
             'grep -Fq "Mesh OK." log.checkMesh', 3600),
    'solve': ('decomposePar -force > log.decomposePar 2>&1 && mpirun --allow-run-as-root -np 8 simpleFoam -parallel '
              '> log.simpleFoam 2>&1 && reconstructPar -time "$(ls -d processor0/[0-9]* | sed "s#.*/##" | sort -g | tail -2 | paste -sd, -)" '
              '> log.reconstructPar 2>&1', 9000),
    # the last two written times, so evaluate.py can report the change between them
    'sample': ('postProcess -func sampleStations -time "$(ls -d [0-9]* | sort -g | tail -2 | paste -sd, -)" > log.sampleStations 2>&1', 900),
}


def last(pattern, text, cast=float, flags=0):
    m = re.findall(pattern, text, flags)
    return cast(m[-1]) if m else None


def summarise(case, stage):
    out = {}
    if stage == 'mesh' and (case / 'log.checkMesh').exists():
        t = (case / 'log.checkMesh').read_text()
        out.update(cells=last(r'cells:\s+(\d+)', t, int), max_non_orthogonality=last(r'Mesh non-orthogonality Max: ([\d.e+-]+)', t),
                   max_skewness=last(r'Max skewness = ([\d.e+-]+)', t), max_aspect_ratio=last(r'Max aspect ratio = ([\d.e+-]+)', t),
                   failed_checks=last(r'Failed (\d+) mesh checks', t, int) or 0, mesh_ok='Mesh OK.' in t)
    if stage == 'solve' and (case / 'log.simpleFoam').exists():
        t = (case / 'log.simpleFoam').read_text()
        out.update(iterations=last(r'^Time = (\d+)', t, int, re.M), converged='SIMPLE solution converged' in t,
                   final_residuals={f: last(rf'Solving for {f},.*Initial residual = ([\d.e+-]+)', t)
                                    for f in ['Ux', 'Uy', 'Uz', 'p', 'k', 'epsilon']},
                   solver_clock_seconds=last(r'ClockTime = (\d+) s', t))
    return out


def run(name, stage, cpus=CPUS, mem=MEM):
    case = ROOT / 'runs' / name
    command, seconds = STAGES[stage]
    cost = case / f'cost.{stage}.json'
    if cost.exists():
        raise FileExistsError(f'Stage cost exists: {cost}; preserve retained runs.')
    script = f'''source /usr/lib/openfoam/openfoam2306/etc/bashrc
cd /case
timeout --signal=TERM --kill-after=15s {seconds} /bin/bash -c '{command}'
code=$?
awk '$1=="usage_usec" {{print "CGROUP_CPU_USEC=" $2}}' /sys/fs/cgroup/cpu.stat
printf 'CGROUP_MEMORY_PEAK_BYTES='; cat /sys/fs/cgroup/memory.peak
exit "$code"
'''
    t0 = time.perf_counter()
    proc = subprocess.run([DOCKER, 'run', '--rm', '--network', 'none', '--cpus', str(cpus), '--memory', mem,
                           '--entrypoint', '/bin/bash', '-v', f'{case}:/case', IMAGE, '-lc', script],
                          text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    res = dict(stage=stage, elapsed_wall_seconds=time.perf_counter() - t0, returncode=proc.returncode,
               container_cpu_limit=cpus, container_memory_limit=mem, image=IMAGE, host=platform.platform(),
               timeout_seconds=seconds)
    for label, key in [('CPU_USEC', 'cpu_usage_usec'), ('MEMORY_PEAK_BYTES', 'peak_cgroup_memory_bytes')]:
        m = re.search(rf'CGROUP_{label}=(\d+)', proc.stdout)
        res[key] = int(m[1]) if m else None
    res.update(summarise(case, stage))
    (case / f'log.container.{stage}').write_text(proc.stdout)
    cost.write_text(json.dumps(res, indent=2) + '\n')
    print(json.dumps(res, indent=2))
    if proc.returncode:
        raise SystemExit(proc.returncode)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=STAGES)
    p.add_argument('--name', required=True)
    p.add_argument('--cpus', type=int, default=CPUS)
    p.add_argument('--memory', default=MEM, help='Docker memory limit, e.g. 14g')
    a = p.parse_args()
    run(a.name, a.stage, a.cpus, a.memory)
