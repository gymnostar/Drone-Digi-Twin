#!/bin/sh
# Re-independence check: downtown_0014, h=2, rot 0, 600 iterations (as the dev set), U_ref = 3, 10, 15 m/s.
set -e
W=$(cd "$(dirname "$0")/.." && pwd)
OUT=$W/scaling
for U in 10 3 15; do
  N=recheck_downtown_0014_h2_U$U
  [ -f "$OUT/$N.npz" ] && continue
  rm -rf "$W/data/runs/$N"
  python3 $W/case.py --tile downtown_0014 --h 2 --rot 0 --iters 600 --np 6 --uref $U --name $N > /dev/null
  $W/run_case.sh $N > "$OUT/$N.log" 2>&1
  python3 $OUT/grab.py $N
done
echo ALL DONE
