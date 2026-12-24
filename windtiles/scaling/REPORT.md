# Is u/U_ref independent of the inflow speed? (Reynolds-number check, 20 Dec 2026)

Scripts: `run_all.sh` (3 CFD runs) → `grab.py` (planes ÷ own U_ref) → `compare.py` (table, energy, figure). Rerun: `sh windtiles/scaling/run_all.sh && python3 windtiles/scaling/compare.py`.

**Run:** tile downtown_0014 (tallest dense tile), 2 m dev mesh (197 k cells), rot 0, 600 iterations, 6 cores. Only the inflow changes: U_ref = 3, 10 and 15 m/s at 60 m (new `case.py --uref`, default 10 is unchanged). The 10 m/s run reproduces the existing dev sample (RMS difference 2×10⁻⁶ U_ref). All three runs converged (probe change ≤ 5×10⁻⁵ U_ref).

**Horizontal speed / U_ref, difference vs 10 m/s, in % of U_ref** (same building mask):

| height | 3 vs 10: RMS | 3 vs 10: p95 | 15 vs 10: RMS | 15 vs 10: p95 |
|---|---|---|---|---|
| 15 m | 0.09 | 0.21 | 0.03 | 0.06 |
| 30 m | 0.08 | 0.17 | 0.02 | 0.05 |
| 45 m | 0.06 | 0.12 | 0.02 | 0.03 |
| 60 m | 0.04 | 0.10 | 0.01 | 0.03 |

Largest single-point difference: 0.33 % (3 vs 10, at 15 m). Flight energy (the mesh study's 20 straight flights, Zeng model, scaled to 8 m/s): worst 0.04 % (3 vs 10) and 0.01 % (15 vs 10).

**Verdict:** PASS. The pass rule (fixed beforehand) was RMS < 2 % at 15 and 30 m; the measured value is ≤ 0.09 %, about 20× below the limit. Keep "one run per direction, multiplied by the forecast speed". Same conclusion as the DLR check (0.4 %).

**Residual:** separation is fixed by the sharp edges; only the building wall functions depend on speed (y⁺ ∝ U), so at 3 m/s wall friction is slightly higher and the wind ~0.06 % slower, far below the ~4 % turbulence-model and 3–7 % mesh errors.

Figure: `speed15.png`. Numbers: `compare.json`.

**What this does and does not show:** the model is steady, neutral (no buoyancy) RANS with sharp-edged buildings, so the inflow speed can only enter through viscosity, which is negligible at city scale. The check therefore confirms that *our CFD* scales linearly and has no numerical surprise. It does not show that real wind scales linearly: at low wind or in thermally driven conditions the real pattern changes with speed. Limits: one tile, one direction, 2 m mesh, convergence judged from the probes (solver residual targets not reached in 600 iterations, same rule as the dev set). Still to do: compare against measured data (e.g. HafenCity history).
