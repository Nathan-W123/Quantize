# Current task
Task: T-167
Status: building
Request: (Q-258 auto-pick, D-322) combine the (1-rho) allowance and the level-difference estimate by max, not sum; measurement only

## Brief
- Outcome: whether removing the double count without removing the margin (non-shared variance = max(sig_meas^2 + (1-rho) s^2, estimate^2)) keeps T-166's gains (held out 0.83 mA, z rms 0.97) without ozone's |z| 5.4.
- Approach: scratchpad t165/qeng11.py with QCOMB=max (the ldiff patch raises a row only by sqrt(estimate^2 - (1-rho) s^2)); QTAG _max; caches seeded from _sto and _rho1; rho 0.99. Rule D-323, scored by t165/score_max.py.
- Tradeoff: none in cost expected; the change was chosen after seeing ozone, which is in the scored set (said in the result).
- Success: D-323 holds.

## Graph
- N1 · build · QCOMB switch + scorer; water smoke test · after: none · done: water 0.263 (sum) -> 0.204 mA (max; rho 1 gave 0.042), 4 of 6 rows raised; first try read a wrong attribute (rc=1), fixed to correlated_weighting[0]
- N2 · verify · the 19 runs, scored by t165/score_max.py · after: N1 · running (launched ~23:50 UTC, 4 lanes)
- N3 · plan · records, wrap-up, next question · after: N2 · pending

## Progress

## Observations

## Pending question

## Handoff
