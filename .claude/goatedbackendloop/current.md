# Current task
Task: T-167
Status: done
Request: (Q-258 auto-pick, D-322) combine the (1-rho) allowance and the level-difference estimate by max, not sum; measurement only

## Brief
- Outcome: whether removing the double count without removing the margin (non-shared variance = max(sig_meas^2 + (1-rho) s^2, estimate^2)) keeps T-166's gains (held out 0.83 mA, z rms 0.97) without ozone's |z| 5.4.
- Approach: scratchpad t165/qeng11.py with QCOMB=max (the ldiff patch raises a row only by sqrt(estimate^2 - (1-rho) s^2)); QTAG _max; caches seeded from _sto and _rho1; rho 0.99. Rule D-323, scored by t165/score_max.py.
- Tradeoff: none in cost expected; the change was chosen after seeing ozone, which is in the scored set (said in the result).
- Success: D-323 holds.

## Graph
- N1 · build · QCOMB switch + scorer; water smoke test · after: none · done: water 0.263 (sum) -> 0.204 mA (max; rho 1 gave 0.042), 4 of 6 rows raised; first try read a wrong attribute (rc=1), fixed to correlated_weighting[0]
- N2 · verify · the 19 runs, scored by t165/score_max.py · after: N1 · done: R1 holds (1.047; held out 0.996), R2 fails (ozone |z| 3.24), R3 holds (885) -> not met (D-324)
- N3 · plan · records, wrap-up, next question · after: N2 · done

## Progress

## Observations
- A fix chosen from one outlier (ozone) did not fix that outlier and gave back most of the gain elsewhere; T-164 Stage A's ratio (0.67) already pointed at the estimate. Reading existing evidence before picking the fix would have saved a 19-run round.

## Pending question
- Q-259 (asked 00:24 UTC, deadline 00:40, wake-up trig_01UAmKyYkByBX9MaYDvFc67h): what next? 1 (Recommended) rho 1 with the HF level-difference estimate (realised/estimate 1.05 in T-164 Stage A, against STO-3G's 0.67), 19 molecules, rule first with D-320's bars; measurement only; shipping an HF second level (8.5-16% of a run) would be a trade, the user's call. 2 build the STO-3G mode into the engine as opt-in at rho 0.99 (the configuration T-164 found serves: 1.394 -> 1.049 mA against the engine default, ~5% more time) - a trade, never auto-picked. 3 Done for now.

## Handoff
