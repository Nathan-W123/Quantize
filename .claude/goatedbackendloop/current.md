# Current task
Task: T-166
Status: done
Request: (Q-257 auto-pick, D-319) remove the double-counted within-isotopologue (1-rho) allowance when the level-difference estimate is on; measurement only

## Brief
- Outcome: whether isotopologue_correlation 1 (no (1-rho) allowance; the non-shared error of a corrected row = max(measurement, level-difference estimate)) brings the widths toward the errors without costing accuracy, on the T-164 configuration.
- Approach: scratchpad t165/qeng11.py with QRHO (sets model_error.isotopologue_correlation); QTAG _rho1; caches seeded from _sto; 19 runs, 4 lanes. Rule D-320, scored by t165/score_rho.py.
- Tradeoff: none expected in cost (same calls if the paths agree); risk is accuracy, which leads the rule.
- Success: D-320 holds.

## Graph
- N1 · build · QRHO switch + scorer; water smoke test · after: none · done: water 0.263 -> 0.042 mA, z 0.03, 23 calls (16 cache hits)
- N2 · verify · the other 18 runs, scored by t165/score_rho.py · after: N1 · done: R1 holds (0.986; held out 0.829), R2 fails (ozone |z| 5.39; z rms 0.97), R3 holds (894) -> not met (D-321)
- N3 · plan · records, wrap-up, next question · after: N2 · done

## Progress
- Water smoke test ran before the rule was committed (as T-165 did); the rule's thresholds do not depend on it.

## Observations
- Accuracy-first rule (after D-318) passed on accuracy; the outlier clause, not the pooled z, decided it. Ozone's budget row showed why in one read (estimate 22.8 MHz vs allowance 32.7).

## Pending question
- Q-258 (asked 23:21 UTC, deadline 23:37, wake-up trig_01STCrha66FpG9hSGUpNuaDx): what next? 1 (Recommended) combine the (1-rho) allowance and the level-difference estimate by max, not sum (raise each corrected row only by the estimate's excess over the allowance): removes the double count, keeps ozone's margin; rule first, same bars; measurement only. 2 rho 1 with the HF estimate instead of STO-3G (closer to realised level differences in T-164, 1.05 vs 0.67); measurement only, but HF costs 8.5-16% of a B3LYP run against ~5%, so shipping it would be a trade. 3 build the STO-3G level-difference mode into the engine as opt-in - a trade, the user's call, never auto-picked. 4 Done for now.

## Handoff
