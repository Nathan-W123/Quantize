# Current task
Task: T-166
Status: building
Request: (Q-257 auto-pick, D-319) remove the double-counted within-isotopologue (1-rho) allowance when the level-difference estimate is on; measurement only

## Brief
- Outcome: whether isotopologue_correlation 1 (no (1-rho) allowance; the non-shared error of a corrected row = max(measurement, level-difference estimate)) brings the widths toward the errors without costing accuracy, on the T-164 configuration.
- Approach: scratchpad t165/qeng11.py with QRHO (sets model_error.isotopologue_correlation); QTAG _rho1; caches seeded from _sto; 19 runs, 4 lanes. Rule D-320, scored by t165/score_rho.py.
- Tradeoff: none expected in cost (same calls if the paths agree); risk is accuracy, which leads the rule.
- Success: D-320 holds.

## Graph
- N1 · build · QRHO switch + scorer; water smoke test · after: none · done: water 0.263 -> 0.042 mA, z 0.03, 23 calls (16 cache hits)
- N2 · verify · the other 18 runs, scored by t165/score_rho.py · after: N1 · pending
- N3 · plan · records, wrap-up, next question · after: N2 · pending

## Progress
- Water smoke test ran before the rule was committed (as T-165 did); the rule's thresholds do not depend on it.

## Observations

## Pending question

## Handoff
