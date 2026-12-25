# Current task
Task: T-168
Status: building
Request: (Q-259 auto-pick, D-325) rho 1 with the HF level-difference estimate instead of STO-3G's; measurement only

## Brief
- Outcome: whether rho 1 keeps T-166's gains (held out 0.83 mA, z rms 0.97) once the non-shared estimate is one that does not run low (HF, ratio 1.05), so that ozone is no longer confidently wrong.
- Approach: scratchpad t165/qeng11.py with QLDIFF=ldiff_hf.json (t161 + t163 HF estimates) and QRHO=1.0; QTAG _hfrho1; caches seeded from the HF-estimate runs (b3lyp_*_e6_ldiff) and _rho1. Rule D-326, scored by t165/score_hfrho1.py.
- Tradeoff: none in the test; shipping it would add an HF second level (8.5-16% of a B3LYP run), the user's call.
- Success: D-326 holds.

## Graph
- N1 · build · QLDIFF switch + scorer; water smoke test · after: none · pending
- N2 · verify · the 19 runs, scored by t165/score_hfrho1.py · after: N1 · pending
- N3 · plan · records, wrap-up, next question · after: N2 · pending

## Progress

## Observations

## Pending question

## Handoff
