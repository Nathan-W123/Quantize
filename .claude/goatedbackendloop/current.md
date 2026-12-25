# Current task
Task: T-168
Status: done
Request: (Q-259 auto-pick, D-325) rho 1 with the HF level-difference estimate instead of STO-3G's; measurement only

## Brief
- Outcome: whether rho 1 keeps T-166's gains (held out 0.83 mA, z rms 0.97) once the non-shared estimate is one that does not run low (HF, ratio 1.05), so that ozone is no longer confidently wrong.
- Approach: scratchpad t165/qeng11.py with QLDIFF=ldiff_hf.json (t161 + t163 HF estimates) and QRHO=1.0; QTAG _hfrho1; caches seeded from the HF-estimate runs (b3lyp_*_e6_ldiff) and _rho1. Rule D-326, scored by t165/score_hfrho1.py.
- Tradeoff: none in the test; shipping it would add an HF second level (8.5-16% of a B3LYP run), the user's call.
- Success: D-326 holds.

## Graph
- N1 · build · QLDIFF switch + scorer; water smoke test · after: none · done: water 0.263 -> 0.207 mA, 6 of 6 rows raised
- N2 · verify · the 19 runs, scored by t165/score_hfrho1.py · after: N1 · done: R1 holds (0.796; held out 0.692), R2 fails (four C-H |z| 3.0-4.5; z rms 1.13), R3 holds (871) -> not met (D-327)
- N3 · plan · records, wrap-up, next question · after: N2 · done

## Progress
- Prep for Q-260 (read-only): per-row HF-minus-B3LYP correction differences are computable from the existing logs with t163/levels2.py's parse() (as t164/make_ldiff.py does for the per-type sd), so option 1's first check needs no new quantum calls.

## Observations
- Reading the worst bond's width budget before choosing the next fix (the step T-167 skipped) found the cause in one pass: all four failures are C-H bonds fixed by deuterated rows that the pooled per-type estimate dilutes.

## Pending question
- Q-260 (asked 01:23 UTC, deadline 01:39, wake-up trig_01T6jHorzPKXqFz4fAVCm88C): what next? 1 (Recommended) a per-row level-difference estimate (each row's own HF-minus-B3LYP difference less the shared part), checked first against realised values on existing data, then the 19 with rho 1 under D-326's bars; measurement only. 2 keep the rho 1 HF weights (0.80 mA) but report the widths from the fuller error model (a sandwich covariance) - the widths would come from a different model than the weights, the user's call. 3 Done for now.

## Handoff
