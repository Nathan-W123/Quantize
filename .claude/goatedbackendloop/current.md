# Current task
Task: T-169
Status: building
Request: (Q-260 auto-pick, D-328) size each corrected row's non-shared error from its own level difference (max with the per-type sd), then rho 1; measurement only

## Brief
- Outcome: whether a per-row level-difference estimate stops the deuterated rows' error being diluted, so the four C-H bonds of T-168 (|z| 3.0-4.5) get honest widths while T-168's accuracy (0.796 mA) holds.
- Approach: Stage A on existing logs (no new quantum calls), rule D-329; then, if it passes, Stage B: scratchpad t165/qeng11.py with a per-row estimate file and QRHO=1.0, the 19, D-326's bars.
- Tradeoff: none in the test; shipping still needs an HF second level (8.5-16% of a run), the user's call.
- Success: Stage A then Stage B pass.

## Graph
- N1 · verify · Stage A: plumbing check (reproduce the per-type files), then the per-row check against realised errors · after: none · pending
- N2 · build · per-row estimate into the harness; water smoke test · after: N1 (only if Stage A passes) · pending
- N3 · verify · Stage B: the 19 runs, scored · after: N2 · pending
- N4 · plan · records, wrap-up, next question · after: N1 or N3 · pending

## Progress

## Observations

## Pending question

## Handoff
