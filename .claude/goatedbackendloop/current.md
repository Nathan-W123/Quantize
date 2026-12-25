# Current task
Task: T-169
Status: done
Request: (Q-260 auto-pick, D-328) size each corrected row's non-shared error from its own level difference (max with the per-type sd), then rho 1; measurement only

## Brief
- Outcome: whether a per-row level-difference estimate stops the deuterated rows' error being diluted, so the four C-H bonds of T-168 (|z| 3.0-4.5) get honest widths while T-168's accuracy (0.796 mA) holds.
- Approach: Stage A on existing logs (no new quantum calls), rule D-329; then, if it passes, Stage B: scratchpad t165/qeng11.py with a per-row estimate file and QRHO=1.0, the 19, D-326's bars.
- Tradeoff: none in the test; shipping still needs an HF second level (8.5-16% of a run), the user's call.
- Success: Stage A then Stage B pass.

## Graph
- N1 · verify · Stage A: plumbing check (reproduce the per-type files), then the per-row check against realised errors · after: none · done: plumbing exact (0.0 relative); known answer 1.02 vs 1.05; A1 fails (2.13, deuterated 2.02), A2 holds (11.2% < 13.5%) -> fails (D-330)
- N2 · build · per-row estimate into the harness; water smoke test · after: N1 (only if Stage A passes) · dropped (Stage A failed)
- N3 · verify · Stage B: the 19 runs, scored · after: N2 · dropped
- N4 · plan · records, wrap-up, next question · after: N1 or N3 · done

## Progress

## Observations
- I wrote the realised-error formula into the rule from field names without checking a row; the first run gave z rms ~30, which contradicted T-164 and led to the fix. Then I told the user the cubic term was omitted, from a log header, before checking the config: it is included. Both were fixed within the turn; check a field's meaning on one row before writing it into a rule or a claim.

## Pending question
- Q-261 (asked 01:44 UTC, deadline 02:00, wake-up trig_01MR19myjWEPkngUVijDd59M): what next? 1 (Recommended) diagnosis only, from existing logs: size what both levels miss in the tail rows (furan, oxazole, thioformaldehyde, formic acid; |z| 6-12) - which isotopologues and constants, and whether a shared near-resonance or another shared VPT2 feature explains them. 2 keep T-168's weights (0.80 mA) and report widths from a fuller error model (a sandwich) - the user's call. 3 adopt T-168 as an opt-in HF mode with its known tail (4 of 115 bonds at |z| 3-4.5) - a trade (HF second level, 8.5-16% of a run) and a relaxed bar, the user's call. 4 Done for now.

## Handoff
