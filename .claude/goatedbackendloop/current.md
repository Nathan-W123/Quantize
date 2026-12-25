# Current task
Task: T-176
Status: done
Request: (Q-269 auto-pick, D-359) why three bonds' error bars are still too tight (furan C3-H x2, oxazole C4-H)

## Brief
- Outcome: know whether a calibration-free, per-isotopologue error estimate can size the correction error the fit cannot see.
- Approach: proportional-error model scaled by each planar isotopologue's planarity mismatch (D-360); tested on T-174's recorded constants, no new quantum work.
- Tradeoff: planar molecules only (16 of 19).
- Success: D-360 S.

## Graph
- N1 · plan · find the three bonds and prior diagnoses · after: none · done · handoff: furan C3-H x2 z -4.49, oxazole C4-H -3.06; cause known (D-327/330/332)
- N2 · verify · D-360 test on recorded constants · after: N1 · done · handoff: fails (r 0.62, slope 3.18), D-361
- N3 · plan · records, wrap-up, next question · after: N2 · done

## Progress

## Observations
- 2026-12-25 Following graph edges to T-169/T-170 first saved rediscovery: the planarity signal was already measured (r -0.99, 10x small); T-176 tested a new reading of it in one script, no quantum work.

## Pending question
- Q-270 (asked 12:43 UTC, deadline 12:59 UTC, wake-up trig_01XstukV8xZ7QL28CW6nzfQG): what's next after T-176. 1 (Recommended) measure the calibration-free MP2 bond targets stacked on the current best setup (T-168 + B3LYP g) on the 19, rule first; 2 let runs use computed g, opt-in or default (user's call); 3 a correlated-level force field on furan/oxazole to size their correction error (hours of compute; the user's call if it would become a default); 4 Done for now.

## Handoff
