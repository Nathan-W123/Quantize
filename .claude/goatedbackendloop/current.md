# Current task
Task: T-180
Status: building
Request: (Q-273 auto-pick, D-371) which part of the best setup moves each out-of-sample molecule

## Brief
- Outcome: know whether benzene's regression and the gains on hydrazoic acid and maleic anhydride come from the same part (rho 1, HF level estimate, computed g).
- Approach: three one-part-off fits per molecule (D-372), seeded caches, two lanes at 2 threads.
- Tradeoff: the three become diagnostic molecules (D-371).
- Success: D-372 applied as written.

## Graph
- N1 · plan · rule D-372 · after: none · done
- N2 · build · nine one-part-off fits (t180/lane.sh) · after: N1 · running
- N3 · verify · score by D-372 (t180/score.py) · after: N2 · pending
- N4 · plan · records, wrap-up, next question · after: N3 · pending

## Progress
- 22:33 UTC two lanes started (t180/lane.sh, 2 threads each, HN3 first, then benzene, maleic anhydride); scorer t180/score.py written.

## Observations

## Pending question

## Handoff
