# Current task
Task: T-187
Status: building
Request: Q-279 option 1 (auto-picked, D-389): measure a zero-centred BOB (no shift, width kept) against on (A) and off (B) on the 19; measurement only; rule before results (D-390).
## Brief
- Arm C by harness patch QBOB0=1 in t165/qeng13.py; lane t186/lane.sh arm z0; score t187/score.py by D-390.
## Graph
- N1 · build · QBOB0 patch, lane arm z0 · after: none · running
- N2 · verify · water: C's obs - delta = B's, C's sigmas = A's, zeroed calls > 0 · after: N1 · pending
- N3 · build · C on the 19 (+ three out-of-sample) · after: N2 · pending
- N4 · verify · score by D-390 · after: N3 · pending
## Progress
- 22:50 Q-279 auto-picked (D-389); D-390 committed before any run.
## Observations
## Pending question
## Handoff
