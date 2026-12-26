# Current task
Task: T-187
Status: building
Request: Q-279 option 1 (auto-picked, D-389): measure a zero-centred BOB (no shift, width kept) against on (A) and off (B) on the 19; measurement only; rule before results (D-390).
## Brief
- Arm C by harness patch QBOB0=1 in t165/qeng13.py; lane t186/lane.sh arm z0; score t187/score.py by D-390.
## Graph
- N1 · build · QBOB0 patch, lane arm z0 · after: none · done · handoff: t165/qeng13.py QBOB0 (patch records calls zeroed); t186/lane.sh arm z0 seeds from A and B caches, QLANELOG; t187/score.py written before any C result is read
- N2 · verify · water: C's obs - delta = B's, C's sigmas = A's, zeroed calls > 0 · after: N1 · done · handoff: obs - delta C = B exactly; stated sigmas C = A exactly (B differs by up to 1.67 MHz); 78 calls zeroed, largest 13.647 MHz
- N3 · build · C on the 19 (+ three out-of-sample) · after: N2 · running · handoff: tracked task ba3ut2r6w from 22:51; pyridine 40 s (all cached)
- N4 · verify · score by D-390 · after: N3 · pending
## Progress
- 22:50 Q-279 auto-picked (D-389); D-390 committed 22:51:06 (6116e61) before any run.
- 22:51 water check passed; the other 21 started.
## Observations
## Pending question
## Handoff
