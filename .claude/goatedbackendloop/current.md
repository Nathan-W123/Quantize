# Current task
Task: T-187
Status: done
Request: Q-279 option 1 (auto-picked, D-389): measure a zero-centred BOB (no shift, width kept) against on (A) and off (B) on the 19; measurement only; rule before results (D-390).
## Brief
- Arm C by harness patch QBOB0=1 in t165/qeng13.py; lane t186/lane.sh arm z0; score t187/score.py by D-390.
## Graph
- N1 · build · QBOB0 patch, lane arm z0 · after: none · done · handoff: t165/qeng13.py QBOB0; t186/lane.sh arm z0; t187/score.py written before any C result
- N2 · verify · water: C's obs - delta = B's, C's sigmas = A's, zeroed calls > 0 · after: N1 · done · handoff: exact on both; 78 calls zeroed
- N3 · build · C on the 19 (+ three out-of-sample) · after: N2 · done · handoff: all 21 finished 00:04:43 UTC (furan 4384 s, cubic recomputed again)
- N4 · verify · score by D-390 · after: N3 · done · handoff: G and Z (D-391): held-out 0.6237, all 19 0.7278, z rms 0.919, max |z| 3.81
## Progress
- 22:50 Q-279 auto-picked (D-389); D-390 committed 22:51:06 (6116e61) before any run.
- 22:51 water check passed; the other 21 started. 00:04:43 last run done; scored: G and Z (D-391).
## Observations
- Furan's cubic missed the cache a second time (bit-level coordinate difference); harness cost only, about 73 min.
## Pending question
- Q-280 (asked 00:06 UTC, deadline 00:22 UTC, wake-up trig_01AjdMXFzAHerGHSWtpfPtzP): what's next? 1 (Recommended) audit the default path for other placeholder shifts, measure any found (rule first, no default change); 2 make zero-centred BOB the default (default change: user's call only); 3 worker timeout B11(d); 4 done for now. Recommended: 1.
## Handoff
