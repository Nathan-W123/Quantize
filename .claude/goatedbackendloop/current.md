# Current task
Task: T-186
Status: done
Request: Q-278 option 1 (auto-picked, D-386): measure the 19 with the built-in BOB placeholder off (use_builtin_bob: false) against the best setup with it on; measurement only; rule before results (D-387).
## Brief
- Arms, control, population, outcome cases and cost limit: D-387. Harness t186/qeng13.py = t165/qeng11.py + QNOBOB=1; engine wt163 (the stored arm's); quantum caches seeded from the stored arm.
## Graph
- N1 · build · qeng13.py, lane script · after: none · done · handoff: t165/qeng13.py (in t165, not t186: the harness reads its inputs from its own directory) = qeng11 + QNOBOB; t186/lane.sh; t186/score.py written before any B result is read
- N2 · verify · control: A rerun on water and formaldehyde reproduces the stored files · after: N1 · done · handoff: bond errors and coordinates array_equal, all calls cached; B removes exactly the BOB term (water A -13.647 MHz vs -13.642 expected), vibrational deltas identical; B logs print no [BOB] line
- N3 · build · B on the 19 (2 lanes x 2 threads; cost timed on water, formaldehyde) · after: N2 · done · handoff: B takes 0.55-0.65 of A's stored time (same 4 gradient + 3 Hessian misses per molecule); the 19 project to about 50 min, under D-387's 4 h; benzene, HN3, maleic after them (tracked task b9yrsemcl, started 20:55)
- N4 · verify · score by D-387 · after: N3 · done · handoff: H helps (D-388): held-out 0.6879 -> 0.6253, all 19 0.7674 -> 0.7352, 17 of 19 better, z rms 1.043 -> 1.168, |z|>3 3 -> 3; arms differ only by BOB over all 22
## Progress
- 20:49 Q-278 auto-picked (D-386); D-387 committed 20:51:46 (3b60e62) before any run.
- 20:52 control reproduced; 20:53-20:54 B on water, formaldehyde (cost and switch checks); 20:55 the other 17 and the three out-of-sample started.
## Progress (cont.)
- 21:52 the three out-of-sample failed at start (launcher: per-molecule ldiff files; HN3 needs wt179); fixed and re-run by 22:15. 22:33 furan done (4408 s: its cubic recomputed after a bit-level coordinate miss); scored.
## Observations
- The launcher copied the 19's common settings to three molecules with their own; the stored outputs recorded them. L-22 outcome (-).
- The rule was committed before any run and read as written (H). L-24 outcome (+).
- A content-addressed cache misses on bit-level coordinate differences at the same minimum (furan: 42 Hessians, 73 min); harness cost only.
## Pending question
- Q-279 (asked 22:35 UTC; deadline 22:50 UTC; wake-up trig_01BGEKA56nVWyNEnmZx2RGwD). Next: 1 measure a zero-centred BOB (no shift, width kept) against on and off (measurement) (Recommended); 2 make use_builtin_bob: false the default (user's call, a default change); 3 fix B4(b), the linear-start crash; 4 done for now.
## Handoff
