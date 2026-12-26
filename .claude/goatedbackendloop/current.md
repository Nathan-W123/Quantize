# Current task
Task: T-186
Status: building
Request: Q-278 option 1 (auto-picked, D-386): measure the 19 with the built-in BOB placeholder off (use_builtin_bob: false) against the best setup with it on; measurement only; rule before results (D-387).
## Brief
- Arms, control, population, outcome cases and cost limit: D-387. Harness t186/qeng13.py = t165/qeng11.py + QNOBOB=1; engine wt163 (the stored arm's); quantum caches seeded from the stored arm.
## Graph
- N1 · build · qeng13.py, lane script · after: none · done · handoff: t165/qeng13.py (in t165, not t186: the harness reads its inputs from its own directory) = qeng11 + QNOBOB; t186/lane.sh; t186/score.py written before any B result is read
- N2 · verify · control: A rerun on water and formaldehyde reproduces the stored files · after: N1 · done · handoff: bond errors and coordinates array_equal, all calls cached; B removes exactly the BOB term (water A -13.647 MHz vs -13.642 expected), vibrational deltas identical; B logs print no [BOB] line
- N3 · build · B on the 19 (2 lanes x 2 threads; cost timed on water, formaldehyde) · after: N2 · running · handoff: B takes 0.55-0.65 of A's stored time (same 4 gradient + 3 Hessian misses per molecule); the 19 project to about 50 min, under D-387's 4 h; benzene, HN3, maleic after them (tracked task b9yrsemcl, started 20:55)
- N4 · verify · score by D-387 · after: N3 · pending
## Progress
- 20:49 Q-278 auto-picked (D-386); D-387 committed 20:51:46 (3b60e62) before any run.
- 20:52 control reproduced; 20:53-20:54 B on water, formaldehyde (cost and switch checks); 20:55 the other 17 and the three out-of-sample started.
## Observations
## Pending question
## Handoff
