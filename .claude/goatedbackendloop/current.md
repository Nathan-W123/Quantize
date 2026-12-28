# Current task
Task: T-214
Status: verifying
Request: Q-306 option 1 (auto-picked 00:31 UTC, D-446): water started linear with a stated C2v crashes the 3-start run (create_symmetry) and leaves the 1-start run at 180 deg. Make it fit, else refuse clearly.
## Brief
- Cause 1: a jittered 176 deg start with bonds 0.914/0.996 A: the apex-to-base vector is mostly along the line (unequal bonds), so the C2 axis is wrong and permutations fail. Retry once with its part across the line (only where it raised).
- Cause 2: at exactly linear, the usual axis (largest spread) is the line: every atom on the axis, the projection keeps it straight. A stated non-linear, non-planar group gets an axis across the line.
- Cause 3: the first fit ends still linear, nothing regained; the Hessian refresh bends it, fitted without A. Ask components_regained once more after the refresh.
## Graph
- N1 · build · symmetry.py (_across_the_line, _bend_axis, retry), multistart.py (late regain) · after: none · done · handoff: matrix of 12 runs, every cell measured before identical
- N2 · verify · 4 tests (each half needed: symmetry only 1 fails, multistart only 4 fail), full suite, independent verifier · after: N1 · running
## Progress
- 00:31 Q-306 auto-picked (D-446).
- 00:52 full test suite: 2666 passed, 8 skipped. Verifier running.
- Linear C2v: BALANCED crash -> 105.0921 deg, 0.958711 A (the bent answer); FAST_DEBUG 180 -> 105.0599 (as under none). Bent starts and none/auto linear starts identical to the digit.
## Observations
## Pending question
## Handoff
