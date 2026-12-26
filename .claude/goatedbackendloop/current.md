# Current task
Task: T-184 (T-183 just before it)
Status: done
Request: Q-276 (auto-picked, D-380): (a) remove cubic_symmetry (T-183); (b) trace why the best setup hurts benzene's C-C, aiming for a fix that keeps the maleic anhydride and hydrazoic acid gains (T-184).
## Brief
- T-183: remove the option, code and tests; default path unchanged bit for bit; a config that sets the key is refused.
- T-184: read benzene's per-row data in the best-setup output; test a Laurie nuisance term (every X-D lengthened by delta) by the rule D-381 before building anything.
## Graph
- N1 · build · T-183 removal · after: none · done · handoff: harmonic_alpha (symmetry branch, cubic_symmetry_operations, _minus_step_operation, _operation_matrix), quantize, run_generic, usability (refuses the key); tests 17
- N2 · verify · T-183 old-vs-new · after: N1 · done · handoff: dH, D_ref, steps, request order, Hessian counts and tables (normal-mode with and without the map, Cartesian) array_equal to c5d0cda over 10 model molecules (5 exact, 5 with 3e-5 A noise), each run importing its own tree; the refusal test fails with the refusal removed (2 of 2); full suite
- N3 · explore · T-184 trace · after: none · done · handoff: benzene's 21 rows are all deuterated; realised errors trend with n_D (A -2.86 .. -2.02 MHz), about 0.3 MHz non-shared against stated 0.04-0.11 -> z rms 1.70
- N4 · verify · T-184 Stage A (D-381) · after: N3 · done · handoff: B fails (Laurie direction collinear with r_CC, r_CH on benzene: share 1.000000); P fails (median f_L/f_G 0.26 over 16; one sign in 15 of 16) -> D-382, diagnosis only
## Progress
- 19:56 Q-276 auto-picked (D-380).
- T-183: removal and tests by about 19:58; old-vs-new array_equal; 20:09 full suite 2394 passed, 8 skipped (2409 less the 15 symmetry tests).
- 20:03 D-381 committed (f5ddb5a, its commit time) before laurie.py ran; results by 20:05.
## Observations
- I wrote into D-381 that maleic anhydride and hydrazoic acid have no deuterated rows, from memory; the script's per-molecule count showed 15 and 21, and the masses confirmed them. L-18 outcome (-).
- A hard-coded mode count in a new test (2 x 6 for formaldehyde) was wrong (the model surface keeps 5 modes); dropped rather than adjusted to pass.
- B8 (N55) had been fixed in T-104; the backlog row was stale for 80 tasks.
## Pending question
- Q-277 (asked 20:10 UTC; deadline 20:25 UTC; wake-up trig_01AHCjimLXifXz5bKUZ6gt1x). Next: 1 whose error is the deuterated trend, ours or the references' (sources' inertial defects and residuals; no quantum calls) (Recommended); 2 measure a better correction level on formaldehyde (MP2 cubic from analytic gradients; measurement only, cost measured first); 3 fix B4(b), a linear start with a held table crashes; 4 done for now.
## Handoff
