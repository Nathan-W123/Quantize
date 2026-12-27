# Current task
Task: T-203
Status: done
Request: Q-295 option 1 (auto-picked, D-424): B13(b): why each Hessian-refresh pass moves only about 1 deg through a torsion's inflection (eclipsed CH3OH); fix it if it is a defect; no default change.
## Brief
- Cause (from the T-201 run's history): every step of each refresh pass is cut to its trust radius (null part 2.1148e-3 at a radius of 2.1154e-3: 0.12 deg of HCOH, 0.78 mA Cartesian) with |g_n| ~2.8e-3, 28x conv_grad_null; the residual is flat; the plateau test reads step_norm < 1e-3 A as "geometry settled" and stops at iteration 11 (window 10 + 1): 11 x 0.12 deg = 1.3 deg per pass, printed "Converged to rank-11 spectral floor".
- Two limits: (1) the plateau test calling a trust-capped drift settled (a false convergence: a defect); (2) the trust radius not growing under accepted capped steps (touches every run: the user's call, not changed).
- Fix (1): an accepted step at its cap (whole step or null part >= 0.99 of its radius) is not settled; such a pass ends on the existing 40-flat fallback, convergence or max_iter.
- Success: the three eclipsed-CH3OH runs move further per pass (and say why they stop); every other run bit-identical (the 57-case suite on HEAD + fix; the 21 benchmark molecules on their own engine 3ddb351 + fix, from the call cache); tests; independent verifier with mutants.
## Graph
- N1 · plan · find the stop · after: none · done · handoff: above
- N2 · build · fix + offline prediction · after: N1 · done · handoff: quantize.py plateau test; at every stored benchmark plateau stop the last step is not capped (42 checkable; 14 from a loop without the fields, steps >= 10x under their radii)
- N3 · verify · reruns (benchmark 21 + suite 57) · after: N2 · done · handoff: final code: benchmark 21/21 identical (every call a cache hit); suite 54/57 identical, the 3 eclipsed-CH3OH runs reach staggered (HCOH -61.06/61.06/180), weighted rms 0.219 -> 0.080, E -1.45 mEh, not-a-minimum warning gone, 8 -> 10 Hessians, 9 -> 22 gradients
- N4 · build · tests · after: N3 · done · handoff: dev/tests/test_plateau_capped_step.py (20 tests); 149 related pass
- N5 · verify · independent verifier · after: N4 · done · handoff: 384-config grid, 32 mutants (30 killed, 1 equivalent, 1 gap); found A (fallback read the pre-autoconfig radius) and B (null clause on joint steps): fixed, tested
- N6 · verify · re-verify of the A/B fixes · after: N5 · done · handoff: A, B, C verified; 2 survivors (the fallback's radius never checked against the one it read) closed; grid 366/384 identical, the other 18 stop later, none worse
## Progress
- 17:30 Q-295 auto-picked (D-424).
- 17:35 fix written; reruns started.
- 17:42 first rerun: eclipsed ethane and trans-H2O2 also changed: the cap test read a 2 pi re-read dihedral step as capped (pre-existing: dp re-read after symmetrising is not wrapped, B14); cap test now reads a wrapped copy (only parts beyond pi, so ordinary steps pass exactly).
- 17:58 rerun: benchmark 21/21, suite 54/57 identical (only the 3 CH3OH).
- 18:12 verifier: A, B, C (test gap), D (end-to-end 2 pi case), E (pre-existing, into B14); A and B fixed; test_split_stall premise rebuilt (max_iter=17); 2628 tests pass.
- 18:29 final code: benchmark 21/21, suite 54/57 identical, CH3OH unchanged from the previous version; committed 4415dd9.
- 18:31 re-verify passed; the fallback-radius check added (mutant killed).
## Observations
- My offline reach count used a proxy filter (|g_n| > 1e-4), not the rule; it missed the two 2 pi cases (L-19 outcome).
- Stopping a background job: kill the job script's own process group (setsid), not the wrapper's; the first stop left xargs running and five quantum jobs overlapped for a few minutes.
## Pending question
- Q-296 (asked 18:31 UTC, deadline 18:47 UTC, wake-up trig_01EDNRGc1hjzrzAHRBM5RmcS): what next? 1 (Recommended) B14: fix the unwrapped dihedral step under symmetry (measure its reach first) and align the bootstrap's _trust_limited; 2 B7: a timeout for Hessian workers; 3 Done for now. Not auto-pickable, offered as a note: growing the trust radius under repeated capped steps (changes every run). Recommended: 1.
## Handoff
