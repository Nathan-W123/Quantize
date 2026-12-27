# Current task
Task: T-191
Status: done
Request: Q-283 option 1 (auto-picked, D-400): fix B4(b) (N78): a start geometry that is linear (water at 180 deg) fitted with the Hessian-built (held) corrections crashes in spectral.stacked, 3 targets vs 2 computed constants.
## Brief
- Reproduce on HEAD with t146/verify/run_water.py (analytic water backend, no quantum cost), linear start coords.
- Fix where the 2-vs-3 mismatch arises; success = the linear start either fits (reaching the bent minimum) or stops at config/start time with a clear message, never a broadcast ValueError mid-fit. Bent starts unchanged (regression test on the existing water end-to-end).
## Graph
- N1 · build · reproduce on HEAD, find where 2 constants meet 3 targets · after: none · done · handoff: sanitize_isotopologues drops A at the linear start (engine copy idx [1,2]); _apply_harmonic_alpha_corrections then wrote the raw isotopologue's 3 corrected constants over it; next stacked() broadcast (3,) vs (2,)
- N2 · build · fix + regression test · after: N1 · done · handoff: quantize.py: rebuilt vectors taken at the engine copy's components (_component_positions; refuses a component the rebuild lacks); dev/tests/test_linear_start.py 8 pass + 1 strict xfail (B4(d)); pre-fix worktree fails the e2e test with the original error; 335 related tests pass
- N3 · verify · independent verifier (fresh agent, diff + brief, mutation-tests the new test) · after: N2 · done · handoff: criteria 1-3 hold (bent starts bit-identical to pre-fix; every key aligned in 8 probe configs); 3 of 12 mutants uncaught -> added test_every_rebuilt_vector_follows_the_fits_components; all 3 now caught (t191/mut.py)
## Progress
- 01:23 Q-283 auto-picked (D-400). Reproduced on HEAD; fixed; tests added (a719a79). Verifier: 3 mutants uncaught; alignment test added, all caught (D-401).
## Observations
- New defect found behind the crash (B4(d)): with symmetry auto, a linear start (no minimum from start 1) has its nudged starts fitted as built, yet every step is rejected (|dx_r| 0.066 A against trust 0.005) and no start moves; the run completes with HOH 176 deg and a score that says the starts disagree. symmetry null reaches 105.02 deg (bent start 105.09). Bent starts with auto unaffected (C2v imposed).
## Pending question
- Q-284 (asked 01:48 UTC, deadline 02:03 UTC, wake-up trig_01FEMJhoGh8zBdhpjsh4ePTN): what's next? 1 (Recommended) fix B4(d), auto symmetry freezing a linear start's nudged starts (xfail must flip; bent starts bit-identical; verifier); 2 worker timeout B11(d) as an opt-in setting, off by default; 3 make zero-centred BOB the default (user's call only); 4 done for now. Recommended: 1.
## Handoff
