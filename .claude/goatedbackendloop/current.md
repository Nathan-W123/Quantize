# Current task
Task: T-204
Status: done
Request: Q-296 option 1 (auto-picked 18:47 UTC, D-426): B14: wrap the dihedral parts of the internal step re-read after symmetrising; measure its reach first; align the bootstrap's _trust_limited. No default change.
## Brief
- Defect: in internal mode with symmetry on, dp is re-read as q_trial - q_curr with no dihedral wrap (quantize.py ~4588), so a dihedral at +-180 deg that barely moved reads 2 pi. dp feeds model_delta (g.dp + dp.H.dp/2: the step ratio and acceptance), the step-size convergence test (null_ok), the history's dx_r / dx_n, and through the history the bootstrap's _trust_limited.
- Fix: dp = _dihedral_steps_wrapped(q_trial - q_curr) at the source (T-203's helper: only parts beyond pi change, so every other step is bit-identical); the cap test then reads dx_r / dx_n directly. Bootstrap: a Cartesian-fallback row is a joint step, so no null clause for it (or under the preconditioner).
- Rule (fixed before any result; commit time is its timestamp):
  - R1 reach: every benchmark molecule (21, own engines) and every suite run (57) whose T-201/T-203 logs show no step part > 3 is bit-identical (coordinates, stdout, counts). Expected affected: ethane_ecl_BAL, h2o2_trans_dihT_FD only.
  - R2 the defect is gone: no iteration row in any rerun shows |dx_r| or |dx_n| > 3.
  - R3 affected runs, reported as is: refused steps, iterations, Hessians/gradients, final weighted rms and energy, answer change (max |dx| A, torsions). Kept if each affected run's final weighted rms and energy are both no worse than before by more than 1e-9 relative; if either is worse, the fix is not kept as is: find why (another basin, a stop rule) and report.
  - R4: tests pass (full suite), independent verifier with mutants.
## Graph
- N1 · plan · rule + brief · after: none · done
- N2 · build · source wrap, cap test simplified, bootstrap aligned, tests · after: N1 · done · handoff: quantize.py (wrap at the re-read), bootstrap.py (_trust_limited null_capped, fallback rows), test_dihedral_step_wrap.py (13 tests); two T-203 tests of the removed copy-wrap replaced
- N3 · verify · reruns (benchmark 21 + suite 57) · after: N2 · done · handoff: R1 pass (benchmark 21/21; suite 55/57 vs T-203 final, the 2 expected); R2 pass (no part > 3 anywhere); R3 kept: ethane and trans-H2O2 answers, refusals, iterations and calls identical; only history diagnostics (19 rows' dx/dq norms, model_delta) and the printed table changed
- N4 · verify · independent verifier · after: N2 · done · handoff: criteria 1-3 confirmed (no fit without a turn changed; 35 trans-HOOH fits sane; every other differencing site wraps); D1 the preconditioner premise wrong (a no-op in internal mode; null parts at exactly the cap read as uncut), D2 the fallback trigger reads dp and was untested, D3 comments overstated acceptance; 24 mutants, 19 killed, 4 equivalent, 1 gap
- N5 · build · fixes · after: N4 · done · handoff: preconditioner exclusion removed from the cap test; bootstrap change reverted (no reachable row differs); fallback-trigger and preconditioned-cap tests added, mutants M12 and P1 killed; comments corrected; probe on current code: preconditioned null parts at the cap flagged by both tests
## Progress
- 18:47 Q-296 auto-picked (D-426).
- 18:48 rule committed (1ae8000).
- 19:05 reruns done: R1, R2 pass; R3 kept (no answer changed: the joint step test reads the realised step, already wrapped).
- 19:14 verifier back; D1-D3 confirmed and fixed (reruns unaffected: both runners hard-code the preconditioner off, and the reverted bootstrap reads split rows only).
- D-427 written, B14 closed, graph and lessons updated (learnings consolidated 125 -> 119).
- 19:33 full test suite: 2632 passed, 8 skipped.
## Observations
- B14's "11 of 19 refused" was correlation: the joint step test reads _dp_realised (wrapped); I had not checked which readers see dp before stating the impact (L-20 outcome).
- A test that calls a spied function while iterating over the spy's own list grows the list under the loop: call the real function captured before patching.
## Pending question
- Q-297 (asked 19:34 UTC, deadline 19:49 UTC, wake-up trig_01WH7169R5NTzKv8hfofuLpN): what's next? 1 (Recommended) B13(c): record the modes left out of the corrections in the uncertainty bundle; 2 let the trust radius grow under repeated capped steps (changes every run: the user's call, never auto-picked); 3 B4(m) read a downward kink at a quantum minimum (needs a depth threshold: the user's call, never auto-picked); 4 done for now.
## Handoff
