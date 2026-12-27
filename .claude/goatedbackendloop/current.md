# Current task
Task: T-204
Status: building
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
- N2 · build · source wrap, cap test simplified, bootstrap aligned, tests · after: N1 · running
- N3 · verify · reruns (benchmark 21 + suite 57) · after: N2 · pending
- N4 · verify · independent verifier · after: N2 · pending
## Progress
- 18:47 Q-296 auto-picked (D-426).
## Observations
## Pending question
## Handoff
