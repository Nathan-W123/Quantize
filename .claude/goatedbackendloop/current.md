# Current task
Task: T-198
Status: verifying
Request: Q-290 option 1 (auto-picked, D-414): B4(i): a fit that ends on a saddle reports it as the answer with no warning (FAST_DEBUG from planar NH3).
## Brief
- Success: a run whose answer is a saddle of the quantum surface says so (run summary, uncertainty bundle); a one-start run from planar NH3 steps off downhill and ends at the pyramid; ordinary runs bit-identical; regression tests; verifier with mutation tests; no default change.
## Graph
- N1 · build · find how saddles are detected; reproduce · after: none · done · handoff: FAST_DEBUG planar NH3 (fit-level / HF/6-31G corrections x auto/null) all end planar h 0.0, no warning; _stationary_point_is_saddle is the existing test (projected Hessian, -1e-4 of the largest)
- N2 · build · fix + test · after: N1 · done · handoff: MolecularOptimizer.answer_saddle/saddle_step (from the held Hessian within orca_update_thresh of the answer; internal curvatures only); multistart._step_off_saddle shared by _run_one_start (payload step_off_saddle: one start, no stated group) and run_from_config.step_off_saddle (CLI, single fit); results/bundle answer_saddle; run summary + bundle warn when the answer is still a saddle. FAST_DEBUG planar NH3 -> C3v h 0.409-0.414 (4 cases), uncertainty too; stated D3h keeps the saddle with a warning; ordinary runs bit-identical except the new key. 21+1 mutants caught; 2036 related tests pass
- N3 · verify · independent verifier · after: N2 · running
## Progress
- 08:13 Q-290 auto-picked (D-414). Reproduced, fixed, tested.
## Observations
- Limitation: with one start and a separate correction level the held table is built at that level's saddle (no other start to probe); the step-off fit keeps it. Logged for the backlog.
## Pending question
## Handoff
