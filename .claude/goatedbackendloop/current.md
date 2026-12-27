# Current task
Task: T-198
Status: done
Request: Q-290 option 1 (auto-picked, D-414): B4(i): a fit that ends on a saddle reports it as the answer with no warning (FAST_DEBUG from planar NH3).
## Brief
- Success: a run whose answer is a saddle of the quantum surface says so (run summary, uncertainty bundle); a one-start run from planar NH3 steps off downhill and ends at the pyramid; ordinary runs bit-identical; regression tests; verifier with mutation tests; no default change.
## Graph
- N1 · build · find how saddles are detected; reproduce · after: none · done · handoff: FAST_DEBUG planar NH3 (fit-level / HF/6-31G corrections x auto/null) all end planar h 0.0, no warning; _stationary_point_is_saddle is the existing test (projected Hessian, -1e-4 of the largest)
- N2 · build · fix + test · after: N1 · done · handoff: MolecularOptimizer.answer_saddle/saddle_step (from the held Hessian within orca_update_thresh of the answer; internal curvatures only); multistart._step_off_saddle shared by _run_one_start (payload step_off_saddle: one start, no stated group) and run_from_config.step_off_saddle (CLI, single fit); results/bundle answer_saddle; run summary + bundle warn when the answer is still a saddle. FAST_DEBUG planar NH3 -> C3v h 0.409-0.414 (4 cases), uncertainty too; stated D3h keeps the saddle with a warning; ordinary runs bit-identical except the new key. 21+1 mutants caught; 2036 related tests pass
- N3 · verify · independent verifier · after: N2 · done · handoff: D1 false saddles at answers the data pull off the quantum minimum (H2O2/CH3OH O-H short: quantum -1.5e-3..-2.1e-2); every BALANCED run warned; one-start H2O2 O-H -0.035 stepped off a minimum to a worse fit (freq_rms 10845 -> 15264) since acceptance was quantum energy only. Also D2 cis-H2O2 better step-off rejected as 'saddle again', D3 symmetry C1 blocked the step-off, D4 unknown read as 'not a saddle', sign flip at a symmetric tie, 10 surviving mutants
- N4 · build · fix N3's defects · after: N3 · done · handoff: answer_saddle also reads the fit's objective (log_probability second difference along the quantum's softest direction; both below -1e-4); step-off kept when fit_objective (at the first fit's weight) is lower, its own reading reported; C1 not a stated group; unknown -> None; tie-safe sign; messages. D1 cases now +0.006..+0.31, bit-identical to pre-task incl. quantum-call counts; NH3 planar -0.15 steps off; cis-H2O2 step-off kept (still a saddle, warned); C1 steps off. 36 mutants caught (1 survivor fixed); 2061 related tests pass; ordinary runs bit-identical. Commit f2cf4a0
- N5 · verify · independent re-verify of f2cf4a0 · after: N4 · done · handoff: criteria 1, 3, 4 pass (no minimum flagged, margins 50x+; 121/133 pairs bit-identical, the rest true saddles; no mis-order); missed a data-made saddle at a quantum minimum (H2CO 35 deg pyramid data: B4(j)); 10/32 mutants survived; torsion step-offs stop partway on a slope (B4(k)); targets differ between fits when corrections follow each fit (B4(l))
- N6 · build · close N5's survivors; 'not a minimum' wording; corrections-at-a-saddle message · after: N5 · done · handoff: 10/10 survivors caught; H2O2 short-O-H end-to-end regression test; 2067 related tests pass. Commits d4a0ba1, c995fd4
## Progress
- 08:13 Q-290 auto-picked (D-414). Reproduced, fixed, tested (b1579ea).
- Verifier found false saddles (D1) and 3 smaller defects; confirmed D1 by rerun; fixed (f2cf4a0); re-verified; survivors closed (d4a0ba1, c995fd4). D-415. Done.
## Observations
- The verifier caught a real design flaw (quantum surface alone is not the test off a quantum stationary point): the independent verify node paid for itself again (L-21).
- Limitation: with one start and a separate correction level the held table is built at that level's saddle (no other start to probe); the step-off fit keeps it. Logged for the backlog.
## Pending question
- Q-291 (asked 2026-12-27 11:00 UTC; deadline 11:16 UTC; wake-up trig_01RTx9w1cDhdirHcMeZH1YXY): what next? 1 (Recommended) B4(j): catch a saddle the data make at a quantum minimum (read the objective along every internal mode of the held Hessian; step off as T-198; bit-identical otherwise; verifier; no default change). 2 B4(k): find why a refit down a torsion stops partway at the rank-N spectral floor. 3 B11(d): an opt-in worker timeout. 4 Done for now.
## Handoff
