# Current task
Task: T-236
Status: done
Request: Q-330 option 1 (auto-picked 14:32 UTC, D-480): fix (a) as an opt-in: solve the joint step inside the imposed group's symmetric directions; default unchanged
## Brief
- Outcome: optimizer.symmetric_subspace_step (default false). On, with a group imposed and the joint objective, each step is dp = S y solving S^T M S y = S^T b (M, b the full step's system; S the group's symmetric Cartesian directions, or their image under B in internal mode). Fixed point = constrained optimum, so species that break the group no longer stop the fit short (D-479).
- Components: SubspaceOptimizer._joint_step/step (subspace arg; split refuses it); MolecularOptimizer(symmetric_subspace_step) + _step_subspace; main-loop step and the Cartesian fallback pass it; runner: _OPTIMIZER_BOOLS key, split+true refused at validation; run log line.
- Tradeoff: none in accuracy (same model, same weights; quantum weight calibration still from the unrestricted J); off by default, so main answers move only when asked (furan up to 0.61 mA).
- Success: analytic water+HDO at its optimum and 8/8 refits (done in unit tests); pyridine, furan, pyrimidine (HF/6-31G) and water+HDO (HF/cc-pVDZ): main fit within 1e-3 widths of its optimum, bootstrap refits usable, widths vs analytic as in the T-235 prototype, main-fit shift vs the T-235 polish; full suite green; independent verifier with mutations all killed.
## Graph
- N1 · build · solver, option, wiring, tests (12) · after: none · done · handoff: analytic water+HDO off 0.94 widths / 0 of 8 refits; on 2e-11 (Cartesian), 6e-6 (internal) / 8 of 8
- N2 · verify · real molecules: water+HDO HF/cc-pVDZ, pyridine, furan, pyrimidine HF/6-31G, run + bootstrap 32 with the option on · after: N1 · done · handoff: all rc=0; 32 of 32 usable on each (was 0 of 16 / 8 / 8, water 6 of 16); refits within 3.2e-5 widths; sd/analytic median pyridine 0.949, furan 0.955, pyrimidine 0.902 (= the T-235 prototype); largest bond shift vs off 0.22 / 0.61 / 0.66 mA, water O-H +0.025 (= T-235 predictions). Runs 93-203 s, unc 101-178 s (mostly cached)
- N3 · verify · independent verifier: break it, mutation-test the new tests · after: N1 · done · handoff: no defects; criteria 1-6 verified (default bit-identical to 60b5277 on 13 fits + bootstrap, 166 existing tests; NH3, H2CO, HCCH, N2 probes on a pairwise backend). 25 mutants: 17 killed, 4 equivalent, 4 real gaps (fallback x2, K, isotropic prior) -> 4 tests added, all 4 killed
- N4 · verify · full suite · after: N1 · done · handoff: c37cb99: 3029 passed, 10 skipped, 4 warnings (baseline + 12 new), 1100 s; the 4 later tests 16 of 16
## Progress
- 15:07 UTC: N3, N4 done; T-236 done. Q-331 asked.
- 14:48 UTC: N2 done (four molecules, all refits usable); N3 verifier and N4 suite running.
- 14:40 UTC: N1 done.
- 14:32 UTC: Q-330 auto-picked (option 1), T-236 started.
## Observations
- The verifier's mutants found the fallback path and two system terms untested: the shipped tests exercised only the paths the fits happened to take (K was zero in all 12 solves). Parametrise a solver test over every term the system carries.
- The T-235 prototype (Newton polish in the driver) predicted the shipped fix's numbers to 3 decimals; prototyping the fix outside the engine first made the verify node a confirmation, not a search.
## Pending question
- Q-331 (what's next): 1 benchmark the setting on the T-231 held-out set at B3LYP, measurement only (Recommended); 2 when every refit is refused under a group with symmetry-breaking species, say so and name the setting; 3 turn the setting on by default (moves answers: never auto-picked); 4 done for now. Deadline 15:23 UTC, wake-up trig_019kXWJ582U8tod4N2v9jLPC.
- Q-308b: delete /t215v and /probes_colarge.log (never auto-approved).
## Handoff
