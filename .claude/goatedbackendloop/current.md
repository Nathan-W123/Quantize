# Current task
Task: T-236
Status: verifying
Request: Q-330 option 1 (auto-picked 14:32 UTC, D-480): fix (a) as an opt-in: solve the joint step inside the imposed group's symmetric directions; default unchanged
## Brief
- Outcome: optimizer.symmetric_subspace_step (default false). On, with a group imposed and the joint objective, each step is dp = S y solving S^T M S y = S^T b (M, b the full step's system; S the group's symmetric Cartesian directions, or their image under B in internal mode). Fixed point = constrained optimum, so species that break the group no longer stop the fit short (D-479).
- Components: SubspaceOptimizer._joint_step/step (subspace arg; split refuses it); MolecularOptimizer(symmetric_subspace_step) + _step_subspace; main-loop step and the Cartesian fallback pass it; runner: _OPTIMIZER_BOOLS key, split+true refused at validation; run log line.
- Tradeoff: none in accuracy (same model, same weights; quantum weight calibration still from the unrestricted J); off by default, so main answers move only when asked (furan up to 0.61 mA).
- Success: analytic water+HDO at its optimum and 8/8 refits (done in unit tests); pyridine, furan, pyrimidine (HF/6-31G) and water+HDO (HF/cc-pVDZ): main fit within 1e-3 widths of its optimum, bootstrap refits usable, widths vs analytic as in the T-235 prototype, main-fit shift vs the T-235 polish; full suite green; independent verifier with mutations all killed.
## Graph
- N1 · build · solver, option, wiring, tests (12) · after: none · done · handoff: analytic water+HDO off 0.94 widths / 0 of 8 refits; on 2e-11 (Cartesian), 6e-6 (internal) / 8 of 8
- N2 · verify · real molecules: water+HDO HF/cc-pVDZ, pyridine, furan, pyrimidine HF/6-31G, run + bootstrap 32 with the option on · after: N1 · pending · handoff: -
- N3 · verify · independent verifier: break it, mutation-test the new tests · after: N1 · pending · handoff: -
- N4 · verify · full suite · after: N1 · pending · handoff: -
## Progress
- 14:40 UTC: N1 done.
- 14:32 UTC: Q-330 auto-picked (option 1), T-236 started.
## Observations
## Pending question
- Q-308b: delete /t215v and /probes_colarge.log (never auto-approved).
## Handoff
