# Current task
Task: T-235
Status: building
Request: Q-329 option 1 (auto-picked 13:20 UTC, D-478): diagnose why pyridine HF/6-31G's bootstrap refits stop short of their own optimum (B15); check one or two more rings; measure only.
## Brief
- Outcome: the cause of the refusals, how often, on which molecules, and a measured fix candidate for the user to decide; no engine change.
- Approach: instrument the refits in-process (t235/drive.py wraps MolecularOptimizer.run inside bootstrap workers; pyridine reads its cache, ~90 s a run); furan and pyrimidine HF/6-31G chains (run then 8-sample uncertainty) in wt235 at 377db2e.
- Success: a cause shown by a measurement that separates it from the alternatives; refusal rates on three rings; a prototype that brings refits to their optimum, with its cloud against the analytic widths.
## Graph
- N1 · explore · instrument pyridine's refits · after: none · done · handoff: 16 of 16 refused (0.19-0.89 widths); every polish pass ends on plateau at 11 iterations with ~1e-5 A steps (ratio 0.9) or all steps rejected; leftover gradient is spectral; the posterior Newton step (5-15 mA) lowers Phi and leaves 0.003-0.018 widths: the gate is right. Cause: symmetry. 27 physical directions, 10 symmetric (C2v); four species break C2v; at each refit's end the full-space Newton step projected onto C2v is ~0 (0.002-0.24) while the constrained step is 0.3-0.9: the step solves the full system, then symmetrize() projects, so its fixed point is P M^-1 g = 0, not P g = 0. Draws inflate the asymmetric gradient (0.7-2.4 widths vs the base's 0.07); the base fit carries the same bias at 0.027 widths.
- N2 · verify · furan and pyrimidine chains (refusals; same signature?) · after: none · running · handoff: t235/times.txt
- N3 · explore · prototype: constrained Newton polish of each refit in the driver; gate pass rate and cloud vs analytic widths · after: N1 · pending · handoff: -
- N4 · gate · the engine fix (solve in the symmetric subspace) changes every stated-symmetry run with symmetry-breaking isotopologues: the user's call · after: N2, N3 · pending · handoff: -
## Progress
- 13:30 UTC: N1 done (symmetry cause). 13:20 UTC: Q-329 auto-picked, T-235 started; furan, pyrimidine chains running.
## Observations
- Splitting the leftover gradient into parts, then a line search along the posterior's own step, separated "gate wrong" from "optimiser stops short" in two cheap runs.
## Pending question
- Q-308b: delete /t215v and /probes_colarge.log (never auto-approved).
## Handoff
