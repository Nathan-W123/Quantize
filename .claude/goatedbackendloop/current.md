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
- N2 · verify · furan and pyrimidine chains (refusals; same signature?) · after: none · running · handoff: furan run 1677 s, unc 102 s: 8 of 8 refused (0.13-0.95, limit 0.057); same signature (asym 0.4-1.3, projected full step ~0 in 6 of 8, posterior step leaves <= 0.034); polish 32 of 32 usable, ratio median 0.955 (0.80-1.28); base 0.063 widths, fix (a) moves its bonds up to 0.61 mA. The benchmark's optimiser uses symmetry='auto' (the default), so benchmark fits carry the bias too. Pyrimidine pending.
- N3 · explore · prototype: constrained Newton polish of each refit in the driver; gate pass rate and cloud vs analytic widths · after: N1 · done · handoff: NEWTON_POLISH=1 in t235/drive.py (Newton steps on the posterior model inside the symmetric basis, then symmetrize, to 1e-4 widths): 32 of 32 usable (was 0 of 16), every refit <= 7.9e-5 widths; bootstrap/analytic target width over 27 coordinates median 0.950, 0.844-1.302 (32 samples: ~13% sampling sd)
- N3b · verify · independent case: water HF/cc-pVDZ under C2v, the example config +/- HDO (Water.yaml's commented block), 16 samples · after: N1 · done · handoff: without HDO 0 of 16 refused (no asymmetric gradient at all); with HDO 10 of 16 (0.29-0.45 widths), the base fit itself 0.058 widths short; Newton polish: 0 of 32 and 0 of 128 refused; at 128 samples bootstrap/analytic: HDO bond 1.106 angle 0.952, no HDO 1.105 / 0.950 (the polish never fires there): the polished cloud equals the engine's where nothing breaks the group. The docstring's ~10,000 clean water/FCHO refits had no symmetry-breaking species (water: H2O, D2O, H2-18O; FCHO Cs).
- N3c · explore · how far fix (a) moves the main fits (a constrained Newton polish of the base fit reaches the same constrained optimum) · after: N1 · done · handoff: pyridine 0.027 -> 8e-7 widths, largest bond shift 0.22 mA (C2-H; C3-H +0.18, C3-C4 +0.09), atom 0.42 mA; water+HDO 0.058 -> 3e-7, O-H +0.026 mA. Small against held-out errors (B3LYP ~1 mA); the bootstrap is where it matters.
- N4 · gate · the engine fix (solve in the symmetric subspace) changes every stated-symmetry run with symmetry-breaking isotopologues: the user's call · after: N2, N3 · pending · handoff: -
## Progress
- 13:35 UTC: N3 done (pyridine polish 32/32, widths in noise); N3b water +/- HDO confirms the cause. Rings still running.
- 13:30 UTC: N1 done (symmetry cause). 13:20 UTC: Q-329 auto-picked, T-235 started; furan, pyrimidine chains running.
## Observations
- Splitting the leftover gradient into parts, then a line search along the posterior's own step, separated "gate wrong" from "optimiser stops short" in two cheap runs.
## Pending question
- Q-308b: delete /t215v and /probes_colarge.log (never auto-approved).
## Handoff
