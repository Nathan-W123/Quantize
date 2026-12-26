# Current task
Task: T-182
Status: done
Request: Q-275 option 1 (auto-picked, D-377): make cubic symmetry engage on real geometries; re-measure by D-375's floor.
## Brief
- Outcome: cubic_symmetry skips the minus steps it should on real optimised minima, with results within the noise floor, and maleic anhydride's fit at most 0.75 of F's.
- Approach: inside normal_mode_hessian_derivatives, with symmetry on: refit each operation (Kabsch, perm and handedness kept), average the geometry's images until exact (1e-12 A), average the Hessian over the operations; sample the cubic about that geometry. The table's harmonic part keeps the raw Hessian; phi is projected basis-independently (phi_semidiagonal_for_masses), so the mode basis change does not matter beyond FD truncation.
- Tradeoff: the cubic is sampled about a geometry 1e-5 A from the computed minimum, with a Hessian whose asymmetric part (2e-4 of its largest element on maleic) is dropped for the mode shapes; E measures whether it shows.
- Success: D-378.
## Graph
- N1 · build · symmetrisation + tests · after: none · done · handoff: b8f3e9c + linear/orphan fix; 39 tests; real geometries: HN3 1/6, maleic 13/21 skips
- N2 · verify · independent verifier (mutation-test) · after: N1 · done · handoff: claims 1-5 confirmed (off bit-identical over 160 cases; skip exact to 1.3e-11; downstream alpha on-off <= 1e-3 sigma; workers gone in 0.01 s after SIGKILL); 8 of 34 mutants survived, 3 behavioural (M H M, no PDEATHSIG, no parent env) -> tests added, each now killed; two cleanup gaps fixed (wrapper launcher, interrupt while starting)
- N3 · verify · HN3 S+P run (E) · after: N1 · done · handoff: HN3 E passes (bonds <= 0.00132 mA, bar 0.00435); 1 of 6 skipped; moved 4.5e-6 A
- N4 · verify · maleic S+P run (E, V) · after: N2, N3 · done · handoff: maleic E FAILS on one bond error (0.00218 mA, bar 0.00211); V passes (4226 s, 0.61); 29 cubic Hessians, 13 from symmetry; moved 5.9e-5 A -> D-378 (c)
- N5 · plan · records, wrap-up, next question · after: N2, N4 · done · handoff: symmetrisation reverted (harmonic_alpha.py, quantize.py = 8b227b8), worker fixes kept; D-379; README, graph, backlog, learnings updated; Q-276 asked
## Progress
- 17:41 Q-275 auto-picked (D-377).
- 17:45 build done (b8f3e9c, its commit time): 36 tests pass; engage.py on the cached reference Hessians: HN3 11 cubic Hessians (1 skip, moved 2.5e-6 A), maleic 29 (13 skips, moved 1.8e-5 A). Rule D-378 committed before the runs.
## Progress (cont.)
- 17:56 HN3 S+P (symmetrising, e60d9c4): E passes; 1 skip; 363 s beside the verifier (not timed).
- 18:17 maleic S+P started on e60d9c4. Verifier fixes committed in the main tree after it (cleanup paths and tests only; no numerical change).
- 19:33 maleic done (lanes.log): E fails on one bond error, V passes -> D-378 outcome (c). By 19:37 (date -u) symmetrisation reverted; 32 tests pass; the start-up interrupt test checked against e60d9c4's backend (fails there, passes now). 19:45 full suite: 2409 passed, 8 skipped (T-181: 2405; +4 worker tests).
## Observations
- Restarted the HN3 run a minute in (17:46 -> 17:50): a linear-molecule check found the refit turning CO2's C2 into the identity; the fix also rebuilds every molecule's operations, so the measured runs must be on the fixed commit. Killing that run left its two Hessian workers orphaned (the verifier's T-181 note): fixed with the same commit.
- Averaging the Hessian makes a degenerate pair exactly degenerate, so the diagonaliser's basis inside it changes; the T-181 test compared mode by mode against the raw loop and failed on benzene/ammonia/C4 for that reason alone. The right reference is the plain loop about the symmetrised geometry and Hessian.
- engage.py predicted the reference would move 1.8e-5 A (at the cached correction-level minimum); in the timed fit it moved 5.9e-5 A, at the fit's own converged minimum. The prediction counted skips correctly (13) but understated the move.
- My mutant for the start-up interrupt fix was a syntax error: 5 unrelated failures, no evidence. Re-checked by running the test against the file before the fix.
## Pending question
- Q-276 (asked 19:40 UTC; deadline 19:56 UTC; wake-up trig_013zbKEvUtBr9Xu29EJbvYYe)
  - a. cubic_symmetry: 1 remove it (Recommended; skips nothing on real minima); 2 keep it as is; 3 bring the symmetrisation back as an opt-in trade (user's call, never auto-picked).
  - b. Next: 1 back to accuracy: why the best setup hurts benzene's C-C (D-373) (Recommended); 2 hessian_workers on by default (user's call, never auto-picked); 3 done for now.
## Handoff
