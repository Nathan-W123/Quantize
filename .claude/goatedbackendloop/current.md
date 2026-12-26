# Current task
Task: T-182
Status: building
Request: Q-275 option 1 (auto-picked, D-377): make cubic symmetry engage on real geometries; re-measure by D-375's floor.
## Brief
- Outcome: cubic_symmetry skips the minus steps it should on real optimised minima, with results within the noise floor, and maleic anhydride's fit at most 0.75 of F's.
- Approach: inside normal_mode_hessian_derivatives, with symmetry on: refit each operation (Kabsch, perm and handedness kept), average the geometry's images until exact (1e-12 A), average the Hessian over the operations; sample the cubic about that geometry. The table's harmonic part keeps the raw Hessian; phi is projected basis-independently (phi_semidiagonal_for_masses), so the mode basis change does not matter beyond FD truncation.
- Tradeoff: the cubic is sampled about a geometry 1e-5 A from the computed minimum, with a Hessian whose asymmetric part (2e-4 of its largest element on maleic) is dropped for the mode shapes; E measures whether it shows.
- Success: D-378.
## Graph
- N1 · build · symmetrisation + tests · after: none · done · handoff: b8f3e9c + linear/orphan fix; 39 tests; real geometries: HN3 1/6, maleic 13/21 skips
- N2 · verify · independent verifier (mutation-test) · after: N1 · done · handoff: claims 1-5 confirmed (off bit-identical over 160 cases; skip exact to 1.3e-11; downstream alpha on-off <= 1e-3 sigma; workers gone in 0.01 s after SIGKILL); 8 of 34 mutants survived, 3 behavioural (M H M, no PDEATHSIG, no parent env) -> tests added, each now killed; two cleanup gaps fixed (wrapper launcher, interrupt while starting)
- N3 · verify · HN3 S+P run (E) · after: N1 · done · handoff: E passes (bond errors <= 0.00132 mA vs 0.00435; angle 1.9e-4 vs 5.4e-4); 11 cubic Hessians, 1 from symmetry (resid 1.7e-16 A), reference moved 4.5e-6 A
- N4 · verify · maleic S+P run (E, V) · after: N2, N3 · running on wt182 = e60d9c4 (started 18:17, alone)
- N5 · plan · records, wrap-up, next question · after: N2, N4 · pending
## Progress
- 17:41 Q-275 auto-picked (D-377).
- 17:45 build done (b8f3e9c, its commit time): 36 tests pass; engage.py on the cached reference Hessians: HN3 11 cubic Hessians (1 skip, moved 2.5e-6 A), maleic 29 (13 skips, moved 1.8e-5 A). Rule D-378 committed before the runs.
## Progress (cont.)
- 17:56 HN3 S+P (symmetrising, e60d9c4): E passes; 1 skip; 363 s beside the verifier (not timed).
- 18:17 maleic S+P started on e60d9c4. Verifier fixes committed in the main tree after it (cleanup paths and tests only; no numerical change).
## Observations
- Restarted the HN3 run a minute in (17:46 -> 17:50): a linear-molecule check found the refit turning CO2's C2 into the identity; the fix also rebuilds every molecule's operations, so the measured runs must be on the fixed commit. Killing that run left its two Hessian workers orphaned (the verifier's T-181 note): fixed with the same commit.
- Averaging the Hessian makes a degenerate pair exactly degenerate, so the diagonaliser's basis inside it changes; the T-181 test compared mode by mode against the raw loop and failed on benzene/ammonia/C4 for that reason alone. The right reference is the plain loop about the symmetrised geometry and Hessian.
## Pending question
## Handoff
