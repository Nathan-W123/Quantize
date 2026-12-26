# Current task
Task: T-181
Status: building
Request: (Q-274 auto-pick, D-374) faster fits with no change in results

## Brief
- Outcome: a shorter wall clock per fit, results unchanged within the code's own noise.
- Where the time goes: 2(3N-6) displaced analytic Hessians for the cubic force field (harmonic_alpha.normal_mode_hessian_derivatives), ~90% of a fit's Hessians; benzene ~220 s per Hessian at 2 threads.
- Candidates: (a) symmetry: where an operation of the molecule maps the +step geometry onto the -step one, the -step Hessian is the transformed +step one (no SCF); (b) the displaced Hessians in parallel processes, if pyscf's threading scales poorly.
- Tradeoff: neither is bit-identical (chained SCF guesses, DFT grids not exactly symmetric); the bar is the noise floor from reordering the same calls.
- Success: rule set after the profile and before any speedup is measured.

## Graph
- N1 · explore · profile: thread scaling of one benzene Hessian; how many displaced Hessians symmetry covers (benzene, maleic anhydride, hydrazoic acid) · after: none · done · handoff: D-375 (2x2 processes 1.5x throughput; symmetry ~30% fewer on C2v/D6h)
- N2 · plan · rule: noise floor, exactness bar, speed bar · after: N1 · done · handoff: D-375
- N3 · build · cubic_symmetry + hessian_workers (opt-in), config plumbing, tests · after: N2 · running
- N4 · verify · independent verifier (mutation-test new tests) · after: N3 · pending
- N5 · verify · measure on two molecules by the rule · after: N3 · pending
- N6 · plan · records, wrap-up, next question · after: N4, N5 · pending

## Progress
- 12:39 UTC Q-274 auto-picked option 1 (D-374).
- 13:15 profile done (D-375); rule written before any build.

## Observations

## Pending question

## Handoff
