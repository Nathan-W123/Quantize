# Current task
Task: T-181
Status: done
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
- N3 · build · cubic_symmetry + hessian_workers (opt-in), config plumbing, tests · after: N2 · done · handoff: harmonic_alpha (cubic_symmetry_operations, loop), pyscf run_hessians + worker script, quantize/run_generic/usability plumbing, 19 tests
- N4 · verify · independent verifier (mutation-test new tests) · after: N3 · done · handoff: no code bug; round 1 13/28 mutants survived (transform convention, tolerance, plumbing) -> tests added; round 2 26/31 killed; the last two real survivors (tilt guard, CPU cap) now killed; M10/M11 harmless
- N5 · verify · measure on two molecules by the rule · after: N3 · done · handoff: K holds to run-to-run noise (old-vs-old control), E passes both, V fails (0.81), symmetry 0 skips; D-376
- N6 · plan · records, wrap-up, next question · after: N4, N5 · done · handoff: records, README, backlog B11, Q-275

## Progress
- 12:39 UTC Q-274 auto-picked option 1 (D-374).
- 13:15 profile done (D-375); rule written before any build.
- 13:21 floor F hydrazoic acid: bond errors move <= 0.0022 mA, angle 0.0003 deg, z 0.0005 (vs T-179 base). Maleic anhydride F running alone (timed for V).
- 13:30 build done; 67 targeted tests pass (19 new).
- 17:25 full suite: 2405 passed, 8 skipped (11 min, serial). T-181 done.
- 17:21 K control: old code vs T-179 differs by the same 1e-11 mA as new vs T-179 -> off unchanged to run-to-run noise.
- 17:12 maleic S+P: E passes (bond errors move <= 0.00059 mA vs bar 0.00211; angle 1.1e-5 deg; the rest <= 1.6e-4); V FAILS: 5644 s vs 6952 s = 0.81 (bar 0.75); 42 cubic Hessians via workers at 112 s each vs ~145 s sequential; 0 from symmetry. D-376 written. Old-vs-old K control (wt179) and the full test suite running.
- 15:32 HN3 S+P: E passes (bond errors move <= 0.00141 mA vs bar 0.00435; angle 1.8e-4 vs 5.4e-4; the rest <= 3e-4 vs 2e-3); 346 s vs 461 s (0.75); 12 cubic Hessians via workers, 0 minus steps from symmetry.
- 15:40 why 0: the theory start geometries are symmetric only to ~1e-5 A (HN3 out-of-plane 6e-6 A; maleic 2.5e-5 A), and the finder builds each operation from two reference atoms, so its residual is 7.9e-5 (HN3 mirror) and 2.3e-5..7e-5 A (maleic) -- all over the 1e-5 A gate. Maleic will skip 0 of 21 too, so its S+P run measures P alone. Fix (not built): symmetrise the reference geometry (project onto its group) and Kabsch-refine each operation, then re-measure.
- 15:26 K (HN3, off, cold, 2 threads, d48e24f): all quantities match base to ~1e-11 mA / 1e-12 rel, not bit for bit. The first cached call (Hessian at the correction-level minimum, before any T-181 code) already differs by 1.7e-13 Eh -> run-to-run threaded-DFT noise. Old-vs-old control (wt179, same settings) queued after the timing runs.
- 15:18 floor F maleic: bond errors move <= 0.00105 mA (bar 0.0021), angle 3e-5 deg, z rms 1e-4, max|z| 1.4e-4, median sd 7e-6; 6952 s alone at 4 threads -> V bar 5214 s. K (HN3 _k181) started on d48e24f.
- 14:05 verifier rounds 1-2 done; tests now 28; report line printed once (at the build); workers capped at the usable CPUs.

## Observations
- The D-375 symmetry estimate (HN3 1/6, maleic 12/20, benzene 19/30) counted operations found at the finder's 1e-3 A tolerance, not the 1e-5 A gate on real reference geometries; on the real geometries the gate admits 0. Check a feature's engagement condition on the real input before building it.
- D-375 asked K for an exact match, but a threaded B3LYP fit does not reproduce itself bit for bit (1.7e-13 Eh at its first call). An exact-match bar needs a deterministic check (the verifier's single-thread HF runs) or an old-vs-old control.
- The first test file passed 13 of 28 mutants, all three transform-convention ones among them: every test molecule used mirror operations, where M = M^T. The verifier's mutation run, not my tests, caught it.
- The cubic's modes are the lightest isotopologue's, so benzene's symmetry in the loop is C2v, not D6h (its parent has no spectrum); symcount had overcounted.
- Degenerate modes (ammonia e) are not covered: the diagonaliser's basis is arbitrary. Aligning them is a possible follow-up.

## Pending question
- Q-275 (asked 17:25 UTC, deadline 17:41 UTC): what next? 1 (Recommended) make cubic symmetry engage: symmetrise the reference geometry and best-fit each operation (opt-in path only), re-measure maleic anhydride by the D-375 rule; 2 back to accuracy: diagnose why the best setup moves benzene's C-C away (the T-180 trade); 3 remove cubic_symmetry, keep the workers; 4 done for now. Recommended pick at the deadline: 1. Wake-up id: trig_01MUHEMsiWZYw7xZFtw2FZBB.

## Handoff
