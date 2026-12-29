# Current task
Task: T-232
Status: done
Request: Q-326 option 1 (auto-picked 07:01 UTC, D-471): B3(c) validate refuses what run refuses on the bond-offset tilt; B3(d) opt-in disk cache for the bond_targets: mp2 reference minimum.
## Brief
- Outcome: (c) a config quantize validate accepts is never refused by quantize run's bond-offset checks; (d) with output.cache_dir set, a re-run (or quantize uncertainty after quantize run) reads the MP2 reference minimum instead of re-optimising it; answers identical; nothing changes without the key.
- Approach: (c) runner/usability.bond_offsets_check(cfg) resolves backend, level, spectral-only, harmonic_from_hessian, correction level, corrections_at_theory_minimum, bond_offsets, bond_targets as translate does and returns the level, the not-applied reason and the run's refusal; validate_config raises ConfigError with it, translate raises ValueError with it and prints from it. (d) backend/spectral/reference_minimum_cache.py (as hessian_cache.py: exact-input sha256 key, verified on read, atomic write, converged only); make_reference_backend tags the backend with its level settings; output.cache_dir validated like output.root (null = none, non-text refused); plumbed translate -> run_multistart / run_from_config -> _shared_bond_offset_tilt -> setup_tilt -> reference_minimum.
- Tradeoff: exact key = identical answers but a miss when the start differs in the last bit (checked end to end on water).
- Success: validate/translate agree on a config matrix (t149's); unit tests for hit, miss on each key part, corrupt file, unconverged not stored, cache off by default; water B3LYP quantize run twice with bond_targets: mp2 and output.cache_dir: second run reads the cache, same answer bit for bit; full suite passes; verifier mutation-tests the new tests.
## Graph
- N1 · build · (c) shared check in validate and translate · after: none · done · handoff: runner/usability.bond_offsets_check, called at the end of validate_config and by translate; matrix t232/matrix.py: validate-ok-run-refuses 441 -> 0 of 2520; the 450 validate-stricter rows unchanged; 28 shipped configs: verdicts unchanged
- N2 · build · (d) cache module, config key, plumbing · after: none · done · handoff: reference_minimum_cache.py; output.cache_dir; _reference_cache_lookup in _setup_tilt; run line and report say 'when computed; read from the cache'; README
- N3 · verify · tests, config matrix, water end to end, full suite · after: N1, N2 · done · handoff: 79 targeted tests pass; water B3LYP/6-31G(d) mp2 targets: run 2 and quantize uncertainty read the cache (exact key hit across processes), exports byte-identical; full suite on b1bca9f: 2924 passed, 10 skipped (13 min 29 s)
- N4 · verify · independent verifier, mutation test · after: N3 · done · handoff: 4 defects (helper edit not keyed, unwritable cache aborts, ~user traceback, edited numbers read) fixed in a1cc6f0; 52 mutants: 37 killed, 3 equivalent, 12 survivors closed by tests; 7 mutants of the fixes killed; full suite on a1cc6f0: 2939 passed, 10 skipped
## Progress
- 07:45 UTC: full suite on a1cc6f0: 2939 passed, 10 skipped. T-232 done; Q-327 asked.
- 07:33 UTC: verifier fixes a1cc6f0 pushed; probes re-run (all three repros now behave); records written (D-472, B3, graph, L-21, L-29).
- 07:29 UTC: full suite on b1bca9f: 2924 passed, 10 skipped. Verifier still running.
- 07:16 UTC: b1bca9f pushed (both parts, tests, README); full suite and verifier running.
- 07:02 UTC: Q-326 auto-picked option 1 (D-471). T-231's out-of-sample three still running (benzene, maleic anhydride; HN3 queued); background wait bn73el2lq; reported when done (D-470).
## Observations
- The verifier found the matrix test blind to bugs inside bond_offsets_check: validate and run share it, so they agree whatever it does (5 of 12 survivors); closed by pinned outcomes (L-21 updated).
- Exact-key hits held across processes on water: the B3LYP minimum and Hessian reproduced bit for bit, so no rounding was needed.
- quantize uncertainty rebuilds the held corrections and the MP2 minimum that quantize run already computed (run_from_config.build_optimizer_from_config); the held corrections (hours) are the larger repeat; no disk cache exists in the engine run path (hessian_cache.py serves scripts only).
- For a psi4 backend the tilt's level reads psi4_method/psi4_basis from optimizer kwargs that translate never sets, so it is ('', ''): no table (pre-existing; mirrored, not changed).
## Pending question
- Q-327 (asked 07:46 UTC, deadline 08:02 UTC, wake-up trig_01VvMmho4MnxXkgUE2S9McJ5): what's next? 1 (Recommended) extend output.cache_dir to the quantum Hessians of quantize run / uncertainty (opt-in, exact key, answers bit-identical); 2 the level-difference weighting as an opt-in (B1; the user's call); 3 the BOB default (B12; the user's call); 4 done for now.
- Q-308b (delete /t215v and /probes_colarge.log) still pending, never auto-approved.

## Handoff
