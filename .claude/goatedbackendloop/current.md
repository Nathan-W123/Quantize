# Current task
Task: T-233
Status: done
Request: Q-327 option 1 (auto-picked 08:02 UTC, D-473): output.cache_dir also keeps the quantum Hessians and gradients, so a re-run or quantize uncertainty after quantize run reads them.
## Brief
- Outcome: with output.cache_dir set, a repeated quantize run, or quantize uncertainty after quantize run, reads the Hessians (held corrections, cubic field, fits, posterior) and gradients instead of recomputing them; answers bit-identical to the uncached run; nothing changes without the key.
- Approach: backend/quantum_cache.py: QuantumCallCache (exact sha256 key, verified on read incl. a payload digest, atomic npz writes) and cached_backend(inner, root), a forwarding wrapper (a subclass with run_hessians only when the inner class has it). PySCFBackend declares CACHE_STATE_ATTRS and its code files, and exposes the SCF guess (get/restore). MolecularOptimizer(quantum_cache_dir=...) wraps the fit backend and the correction backend at construction; translate_config passes output.cache_dir. Hit/miss counts reported.
- Tradeoff: an exact key misses on any last-bit difference; disk use grows with each new geometry (no eviction).
- Success: unit tests (hit bit for bit; each key part misses; state restored; damaged file is a miss; non-JSON setting disables caching; no wrapper without the key; ORCA/psi4 not wrapped; run_hessians partial hits); water B3LYP quantize run twice and quantize uncertainty after it: second run all hits and exports byte-identical to an uncached run; uncertainty output identical to an uncached uncertainty; timings; full suite; verifier mutation-tests.
## Graph
- N1 · build · cache module + pyscf declarations + optimizer/translate wiring + tests · after: none · done · handoff: 69b78c4; backend/quantum_cache.py; pyscf cache_state/restore_cache_state with a held-mean-field rebuild (D-474); 40 tests pass
- N2 · verify · water end to end (run x2, uncertainty, uncached controls), timings · after: N1 · done · handoff: t233/e2e: old uncached = new uncached = cached run 1 = cached run 2 (all ten exports byte-identical); run 32 s -> 4 s; uncertainty bootstrap 2 samples 39 s -> 9 s, outputs identical but times/paths
- N3 · verify · independent verifier, mutation test · after: N1, N2 · done · handoff: 4 defects (threads not keyed: confirmed, exports differed; a failed call lost the rebuild; a forged file with its digest rewritten is served; ORCA log line), 16 non-equivalent survivors of 72, each with a kill test (v233/killtests); full suite on 69b78c4: 2979 passed
- N4 · build · fixes (D-475) + kill tests, inline mutation pass · after: N3 · done · handoff: a77e1cc; 62 tests; 13 of 13 fix mutants killed; checker's tests 18 of 19 pass on it (the forged file is documented, not fixed); e2e3: 2-thread cache not read at 1 thread, exports identical; full suite on a77e1cc: 3001 passed, 10 skipped, but 66 fork-in-a-threaded-process warnings: the two-thread tests left pyscf's second OpenMP thread alive in the test process; b1fe0dc runs them in a child process and guards the thread count (mutation-checked); full suite on b1fe0dc: 3002 passed, 10 skipped, 4 warnings (no fork warnings)
## Progress
- 10:37 UTC: T-233 done; Q-328 asked (deadline 10:53 UTC, trig_01FqCACZFGFUJENK9mCwDWuK). T-231: 61 of 66 arms done (benzene done; maleic anhydride b, c and hydrazoic acid left; wait bluu0vi49).
- 10:20 UTC: full suite on a77e1cc passed (3001) with 66 new fork warnings; fixed in the tests (b1fe0dc); suite re-running.
- 09:58 UTC: a77e1cc pushed (D-475 fixes); full suite started on it.
- 08:40 UTC: full suite on 69b78c4: 2979 passed, 10 skipped (15 min 45 s, alongside two T-231 lanes and the verifier).
- 08:25 UTC: 69b78c4 pushed; e2e identical and 8x/4x faster on water; verifier and full suite launched.
- 08:03 UTC: Q-327 auto-picked (D-473); design from reading quantize.py, multistart.py, pyscf_backend.py (the SCF guess is chained across geometries, so a hit restores it).
## Observations
- A passing suite still changed: warnings went 1 -> 66. Reading the warning count, not only pass/fail, caught a test-isolation fault (an OpenMP thread outliving a two-thread test, then forked by later files).
- Two of my mutation runs 'killed' by setup error (missing basetemp parent): a kill must be a failed assertion, not an error.
- Assumed design (guess restore only) failed its own bit-for-bit smoke test twice: pyscf's density carries orbital tags, and a mean field held at a geometry is reused. Measuring before writing tests caught both (D-474).
- The pyscf batch worker resets each geometry to the parent's density, but its threads depend on the batch's length, so on several threads a batch's results do depend on its size (D-475).
- pyscf on two threads does not repeat itself even uncached; the first bit-for-bit claim (and the verifier's batch defect test) silently assumed one thread. A two-thread repeat of the uncached path would have shown it before the claim was written.
- My inline mutant M13 first changed nothing and 'survived'; rebuilt as a real misses-only mutant it survived until a two-thread test was added.
- The benchmark's hessian_cache.py rounds geometries to 1e-9 A and keys on method/basis only; not reused for the engine (exactness, D-473).
## Pending question
- Q-328 (asked 10:37 UTC, deadline 10:53 UTC, wake-up trig_01FqCACZFGFUJENK9mCwDWuK): what's next. 1 (Recommended) cache the correction level's minimum search under the same opt-in output.cache_dir, then measure run -> uncertainty on pyridine HF/6-31G with and without; 2 ship the level-difference weighting (B1) as an opt-in (the user's call); 3 wire computed g-tensors into the configs (the user's call); 4 done for now.
- Q-308b: delete /t215v and /probes_colarge.log (never auto-approved).
## Handoff
