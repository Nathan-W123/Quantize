# Current task
Task: T-233
Status: building
Request: Q-327 option 1 (auto-picked 08:02 UTC, D-473): output.cache_dir also keeps the quantum Hessians and gradients, so a re-run or quantize uncertainty after quantize run reads them.
## Brief
- Outcome: with output.cache_dir set, a repeated quantize run, or quantize uncertainty after quantize run, reads the Hessians (held corrections, cubic field, fits, posterior) and gradients instead of recomputing them; answers bit-identical to the uncached run; nothing changes without the key.
- Approach: backend/quantum_cache.py: QuantumCallCache (exact sha256 key, verified on read incl. a payload digest, atomic npz writes) and cached_backend(inner, root), a forwarding wrapper (a subclass with run_hessians only when the inner class has it). PySCFBackend declares CACHE_STATE_ATTRS and its code files, and exposes the SCF guess (get/restore). MolecularOptimizer(quantum_cache_dir=...) wraps the fit backend and the correction backend at construction; translate_config passes output.cache_dir. Hit/miss counts reported.
- Tradeoff: an exact key misses on any last-bit difference; disk use grows with each new geometry (no eviction).
- Success: unit tests (hit bit for bit; each key part misses; state restored; damaged file is a miss; non-JSON setting disables caching; no wrapper without the key; ORCA/psi4 not wrapped; run_hessians partial hits); water B3LYP quantize run twice and quantize uncertainty after it: second run all hits and exports byte-identical to an uncached run; uncertainty output identical to an uncached uncertainty; timings; full suite; verifier mutation-tests.
## Graph
- N1 · build · cache module + pyscf declarations + optimizer/translate wiring + tests · after: none · done · handoff: 69b78c4; backend/quantum_cache.py; pyscf cache_state/restore_cache_state with a held-mean-field rebuild (D-474); 40 tests pass
- N2 · verify · water end to end (run x2, uncertainty, uncached controls), timings · after: N1 · done · handoff: t233/e2e: old uncached = new uncached = cached run 1 = cached run 2 (all ten exports byte-identical); run 32 s -> 4 s; uncertainty bootstrap 2 samples 39 s -> 9 s, outputs identical but times/paths
- N3 · verify · independent verifier, mutation test · after: N1, N2 · running · handoff: launched on 69b78c4; full suite on 69b78c4: 2979 passed, 10 skipped
## Progress
- 08:40 UTC: full suite on 69b78c4: 2979 passed, 10 skipped (15 min 45 s, alongside two T-231 lanes and the verifier).
- 08:25 UTC: 69b78c4 pushed; e2e identical and 8x/4x faster on water; verifier and full suite launched.
- 08:03 UTC: Q-327 auto-picked (D-473); design from reading quantize.py, multistart.py, pyscf_backend.py (the SCF guess is chained across geometries, so a hit restores it).
## Observations
- Assumed design (guess restore only) failed its own bit-for-bit smoke test twice: pyscf's density carries orbital tags, and a mean field held at a geometry is reused. Measuring before writing tests caught both (D-474).
- The pyscf batch worker resets each geometry to the parent's density, so batch results do not depend on the batch's composition.
- The benchmark's hessian_cache.py rounds geometries to 1e-9 A and keys on method/basis only; not reused for the engine (exactness, D-473).
## Pending question
- Q-308b: delete /t215v and /probes_colarge.log (never auto-approved).
## Handoff
