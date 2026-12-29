# Current task
Task: T-234
Status: building
Request: Q-328 option 1 (auto-picked 10:53 UTC, D-476): output.cache_dir also keeps the correction level's minimum search; measure run -> uncertainty on pyridine HF/6-31G with and without.
## Brief
- Outcome: with output.cache_dir set, a repeated run or an uncertainty run after a run reads the held corrections' minimum search instead of repeating it; answers bit for bit on one thread; nothing changes without the key.
- Approach: CachedBackend offers optimise only when the inner backend has one (__getattr__); key adds the bound search arguments; the file (call "optimise") holds start coords, answer, the last_optimise record, the printed lines (result_sha256 over them) and the state after; a hit restores state, last_optimise and replays the lines. Tally gains "minimum searches".
- Tradeoff: none on answers; a few KB per search on disk.
- Success: unit tests (hit = uncached bit for bit incl. the next calls and the end state; warnings replayed; argument change misses; non-JSON argument not cached; no optimise offered when the inner has none; damaged file a miss); pyridine HF/6-31G run + uncertainty, uncached vs cached: identical exports, times; full suite; mutation pass.
## Graph
- N1 · build · cached optimise + format + tally + tests · after: none · done · handoff: e9800c5; CachedBackend._cached_optimise via __getattr__; file call 'optimise' (answer, record as ordered pairs, printed text, result_sha256); 76 tests pass; smoke (t234/smoke.py): b3lyp/hf/mp2 and a 2-step search bit for bit incl. state, record order, warnings
- N2 · verify · pyridine HF/6-31G run -> uncertainty, uncached vs cached, timings · after: N1 · running · handoff: t234/e2e (8 isotopologues, BALANCED), worktree wt234 at e9800c5. run: uncached 2789 s, cached-store 2765 s, cached-read 10 s; all 11 exports byte-identical across the three (rerun log: 55 of 55 Hessians and 1 of 1 searches read, every start read). Cached uncertainty 123 s, rc=3: both bootstrap samples refused by the refit-convergence check (0.4 and 0.597 posterior widths from own optimum, limit 0.0756); uncached uncertainty still running, to compare
- N3 · verify · full suite + mutation pass of the new branches (inline: small, one wrapper method and one file format) · after: N1 · running · handoff: 14 mutants (t234/mut/mut.py) on 2ec2d00 in wtm234; full suite after
## Progress
- 12:40 UTC: 2ec2d00 (log line names the search). Mutation pass running. T-231 wait ended at 61 of 66 (maleic anhydride b, c still running 2.5 h); re-armed.
- 11:01 UTC: e9800c5 pushed; pyridine chains started; mutation pass waits for them (CPU cap).
- 10:54 UTC: Q-328 auto-picked (D-476). T-231: 61 of 66 arms done (wait bluu0vi49).
## Observations
- The search record came back in sorted key order (the header is written sorted): equal as a dict, different as text. The smoke test compared repr, which caught it.
- My argument test first assumed two searches on one backend share a key; the second starts from the first's state, so it is rightly a miss.
## Pending question
- Q-308b: delete /t215v and /probes_colarge.log (never auto-approved).
## Handoff
