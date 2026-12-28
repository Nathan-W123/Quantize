# Current task
Task: T-230
Status: done
Request: Q-322 option 1 (auto-picked 14:33 UTC): opt-in rovibrational_corrections.use_builtin_bob: zero_centred (D-391 arm C); default unchanged.
## Brief
- Outcome: a config can ask for the built-in BOB placeholders to shift nothing and keep their width (arm C), which D-391 measured as the most accurate of three arms; the default (true) and false unchanged.
- Approach: get_builtin_bob_params(zero_centred=True) marks built-in element entries (_zero_centred); bob_delta_b skips their value, keeps sigma and the unknown-axis bound. User bob_params keep their shift. run_generic parses zero_centred (spellings) via bob_zero_centred_setting.
- Success: through the benchmark harness, molecules reproduce T-187's stored arm-C outputs exactly; tests; verifier mutation pass; full suite green.
## Graph
- N1 · build · opt-in + tests + README · after: none · done · handoff: 3767ea5; 83 tests pass; ketene and pyridine reproduce T-187 arm C exactly (bonds, z, widths, coords), opt-in == old patch bit for bit on ketene
- N2 · verify · full suite · after: N1 · done · handoff: 3767ea5: 2867 passed, 8 skipped
- N3 · verify · independent verifier with mutation pass (L-21) · after: N1 · done · handoff: 0 diffs in 6362 rows vs the patch; default/false identical in 270 cases; D1 (unknown text read as true) fixed in 33c4a47; README wording fixed; 34 mutants 28 killed 5 equivalent 1 gap closed; fix: 9 mutants all killed (cd8ff2d); full suite 2890 passed
## Progress
- Done: 3767ea5 (opt-in), 33c4a47 (refuse unknown text, README), cd8ff2d (key-absent test). D-466.
## Observations
- Furan did not replay from T-187's cache: the current engine takes a different path there than T-187's engine (wt163) and computes fresh Hessians, so its run hit the 1700 s limit; ketene and pyridine replay exactly.
- L-29 applied: D-391 offers C only as a default option (never Recommended); no opt-in existed (harness patch QBOB0 only).
- The harness (t165/qeng15.py = qeng14 + QBOBZC) replays T-187 from its quantum cache in seconds per molecule: a cheap exact check of an engine opt-in against a stored measurement.
## Pending question
- Q-323 (asked 15:18 UTC, deadline 15:34, trig_01HCXFujpssCfzeHpQYsyKpL): what next? 1 (Recommended) measure default / false / zero_centred BOB under the engine's own default setup on the 19 (measurement only); 2 make zero_centred the default (user's call, never auto-picked); 3 done for now.
- Q-308b (delete /t215v and /probes_colarge.log) still pending, never auto-approved.

## Handoff
