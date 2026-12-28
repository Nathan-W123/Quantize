# Current task
Task: T-229
Status: done
Request: Q-321 option 1 (auto-picked 14:03 UTC): the legacy water runner (molecule_runners/run_water.py) prints the outside-group warning run_multistart already records, as quantize run does since T-222.
## Brief
- Outcome: when the selected answer sits outside the C2v its fit was held to, the runner prints quantize run's sentence ("[water] warning: the answer is outside the point group ..."). No answer, default or exit status changes.
- Approach: after select_best_result, print outside_group_note(best["outside_group"]) when set; the selected answer only, as quantize run.
- Success: a test drives main() with recorded results (warned once, before the summary; not for an unselected start); mutation pass; full suite green.
## Graph
- N1 · build · print + test · after: none · done · handoff: 4-line change; 3 tests; 5 mutants, all killed (no print, last start, any start, no prefix, after the summary)
- N2 · verify · full suite · after: N1 · done · handoff: 2837 passed, 8 skipped, 0 failed
## Progress
## Observations
- A 4-line wiring change: mutation pass done inline instead of an independent verifier (the skill's "beyond a small fix" rule).
- Not run end to end: the runner needs ORCA (USE_QUANTUM_PRIOR=True); the wiring is tested with recorded results.
## Pending question
- Q-322 (asked 14:17 UTC): what's next? 1. opt-in rovibrational_corrections.use_builtin_bob: zero_centred (D-391 arm C; default unchanged) (Recommended; checked: D-391 offers C only as a default choice, no opt-in exists, only the harness patch QBOB0); 2. make zero-centred BOB the default (the user's call); 3. project every nudged start, or detection-frame placement (the user's call); 4. Done for now. Deadline 14:33 UTC, wake-up trig_017ccJ3zQCTKbNNhVagz3nNU. Q-308b (delete /t215v and /probes_colarge.log) still pending, never auto-approved.

## Handoff
