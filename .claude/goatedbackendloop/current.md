# Current task
Task: T-228
Status: done
Request: Q-320 option 1 (auto-picked 12:54 UTC): under a stated point group, a nudged multistart start the group cannot be placed on is fitted projected onto start 1's group instead of ending the run.
## Brief
- Outcome: BALANCED/STRICT runs that today end with "Symmetry error" at a later start (CH2F2 C2v, CH4 C3v, staggered ethane C3v, a 24-atom C2v molecule) run to an answer. Runs that work today are unchanged: only a start the fit would raise on is changed.
- Approach: in run_multistart, after _shared_start_symmetry, when the setting states a group and the nudged starts were not already projected: place the group on each nudged start as its fit will (create_symmetry(label, elems, start), explain=False); a start refused there is replaced by its projection onto start 1's placed group, with a [multistart] line and start_symmetry["projected_starts"]. Start 1 refused: unchanged (its fit raises the full message, as now). run_from_config's multistart path goes through run_multistart.
- Why not in _shared_start_symmetry: run_from_config calls it for single fits too, where the nudged starts are never fitted.
- Trade: none in accuracy; a placement per nudged start (ms; refusals are cheap with explain=False).
- validate (T-227): the nudged-copy warning now counts only projected copies (as-built refusals are handled); wording follows.
- Success: the four failing configs run under BALANCED (backend none); every tracked config's validate output unchanged except where the as-built-only warning goes; tests (unit + run_multistart integration) with mutation sweep; full suite green.
## Graph
- N1 · build · fallback in run_multistart + validate wording + tests · after: none · done · handoff: eb3c393; ethane C3v, CH2F2 C2v, rand24 C2v, CH4 C3v (two orientations) BALANCED backend-none runs all exit 0 now (were exit 1); validate silent on CH2F2/ethane/rand24; 144 targeted tests pass
- N2 · verify · full suite (background) · after: N1 · done · handoff: eb3c393 2823 passed, 8 skipped
- N3 · verify · independent verifier with mutation pass (L-21) · after: N1 · done · handoff: run criteria hold (20 working pairs bit-identical, oracle 2160 starts 0 mismatches, CH4 C3v 41->0 failing); D1 uncertainty still fails with dihedrals auto (run_from_config's dihedral choice before run_multistart); D2 held-corrections probe from start 2 builds it as built; D3 contradictory/no message for a refused projection; D4 README/rotation text; 40 mutants, 8 survived, 2 real (call site after dihedral choice; misplaced-only projections)
- N4 · build · fixes from N3, sweeps rerun · after: N3 · done · handoff: 8d5fd4d; uncertainty and the probe route complete; CH4 Cs says why before it stops; 18 mutants on the fixes, 16 killed, 2 equivalent (guards that only skip a call); targeted 179 passed; full suite 2834 passed, 8 skipped; the verifier's 50 old-vs-new runs rerun on 8d5fd4d: 28 working runs identical (answers, starts, start_symmetry), 17 failing runs now complete, 5 fail in both (refused start 1, or CH4 Cs refused projection)
## Progress
## Observations
- L-P25 missed: I wired the fallback where run_multistart's starts are fitted, not everywhere an optimizer is built on a nudged start (the dihedral choice in run_from_config, the held probe). The verifier found both.
- L-29 applied before building: D-279 (as-built nudged starts keep a saddle escape) checked; under a stated group every fit is held to the group anyway, so projecting only refused starts loses no escape.
- The spectral-only repro configs underdetermine the structure (ethane C-C 2.2 A): they show the runs finish, not that the projected starts are accurate.

## Pending question
- Q-321 (asked 13:47 UTC): what's next? 1. the legacy water runner prints the outside-group warning it records (Recommended; B10, no answer change); 2. zero-centred BOB default (D-391; the user's call); 3. project every nudged start, or place stated groups in the detection frame (the user's call); 4. Done for now. Deadline 14:03 UTC, wake-up trig_01BEuj3yfCvDzDx8RGCEkkpx. Q-308b (delete /t215v and /probes_colarge.log) still pending, never auto-approved.

## Handoff
