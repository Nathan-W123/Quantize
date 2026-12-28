# Current task
Task: T-228
Status: verifying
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
- N2 · verify · full suite (background) · after: N1 · running
- N3 · verify · independent verifier with mutation pass (L-21) · after: N1 · running
- N4 · build · fixes from N3, sweeps rerun · after: N3 · pending
## Progress
## Observations
- L-29 applied before building: D-279 (as-built nudged starts keep a saddle escape) checked; under a stated group every fit is held to the group anyway, so projecting only refused starts loses no escape.
- The spectral-only repro configs underdetermine the structure (ethane C-C 2.2 A): they show the runs finish, not that the projected starts are accurate.

## Pending question

## Handoff
