# Current task
Task: T-211
Status: done
Request: Q-303 option 1 (auto-picked 23:04 UTC, D-440): warn when a row is both marked as corrected and carries a correction sigma stated in the input. Warning only.
## Brief
- Probe first whether a normal run hits it (it must not warn on every fit): in-process water run, count marked rows with a stated sigma.
- SpectralEngine lists such rows; the optimizer prints one [correction-warning] per set, at both places marks are set.
## Graph
- N1 · build + verify · rows_with_two_correction_sigmas, _warn_two_correction_sigmas, 7 tests, 7 mutants, full suite · after: none · done · handoff: spectral.py, quantize.py; test_two_correction_sigmas.py; full suite 2660 passed, 8 skipped
## Progress
- 23:04 Q-303 auto-picked (D-440).
- Probe: default run 0 conflicts in 8298 marked rows; sigma_correction_mhz on H2-16O conflicts on every call.
- 23:23 full test suite: 2660 passed, 8 skipped.
## Observations
- A probe that patches a class saw nothing: the starts run in worker processes. Force one in-process worker (or capture at the fd) before reading a zero.
- A "not in output" assertion passes on empty output: pair it with a premise that the output holds what the run prints.
## Pending question
- Q-304 (asked 23:24 UTC, deadline 23:40 UTC, wake-up trig_01RZBhSH1WmVes2QBQj2wUbk): what's next? 1 (Recommended) B4(h): an exactly linear start keeps A with a zero Jacobian row and a 1-start run stays at 180 deg (1e-9 A off, A is dropped and the fit bends); treat exact like near-linear; measure first, stop if any answer moves; 2 B10 (c): cache the error parts stacked rebuilds every call (residual-only +60% on cheap backends), bit-identical answers; 3 B12: stop applying the placeholder BOB correction by default (the user's call, never auto-picked); 4 done for now.
## Handoff
