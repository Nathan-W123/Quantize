# Current task
Task: T-206
Status: done
Request: Q-298 option 1 (auto-picked 20:26 UTC, D-430): finish B13(c): quantize run's results and report record the modes left out of the corrections too. No default change.
## Brief
- One wording (harmonic_alpha.modes_left_out_note) for the uncertainty summary, quantize run's printed warning for the selected answer, and a Warning line in report.md / report.html; each start's result and the report payload carry correction_modes_left_out.
- Success: a quantize run on the analytic water fixture says nothing when nothing is left out; with every build reporting a left-out mode, results, output, both reports and a rebuilt report name it; mutants killed.
## Graph
- N1 · build · result key, printed warning, report lines, payload, shared wording, tests · after: none · done · handoff: multistart.py, run_generic.py, usability.py, harmonic_alpha.py, cli.py; 4 more tests (12 in the file)
- N2 · verify · mutation pass + full suite · after: N1 · done · handoff: 10 mutants, all killed; full suite 2644 passed, 8 skipped
## Progress
- 20:26 Q-298 auto-picked (D-430).
- 20:43 full test suite: 2644 passed, 8 skipped; B13(c) closed.
## Observations
- The HTML report escapes apostrophes: a test reading it must compare with html.escape of the text.
## Pending question
- Q-299 (asked 20:44 UTC, deadline 20:59 UTC, wake-up trig_01EwQ6vPLLuAqFEde3xkZQZ5): what's next? 1 (Recommended) B10: the log's Σα line prints the correction's sigma (alpha/2's) beside alpha's sum; print each number with its own sigma (log text only); 2 B12: stop applying the placeholder BOB correction by default (a default change: the user's call, never auto-picked); 3 let the trust radius grow under repeated capped steps (changes every run: the user's call, never auto-picked); 4 done for now.
## Handoff
