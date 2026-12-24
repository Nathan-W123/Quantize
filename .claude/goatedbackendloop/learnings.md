# goatedbackendloop learning reference
Sessions: 1 · Last consolidated: 2026-12-18

## Stated preferences
- Keep the loop running until the user says stop. Never mark "Done for now" Recommended, and never let a deadline end the loop; when little is left, recommend the most useful real work or a measurement · scope: all projects · stated 2026-11-11, restated 2026-11-28 ("Why do you keep stopping the loop", after Q-185)
- "Whatever u lean on do it stop breaking the goatedbackendloop": act on my own leans for open page items, and give every what's-next a Recommended option and a deadline · scope: all projects · stated 2026-11-28
- Accuracy and efficiency are both hard goals; anything trading one for the other is flagged, not implemented · scope: all projects · stated 2026-11-11
- Chase general accuracy, not one molecule's: rank work by its average effect on the held-out set; a single-molecule deep-dive only to explain a change in that average · scope: all projects · stated 2026-12-01
- (Superseded 2026-11-20 by the skill's own rule) "Use AskUserQuestion for choices": questions now go in the message with a 15-minute deadline, so the loop can act when the user is away.

## Workflow lessons
### L-01 · Size multi-agent work to the machine
- Adjustment: run `nproc` before designing a fan-out; on <= 4 CPUs scope each agent narrowly, expect serial rounds, and state the expected wall time up front.
- Evidence: 2026-11-12 · 7 verifiers ran 2 at a time on 4 CPUs, 3.6 h wall. · Status: provisional

### L-02 · A number is not reported until its seed, threads and code hash are
- Adjustment: put seed, thread count and commit next to every measured number; make random draws a function of the seed alone.
- Evidence: 2026-11-13 · FF clouds unreproducible across seeds; OMP 1 vs 4 moved xi 1.1-2.0x. · Status: provisional · Outcomes: +2026-11-16, -2026-11-16

### L-03 · When a check keeps needing new thresholds, measure the thing it predicts
- Adjustment: when a proxy gate needs a second retuning, ask whether the predicted quantity can be measured cheaply, and gate or report on the measurement.
- Evidence: 2026-11-13/16 · three proxy-gate rounds refuted; the bootstrap measured it directly. · Status: provisional

### L-04 · Exercise a change through the path production takes
- Adjustment: for every fix, run before/after through the user's entry point (config -> runner -> engine) as well as the API, in every mode the reproduction covers. For a new mode, write at least one test that builds its input the way the runner does, make the run's output say whether the mode was active, and check that flag on the first real run before measuring. When scanning where a rule fires, scan every geometry production applies it at (each start, each refresh) with real inputs.
- Evidence: 2026-11-16 · API 200/200 vs CLI 14/40 usable refits; 2026-12-18 · T-153's weighting passed 15 unit tests and was off in the first real fit (the pipeline folds the sigma into another field; the run's "correlated False" showed it); T-152's crossing scan missed aziridine's nudged starts. (Merged L-23, 2026-12-18.)
- Status: validated · Outcomes: +2026-11-17, +2026-11-21 (T-22), +2026-12-18 (T-153), -2026-12-18 (T-158: not applied at first; every "spread" test built the engine directly, and on the optimizer path a placeholder correction made it "total" -- the verifier caught it before any result)

### L-05 · Before fixing to a reference, change one thing at a time
- Adjustment: rerun a "not converged" or "wrong" check changing one thing at a time (same object, start, model) before changing code.
- Evidence: 2026-11-16 · two fixes tuned to a comparator that changed two things; N6 same-object restart 0.0003 vs fresh 97 mA. · Status: provisional · Outcomes: +2026-11-16

### L-06 · Instrument the failure before hypothesising about it
- Adjustment: when a failure surfaces inside a library call, or a patch gives odd numbers, log what that call receives across the failing sequence before theorising.
- Evidence: 2026-11-10 · three guessed causes of a CCSD failure wrong; logging found a 1.23 -> 2.22 A step. · Status: validated · Outcomes: +2026-11-19, +2026-11-20 (T-14)

### L-07 · Classify a tool's findings before quoting its count
- Adjustment: sort a static tool's hits into real / intentional / false positive and quote the real number; say what the tool cannot see.
- Evidence: 2026-11-19 · "79 unused imports" were 7 real. · Status: provisional

### L-08 · A `cd` or variable at the head of a backgrounded chain reaches only its first job
- Adjustment: put the `cd` and variables inside each job's parentheses, or export them on a separate line first.
- Evidence: 2026-11-20 · twice in one session. · Scope: stack: bash · Status: provisional · Outcomes: +2026-11-20

### L-09 · Ending a turn on background work: say what runs, how far, how long
- Adjustment: say what is running, its progress (n of N), an ETA from a measured per-item rate, and that the loop resumes on its own; start a job's remainder in parallel before it meets a time limit; pass the harness timeout explicitly on every background launch (default 30 min).
- Evidence: 2026-11-20 · "why did the loop stop" twice; T-17 launch died at the 30-min default. · Status: provisional · Outcomes: +2026-11-20, -2026-11-20, +2026-11-21, -2026-11-21

### L-10 · Give a verifier an experiment that settles the question, not your reading
- Adjustment: state each claim as an experiment the verifier runs by its own mechanism (its own edit, starts, frames, reference implementation, old-vs-new diff over real fits, edge cases from the success criteria), and hand it the brief and diff, not my conclusions.
- Evidence: 2026-11-20 · T-11: a forced-sigma rerun found a chi2-rescale switch my reading missed. Since then about 30 tasks (T-12 .. T-153) each had defects found this way, typically a regression my tests missed, a misstatement in prose, or an unrun edge case. · Status: validated

### L-11 · Time the change itself, not an instrumented stand-in
- Adjustment: before quoting a time as a cost, read what the timed code does per call; time exactly the change, alternating with the baseline, two or more runs each, and state the repeats' spread (sequential runs vary 10-20%).
- Evidence: 2026-11-21 · T-19: a verifier's double-computing patch read 7-14%; the change cost 0-4.5%. · Status: provisional · Outcomes: +2026-11-23 (T-69)

### L-12 · Date a change from the full history, not a shallow clone
- Adjustment: before dating a change or naming its cause from history, check `.git/shallow`; if the commit is grafted, read the remote history.
- Evidence: 2026-11-21 · T-21 named a grafted root commit; the real change was a day earlier. · Status: provisional

### L-13 · Quote the shipped configuration's figures, counted by script
- Adjustment: compute every figure in prose by script from the data files, for the configuration the reader will run; name the population it covers, and keep its yardstick with it (config, leg, reference, run and file); a noise band comes from the runs being compared; never sum rounded values; the conclusion must not outrun the figures; have results prose fact-checked against the data. (Absorbed project L-18, 2026-12-18.)
- Evidence: 2026-11-22 · T-31/T-32 mixed populations, counted by eye (4 wrong claims in one paragraph). · Status: provisional · Outcomes: -2026-11-22 (T-33), -2026-12-02 (T-114), +2026-12-03 (T-124)

### L-14 · In a cloud session, keep tracked work alive while untracked jobs run
- Adjustment: when untracked long jobs run and the turn ends, keep a run_in_background waiter on their exact output files (timeout set) and re-arm it before its limit; if a waiter cannot be re-armed, run the job itself as a tracked task resuming from its on-disk cache.
- Evidence: 2026-11-26 · T-79 and T-84: containers reclaimed with nothing tracked, killing 2 h and 15 h runs. · Status: validated · Outcomes: +2026-11-26 (T-82), +2026-12-17 (T-144/T-145), -2026-12-03 (T-129: a glob matched old logs)

### L-15 · Before running variants in parallel, check what they compute in common
- Adjustment: list which inputs each variant changes; point the rest at one shared cache, and set OMP_NUM_THREADS so threads x runs <= cores.
- Evidence: 2026-11-26 · T-82: three B3LYP variants each spent 2 h on the same 36 Hessians. · Status: provisional

### L-16 · Give a worktree agent its base commit
- Adjustment: in a worktree agent's brief, state the base sha and have it run `git switch -c <name> <sha>` and confirm `git log -1` before editing.
- Evidence: 2026-11-27 · T-85: worktrees started 530 commits behind. · Status: provisional

### L-17 · Before building a refinement, measure whether the default path reaches it
- Adjustment: for a backlog item that refines a rare path, first measure how often the shipped default reaches it and what it moves; build only for a reachable effect above noise, else close the item with the numbers.
- Evidence: 2026-11-28 · T-94, T-97, T-98 each closed by one script in minutes. · Status: validated · Outcomes: +2026-12-02 (T-115), +2026-12-17 (T-147), +2026-12-18 (T-148)

### L-18 · A search summary is a lead, not a fact
- Adjustment: read a number in its source before it enters a record, config or message; extract a PDF the fetch tool cannot read locally, in its own directory.
- Evidence: 2026-11-28 · T-96: a summary's HNCO source was about HNCS. · Status: provisional

### L-19 · Measure the noise floor before setting a tolerance
- Adjustment: measure the quantity on the real inputs it will see (all cached cases, cheapest first) and set the tolerance against that spread, or reuse the tolerance the code already reads the property with.
- Evidence: 2026-12-17 · T-146's 0.01 A check misfired on B3LYP ketene (0.015 A); four cached minima sat at 0.013-0.015. · Status: provisional · Outcomes: +2026-12-18 (T-155: the weighted-plateau tolerance checked on a real trace; 1%, 0.3%, 0.1% all stop within 0.3% of final)

### L-20 · Work out what a suspected artefact does in the reported coordinates before measuring it
- Adjustment: write down what the term contributes in the output's coordinates and what it cancels; measure only what that leaves open.
- Evidence: 2026-12-17 · T-147: the tilt is linear in bond lengths, so no curvature in internal widths; 16 runs then confirmed <= 2.7%. · Status: provisional

### L-21 · Ask the verifier to mutation-test the new tests
- Adjustment: in every verify brief for new code, ask for a mutation pass (one mutation per new branch, wiring call and constant) and close each survivor with a test before calling the task done.
- Evidence: 2026-12-18 · T-149: 10 of 33 mutants survived, mostly config -> runner wiring. · Status: provisional · Outcomes: +2026-12-18 (T-152: 6 of 26 survived; one pointed at a real symmetric-top defect), +2026-12-18 (T-153: 9 of 40 survived; 6 recreated survivors killed), +2026-12-18 (T-155: 9 of 27 survived and a real crash found; all closed with tests), +2026-12-18 (T-158: found a defect that made the option a no-op on its shipping path; 12 of 34 survived, all non-equivalent ones closed)

### L-22 · Check a harness's claim to reproduce a model against that model's own function
- Adjustment: when a harness claims to reproduce a function's model, compare its matrix with that function's output on one case before the batch, name each arm by what it computes, and retire or guard the harness once the arm lands in the engine (else it applies twice).
- Evidence: 2026-12-18 · T-151's "engine model" weights were a tighter model (widths 2.4-4.1x narrower); T-153's harness rerun at HEAD whitened already-whitened rows. · Status: provisional · Outcomes: +2026-12-18 (T-153: molecule-by-molecule equivalence exposed the nudge defect), +2026-12-18 (T-155: engine = harness on four molecules before trusting the round)

### L-24 · Write the decision rule down before the held-out results arrive
- Adjustment: when a measurement decides a default, record the pass/fail rule (metric, comparison arm, honesty bounds, cost limit) in current.md and commit it before the first result lands (the commit time is the timestamp; don't write a clock time from memory), then apply it as written.
- Evidence: 2026-12-18 · T-155: rule fixed at 12:58 UTC, results 14:41-15:45; the choice between two error models on the held-out set was made by the rule, not by reading which molecules moved. +2026-12-18 T-156: the out-of-sample rule (commit 16:08:58, first output 16:10:43) failed at both levels and the revert followed from it; a guessed "16:20" in the note was caught by the commit time. +2026-12-18 T-158: the rule (commit 18:07:44) failed narrowly at both levels (HF max|z| 3.01; B3LYP mean +8% from water alone) despite -29% at HF; the option stayed opt-in as written. +2026-12-24 T-159: rule (05cfd18) passed; the default went to the user as written, not taken. · Status: validated (helped in T-155, T-156, T-158, T-159)

### L-25 · Test a watch on a known match before trusting its silence
- Adjustment: when a background watch reports finished jobs, check once that its pattern matches an existing file of the same kind (print the count of matches at start) before reading its silence as "still running".
- Evidence: 2026-12-24 · T-159: the run watch globbed run_b3lyp_*_<molecule>.txt while the logs were run_b3lyp_<molecule>_<mode>.txt; thiophene finished unseen for a while, caught from the cache listing. · Status: provisional · Outcomes: none yet

## Retired
- L-23 (test a new mode through the production path; runs say whether it was on): merged into L-04, 2026-12-18.

## Changelog
- 2026-11-12 .. 2026-11-21: L-01 .. L-12 added from Quantize T-01 .. T-24; L-06 moved here from the project's lessons.
- 2026-11-20: consolidated 127 -> ~75 lines.
- 2026-11-22 .. 2026-11-28: L-13 .. L-18 added; stated preferences added (act on my leans; the loop ends only when the user says so).
- 2026-12-17 .. 2026-12-18: L-19 .. L-23 added.
- 2026-12-18: consolidated 205 -> ~120 lines (T-154): outcome lists compressed to dates and task ids; L-23 merged into L-04; validated L-04, L-06, L-10, L-14, L-17 (helped on two or more dates); L-11's misfiled outcomes moved to L-10; the AskUserQuestion preference marked superseded by the skill's in-message questions; project lessons renumbered L-Pnn so the two files' ids no longer collide.
- 2026-12-18: L-24 added (T-155); outcomes added to L-19, L-21, L-22.
- 2026-12-18: L-24 adjustment tightened (commit the rule; the commit time is the timestamp) after T-156.
- 2026-12-18: L-24 validated (T-155, T-156, T-158); outcomes added to L-04 (-), L-21 (+).
- 2026-12-24: L-25 added (T-159); L-24 outcome +T-159.
