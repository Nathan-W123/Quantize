# goatedbackendloop learning reference
Sessions: 1 · Last consolidated: 2026-12-29

## Stated preferences
- Keep the loop running until the user says stop. Never mark "Done for now" Recommended, and never let a deadline end the loop; when little is left, recommend the most useful real work or a measurement · scope: all projects · stated 2026-11-11, restated 2026-11-28 ("Why do you keep stopping the loop", after Q-185)
- "Whatever u lean on do it stop breaking the goatedbackendloop": act on my own leans for open page items, and give every what's-next a Recommended option and a deadline · scope: all projects · stated 2026-11-28
- Accuracy and efficiency are both hard goals; anything trading one for the other is flagged, not implemented · scope: all projects · stated 2026-11-11
- Chase general accuracy, not one molecule's: rank work by its average effect on the held-out set; a single-molecule deep-dive only to explain a change in that average · scope: all projects · stated 2026-12-01
- (Superseded 2026-11-20 by the skill's own rule) "Use AskUserQuestion for choices": questions now go in the message with a 15-minute deadline, so the loop can act when the user is away.

## Workflow lessons
### L-01 · Size parallel work to the machine, and share what the variants compute in common
- Adjustment: run `nproc` before designing a fan-out; on <= 4 CPUs scope each agent narrowly, expect serial rounds, and state the expected wall time up front. Before running variants in parallel, list which inputs each changes, point the rest at one shared cache, and set OMP_NUM_THREADS so threads x runs <= cores.
- Evidence: 2026-11-12 · 7 verifiers ran 2 at a time on 4 CPUs, 3.6 h wall; 2026-11-26 T-82: three B3LYP variants each spent 2 h on the same 36 Hessians (merged L-15). · Status: provisional · Outcomes: +T-231 (one quantum cache per molecule shared by three arms: arm C replayed arm B in minutes)

### L-02 · A number is not reported until its seed, threads and code hash are
- Adjustment: put seed, thread count and commit next to every measured number; make random draws a function of the seed alone.
- Evidence: 2026-11-13 · FF clouds unreproducible across seeds; OMP 1 vs 4 moved xi 1.1-2.0x. · Status: provisional · Outcomes: +2026-11-16, -2026-11-16

### L-04 · Exercise a change through the path production takes
- Adjustment: for every fix, run before/after through the user's entry point (config -> runner -> engine) as well as the API, in every mode the reproduction covers. For a new mode, write at least one test that builds its input the way the runner does, make the run's output say whether the mode was active, and check that flag on the first real run before measuring. When scanning where a rule fires, scan every geometry production applies it at (each start, each refresh) with real inputs.
- Evidence: 2026-11-16 · API 200/200 vs CLI 14/40 usable refits; T-153's weighting passed 15 unit tests and was off in the first real fit; T-158's "spread" tests all built the engine directly (merged L-23). · Status: validated · Outcomes: +T-22, +T-153, -T-158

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
- Adjustment: put the `cd` and variables inside each job's parentheses, or write the jobs to a script file and run that.
- Evidence: 2026-11-20 · twice in one session. · Scope: stack: bash · Status: provisional · Outcomes: +11-20, -12-23 (T-159: a cache check's later jobs ran in the wrong directory)

### L-09 · Ending a turn on background work: say what runs, how far, how long
- Adjustment: say what is running, its progress (n of N), an ETA from a measured per-item rate, and that the loop resumes on its own; start a job's remainder in parallel before it meets a time limit; pass the harness timeout explicitly on every background launch (default 30 min). Project a run's cost from fresh-run times, not from cached replays.
- Evidence: 2026-11-20 · "why did the loop stop" twice; T-17 launch died at the 30-min default. · Status: provisional · Outcomes: +11-20, -11-20, +11-21, -11-21, -T-231 (a 5 h estimate from cached replays; fresh fits took ~13 h for the held-out ten)

### L-10 · Give a verifier an experiment that settles the question, not your reading
- Adjustment: state each claim as an experiment the verifier runs by its own mechanism (its own edit, starts, frames, reference implementation, old-vs-new diff over real fits, edge cases from the success criteria), and hand it the brief and diff, not my conclusions.
- Evidence: 2026-11-20 · T-11: a forced-sigma rerun found a chi2-rescale switch my reading missed; about 30 tasks since (T-12 .. T-153) each had defects found this way. · Status: validated

### L-11 · Time the change itself, not an instrumented stand-in
- Adjustment: before quoting a time as a cost, read what the timed code does per call; time exactly the change, alternating with the baseline, two or more runs each, and state the repeats' spread (sequential runs vary 10-20%).
- Evidence: 2026-11-21 · T-19: a verifier's double-computing patch read 7-14%; the change cost 0-4.5%. · Status: provisional · Outcomes: +T-69

### L-12 · Date a change from the full history, not a shallow clone
- Adjustment: before dating a change or naming its cause from history, check `.git/shallow`; if the commit is grafted, read the remote history.
- Evidence: 2026-11-21 · T-21 named a grafted root commit; the real change was a day earlier. · Status: provisional

### L-13 · Quote the shipped configuration's figures, counted by script
- Adjustment: compute every figure in prose by script from the data files, for the configuration the reader will run; name the population it covers, and keep its yardstick with it (config, leg, reference, run and file); a noise band comes from the runs being compared; never sum rounded values; the conclusion must not outrun the figures; have results prose fact-checked against the data; never quote a baseline from memory.
- Evidence: 2026-11-22 · T-31/T-32 mixed populations, counted by eye (4 wrong claims in one paragraph). · Status: provisional · Outcomes: -T-33, -T-114, +T-124, -T-162 (thiophene's baselines quoted from memory, wrong)

### L-14 · In a cloud session, keep tracked work alive while untracked jobs run
- Adjustment: when untracked long jobs run and the turn ends, keep a waiter or Monitor on their exact output files and re-arm it before its limit; at start, have it print how many existing files of the same kind its pattern matches and how many live processes it sees, so a wrong pattern shows before its silence is read as "still running"; never end a monitor pipe in a buffering filter (`cut`); if a waiter cannot be re-armed, run the job as a tracked task resuming from its on-disk cache. Bank each job's work to disk so it survives a reclaim.
- Evidence: 2026-11-26 · T-79 and T-84: containers reclaimed with nothing tracked, killing 2 h and 15 h runs (merged L-25). · Status: validated · Outcomes: +T-82, +T-144/T-145, -T-129 (glob matched old logs), -T-159 (glob matched nothing), -T-160 (wrong process name), -T-231 (a pipe ending in `cut` buffered two 30-min watches into silence), +T-231 (2-hourly count-based waits over ~13 h, no event lost)

### L-17 · Before building or measuring a refinement, check that the default path reaches it
- Adjustment: for a backlog item that refines a rare path, first measure how often the shipped default reaches it and what it moves; build only for a reachable effect above noise, else close the item with the numbers. Before offering "refit X with the new term on", open the code that builds X and list its inputs; if the term cannot reach them, drop the option (merged L-27). Before a long benchmark arm, check in minutes that the change can reach the measured quantity (e.g. does a new width exceed the floor it is combined with?).
- Evidence: 2026-11-28 · T-94, T-97, T-98 each closed by one script in minutes; 2026-12-25 Q-267's recommended refit read only geometries, so was a no-op (D-355). · Status: validated · Outcomes: +T-115, +T-147, +T-148, -T-231 (an arm ran ~12 h before a minutes-long size check, t231/bobsize2.py, showed the 0.1% floor exceeds the BOB width on every row, so the arm equalled another)

### L-18 · A search summary is a lead, not a fact
- Adjustment: read a number in its source before it enters a record, config or message; extract a PDF the fetch tool cannot read locally, in its own directory.
- Evidence: 2026-11-28 · T-96: a summary's HNCO source was about HNCS. · Status: validated · Outcomes: +T-160, -T-184 (a pre-registered rule said two molecules had no deuterated rows; both had them), +T-185

### L-19 · Measure the noise floor before setting a tolerance
- Adjustment: before relying on exact repeats (a cache keyed on exact inputs, a bit-identity control), check the hit rate on a one-case pilot. Measure the quantity on the real inputs it will see (all cached cases, cheapest first) and set the tolerance against that spread, or reuse the tolerance the code already reads the property with. Where a feature's benefit depends on a gate, count how often it passes on the real inputs at the production threshold, with the rule's own function, before building. When a proxy gate needs a second retuning, measure the quantity it predicts and gate on that (merged L-03).
- Evidence: 2026-12-17 · T-146's 0.01 A check misfired on B3LYP ketene (0.015 A); four cached minima sat at 0.013-0.015. · Status: provisional · Outcomes: +T-155, -T-181 (a 1e-5 A gate never measured on minima symmetric only to 1e-5 .. 8e-5 A), +T-182, -T-203 (reach counted with a proxy filter, not the rule), +T-231 (the water control set the bar before any result), -T-237 (planned a sweep's cost on an exact-input cache although T-231's own control showed runs differ by 8.9e-10: a one-molecule pilot's hit rate, read first, would have shown it)

### L-20 · Work out what a suspected artefact does in the reported coordinates before measuring it
- Adjustment: write down what the term contributes in the output's coordinates and what it cancels; measure only what that leaves open. Before stating what a defect causes, trace every reader of the faulty value and check one.
- Evidence: 2026-12-17 · T-147: the tilt is linear in bond lengths, so no curvature in internal widths; 16 runs then confirmed <= 2.7%. · Status: provisional · Outcomes: -T-204 (a defect's impact stated from co-occurrence; the fix changed no answer)

### L-21 · Ask the verifier to mutation-test the new tests
- Adjustment: in every verify brief for new code, ask for a mutation pass (one mutation per new branch, wiring call and constant) and close each non-equivalent survivor with a test before calling the task done. Brief it with a commit hash (not HEAD), the open questions, an old-vs-new grid where the change has a parameter space, a caller search for shared helpers, and a request to list every reader of a changed value. Assert the reported fields of a changed path, not only its answer; compare each field with its source, not with another field; when a change skips cases, test the case it must keep; re-verify a redesign, not only a patch; run the broad suite before the verifier; run the tests on unmutated code first; a mutant must compile and must change what the code does (a no-op 'survives' for free), and a kill must be a failed assertion, not a setup error; before reading a survivor, check the run selected the new tests (a -k filter can leave them out); read a passing suite's warning count against the last run's; re-run every sweep after each round of fixes. When one function now serves both sides of an agreement (validate and run), an agreement test cannot see a bug inside it: pin expected outcomes, or compare with the old commit's outputs.
- Evidence: 2026-12-18 · T-149: 10 of 33 mutants survived (config -> runner wiring); since then a real defect or test gap in each of about 31 verified tasks (T-152 .. T-232; T-232: 4 defects and 12 of 52 survivors, 5 of them inside the shared check; T-233: 4 defects (one confirmed end to end: threads not keyed) and 16 of 72; T-234 (inline): 3 real survivors of 14, and 2 false ones from a -k filter that left the new test out; typically 2-13 real survivors of 11-45; e.g. T-215: re-running T-214's sweep on the shipped code found 446 crashes its fix-of-the-fix added; T-230: a misspelled opt-in read as true; T-236: no defects, 4 real survivors of 25, the paths the fits never took). · Status: validated

### L-22 · Check a harness's claim to reproduce a model against that model's own function
- Adjustment: when a harness claims to reproduce a function's model, compare its matrix with that function's output on one case before the batch, name each arm by what it computes, and retire or guard the harness once the arm lands in the engine (else it applies twice). Split an error into parts only with an assertion that they sum to it, and check each part, and each yardstick, against the source's own printed numbers (run log, units). To re-run a stored arm, take each run's settings (input files, engine tree) from its own stored output, not from one launcher.
- Evidence: 2026-12-18 · T-151's "engine model" weights were a tighter model (widths 2.4-4.1x narrower); T-153's harness rerun at HEAD whitened already-whitened rows. · Status: provisional · Outcomes: + in 11 tasks (T-153 .. T-231; e.g. T-217 a unit slip caught by a printed ratio, T-230 the opt-in equal to the patch bit for bit, T-231 the default arm equal to the stored fits to 1e-4 mA), -T-186 (settings from one launcher: three molecules failed at start), +/-T-202 (a yardstick read without checking the run log's units)

### L-24 · Write the decision rule down before the held-out results arrive
- Adjustment: when a measurement decides a default, record the pass/fail rule (metric, comparison arm, honesty bounds, cost limit) and commit it before the first result (the commit time is the timestamp; never a clock time from memory), then apply it as written. Check each clause can fail at the sample size; list the outcome cases, including several parts passing and each criterion failing alone; an exact-match clause on threaded code needs an old-vs-old control. Readings found after the verdict are labelled extra and do not change it.
- Evidence: 2026-12-18 · T-155: rule fixed at 12:58 UTC, results from 14:41; the rule, not reading which molecules moved, chose between two error models. · Status: validated · Outcomes: + in 29 tasks (T-155 .. T-231), each applied as written, near misses not bent; clause defects found in T-178, T-180/T-181, T-202 (full list: git history before 2026-12-25)

### L-26 · A known answer from another code is one only if it uses the same method
- Adjustment: before holding new code to another implementation's numbers, check that implementation's defaults (gauge, basis, approximations) match; when building on a library's primitives, pin each one's sign and scale against an independent evaluation (a numerical grid, a finite difference) before assembling anything on top.
- Evidence: 2026-12-25 · T-173: a common-origin g-tensor held to London-orbital values failed for that reason alone (D-342); after grid quadrature pinned 13 integrals' conventions, the London-orbital code reproduced all five recorded values at the first attempt (D-343). · Status: provisional · Outcomes: +T-173

### L-28 · Gate a narrowing fix on its cause, not its symptom
- Adjustment: when a fix acts only in the cases a check flags, make the check test the mechanism the fix is for (here: the counts agree once the suspected leak is removed), and list the honest ways the symptom can arise before shipping; each needs a test that the fix leaves it alone.
- Evidence: 2026-12-27 · T-201: gated on "isotopologues keep different mode counts", the rule also fired on a mass shift across the cutoff and on a linear/bent split; re-gated on the leak, both kept their old treatment. · Status: provisional · Outcomes: none yet

### L-29 · Check a backlog candidate's history before offering it as Recommended
- Adjustment: before marking an option Recommended, grep decisions.md (and the commit log) for its name and read why it was parked; offer it only if that reason no longer holds.
- Evidence: 2026-12-28 · T-226: Q-318 recommended pyridazine from a "second tier" backlog line; D-226 and D-366 had already ruled it out, so the auto-picked task stopped in minutes (D-462). · Status: provisional · Outcomes: +T-228, +T-231 (Q-325 did not recommend the ldiff opt-in: its history says the user's call), +T-232, +T-235 (B15: related to T-60/T-61, not ruled out)

### L-30 · When a convergence check refuses most cases, test the objective along the check's own step
- Adjustment: before loosening a check or blaming the optimiser, evaluate the objective along the step the check implies (here the posterior's Newton step): if it falls and the check then passes, the optimiser stopped short; then split the leftover gradient into its terms and test the step's fixed point against the constrained one. Evidence: 2026-12-29 · T-235: 16 of 16 pyridine refits refused; the posterior step lowered the objective and left <= 0.018 widths; the split showed a spectral pull along symmetry-broken directions the symmetrised step cannot follow (D-479). · provisional

## Retired
- L-23 (test a new mode through the production path): merged into L-04, 2026-12-18.
- L-25 (test a watch on a known match before trusting its silence): merged into L-14, 2026-12-24.
- L-03 (measure what a proxy check predicts): merged into L-19, 2026-12-26.
- L-27 (check what a calibration reads before recommending a refit): merged into L-17, 2026-12-26.
- L-15 (share what parallel variants compute in common): merged into L-01, 2026-12-29.

## Changelog
- 2026-11-12 .. 2026-11-28: L-01 .. L-18 added (T-01 .. T-96); consolidated 127 -> ~75.
- 2026-12-17 .. 2026-12-27: L-19 .. L-28 added; consolidated four times (T-154, T-185, T-204; L-25 into L-14, L-03 into L-19, L-27 into L-17).
- 2026-12-29 (T-231, D-470): outcomes through T-231; consolidated: L-15 into L-01, outcome tails of L-14/L-21/L-22/L-24 compressed, the T-231 reach check moved from L-20 to L-17 (where it belongs), cost-from-fresh-runs added to L-09.
- 2026-12-29 (T-232): L-21 adjustment gains the shared-function rule (pin outcomes when one function serves both sides of an agreement test).
- 2026-12-29 (T-233): L-21 adjustment: a mutant must change behaviour (a no-op mutant counted as a survivor).
- 2026-12-29 (T-234): L-21 adjustment: check a mutation run selected the new tests before reading a survivor (two false survivors from a -k filter).
- 2026-12-29 (T-235): L-30 added (test the objective along a refusing check's own step).
