# goatedbackendloop learning reference
Sessions: 1 · Last consolidated: 2026-12-24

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
- Evidence: 2026-11-16 · API 200/200 vs CLI 14/40 usable refits; T-153's weighting passed 15 unit tests and was off in the first real fit; T-158's "spread" tests all built the engine directly, and on the optimizer path a placeholder made it "total" (caught by the verifier). (Merged L-23.)
- Status: validated · Outcomes: +11-17, +11-21 (T-22), +12-18 (T-153), -12-18 (T-158)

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
- Evidence: 2026-11-20 · twice in one session. · Scope: stack: bash · Status: provisional · Outcomes: +11-20, -12-23 (T-159: a cache check's second and third jobs ran in the wrong directory; rerun as a script)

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
- Evidence: 2026-11-22 · T-31/T-32 mixed populations, counted by eye (4 wrong claims in one paragraph). · Status: provisional · Outcomes: -2026-11-22 (T-33), -2026-12-02 (T-114), +2026-12-03 (T-124), -2026-12-24 (T-162: quoted thiophene's B3LYP baselines from memory as 1.41/0.88 mA; the scoring file says 1.97/1.51; corrected the next message)

### L-14 · In a cloud session, keep tracked work alive while untracked jobs run
- Adjustment: when untracked long jobs run and the turn ends, keep a waiter or Monitor on their exact output files and re-arm it before its limit; at start, have it print how many existing files of the same kind its pattern matches, so a wrong pattern shows before its silence is read as "still running"; if a waiter cannot be re-armed, run the job as a tracked task resuming from its on-disk cache. A pause or an idle session lets the container be reclaimed: bank each job's work to disk so it survives.
- Evidence: 2026-11-26 · T-79 and T-84: containers reclaimed with nothing tracked, killing 2 h and 15 h runs. · Status: validated · Outcomes: +11-26 (T-82), +12-17 (T-144/T-145), -12-03 (T-129: a glob matched old logs), -12-24 (T-159: a watch's glob matched nothing and thiophene finished unseen; the runs survived a restart and a reclaim only once their calls were banked). (Merged L-25, 2026-12-24.), -12-24 (T-160: a liveness test matched the wrong process name and ended a watch at once; print the liveness count at start too)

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
- Evidence: 2026-11-28 · T-96: a summary's HNCO source was about HNCS. · Status: validated (two sessions) · Outcomes: +12-24 (T-160: reading Fig. 6 myself before adding its three values), -2026-12-26 (T-184: a pre-registered rule said two molecules had no deuterated rows; both had them; caught by the script's own count)

### L-19 · Measure the noise floor before setting a tolerance
- Adjustment: measure the quantity on the real inputs it will see (all cached cases, cheapest first) and set the tolerance against that spread, or reuse the tolerance the code already reads the property with. Where a feature's benefit depends on a gate, count how often it passes on the real inputs at the production threshold before building.
- Evidence: 2026-12-17 · T-146's 0.01 A check misfired on B3LYP ketene (0.015 A); four cached minima sat at 0.013-0.015. · Status: provisional · Outcomes: +2026-12-18 (T-155: the weighted-plateau tolerance checked on a real trace; 1%, 0.3%, 0.1% all stop within 0.3% of final), -2026-12-26 (T-181: the 1e-5 A symmetry gate was never measured on the reference geometries, symmetric only to 1e-5 .. 8e-5 A; the estimate counted at the finder's 1e-3 A, and symmetry skipped 0 of 27 minus steps), +2026-12-26 (T-182: the floor measured first set the bar, and it caught a 0.00218 mA change at 0.00211)

### L-20 · Work out what a suspected artefact does in the reported coordinates before measuring it
- Adjustment: write down what the term contributes in the output's coordinates and what it cancels; measure only what that leaves open.
- Evidence: 2026-12-17 · T-147: the tilt is linear in bond lengths, so no curvature in internal widths; 16 runs then confirmed <= 2.7%. · Status: provisional

### L-21 · Ask the verifier to mutation-test the new tests
- Adjustment: in every verify brief for new code, ask for a mutation pass (one mutation per new branch, wiring call and constant) and close each survivor with a test before calling the task done.
- Evidence: 2026-12-18 · T-149: 10 of 33 mutants survived, mostly config -> runner wiring. · Status: provisional · Outcomes: +T-152 (a real symmetric-top defect), +T-153, +T-155 (a real crash), +T-158 (the option was a no-op on its shipping path); survivors 6-12 of 26-40 each time, all non-equivalent ones closed, +T-160 (7 of 7 mutations of the new entries caught), +T-161 (an independent re-check reproduced the level-difference numbers and caught an overstated sentence), +T-163 (independent re-read of oxazole: 0 wrong across 90 constants, 30 sites, 16 structure values; mutants of the new test: 3 of 3 real ones caught), +T-173 (27 mutations; caught 23; the one real survivor, unweighted principal axes, exposed a test gap that every symmetric test molecule hid; brief it on allowed references: it downloaded an outside package unasked), +T-174 (30 mutations: found a silent wrong answer, built-in VV10, and a sign only the slow test could see; told 'no downloads', it downloaded nothing), +T-181 (13 of 28 survived, all three transform-convention mutants among them: every test molecule used mirror operations, where M = M^T; a chiral C4 case and a direct H(Mg) = M H M^T check closed them, 26 of 31 then died), +T-182 (34 mutants, 8 survived, 3 behavioural, each closed and seen to fail; a mutant of my own was a syntax error that failed 5 unrelated tests and proved nothing: check a fix against the file before it instead)

### L-22 · Check a harness's claim to reproduce a model against that model's own function
- Adjustment: when a harness claims to reproduce a function's model, compare its matrix with that function's output on one case before the batch, name each arm by what it computes, and retire or guard the harness once the arm lands in the engine (else it applies twice).
- Evidence: 2026-12-18 · T-151's "engine model" weights were a tighter model (widths 2.4-4.1x narrower); T-153's harness rerun at HEAD whitened already-whitened rows. · Status: provisional · Outcomes: +T-153 (equivalence exposed the nudge defect), +T-155, +T-159 (the cached harness matched out6 in every field, fresh, replayed and killed-and-resumed, before relaunch)

### L-24 · Write the decision rule down before the held-out results arrive
- Adjustment: when a measurement decides a default, record the pass/fail rule (metric, comparison arm, honesty bounds, cost limit) in current.md and commit it before the first result lands (the commit time is the timestamp; don't write a clock time from memory), then apply it as written. Check that each clause can fail at the sample size (T-178: with two molecules "all but at most one better" passed on 1 of 2; T-179's strict-majority clause could fail at n = 3, and was met 2 of 3; and list the outcome cases, including more than one part passing and each criterion failing alone: T-180's rule covered one or none, and two passed together; T-181's named only E failing, and V failed alone). An exact-match clause on threaded numerical code needs an old-vs-old control (T-181: a threaded B3LYP fit differs from itself at 1e-13 Eh).
- Evidence: 2026-12-18 · T-155: rule fixed at 12:58 UTC, results from 14:41; the choice between two error models was made by the rule, not by reading which molecules moved. A guessed "16:20" in T-156's note was caught by the commit time. · Status: validated · Outcomes: + in 23 tasks, T-155 .. T-182: the rule held in 7 (T-155, T-159, T-162, T-164, T-174, T-178, T-179) and failed in 15 (T-181: speed V; T-182: one bond error 3% past its bar), each applied as written, and T-180's diagnostic rule gave a trade; the clauses that mattered were the no-|z|>3 bound (ozone at T-166/T-167, four C-H bonds at T-168 under a pooled z rms of 1.13) and an accuracy bar beside a width gain (T-165); near misses (T-160 -8% at a 10% bar; T-182 0.00218 at a 0.00211 bar, reverted) were not bent. Full list: this file's git history before 2026-12-25 (second pass).

### L-26 · A known answer from another code is one only if it uses the same method
- Adjustment: before holding new code to another implementation's numbers, check that implementation's defaults (gauge, basis, approximations) match; when building on a library's primitives, pin each one's sign and scale against an independent evaluation (a numerical grid, a finite difference) before assembling anything on top.
- Evidence: 2026-12-25 · T-173: a common-origin g-tensor was held to pyscf-properties values that use London orbitals and failed for that reason alone (D-342); after grid quadrature pinned 13 integrals' conventions, the London-orbital code passed translation invariance and reproduced all five recorded values at the first attempt (D-343). · Status: provisional · Outcomes: +T-173 (the verifier's 27 mutations found no physics error)

### L-27 · Before recommending a recalibration, check what the calibration reads
- Adjustment: before offering "refit X with the new term on" as an option, open the code that builds X and list its inputs; if the new term cannot reach them, drop the option.
- Evidence: 2026-12-25 · Q-267 recommended refitting the bond-class offsets with the electronic correction on; they are theory minus reference geometry only, so the refit was a no-op (D-355); it was found four commands after the deadline auto-picked it. · Status: provisional · Outcomes: none yet

## Retired
- L-23 (test a new mode through the production path; runs say whether it was on): merged into L-04, 2026-12-18.
- L-25 (test a watch on a known match before trusting its silence): merged into L-14, 2026-12-24.

## Changelog
- 2026-12-25 (second pass): L-24's outcome list compressed to counts; project lessons 85 -> 78 (L-P51 -> L-P03); graph 216 -> 127 (T-144..T-165 folded into their components).
- 2026-12-25: project lessons consolidated (100 -> 82 lines; four merges, L-P57-59 compressed); graph edges repointed to the merged ids.
- 2026-11-12 .. 2026-11-28: L-01 .. L-18 added (Quantize T-01 .. T-96); stated preferences added; consolidated 127 -> ~75 lines (11-20).
- 2026-12-17 .. 2026-12-18: L-19 .. L-24 added; consolidated 205 -> ~120 lines (T-154: outcomes compressed, L-23 into L-04, five lessons validated, project lessons renumbered L-Pnn); L-24 tightened (T-156) and validated (T-158).
- 2026-12-26: T-181 outcomes added to L-19 (a miss; adjustment widened to gates), L-21, L-24 (each criterion failing alone; exact match needs a control); no new lesson.
- 2026-12-26: T-184 outcome added to L-18 (-).
- 2026-12-26: T-182 outcomes added to L-19 (+), L-21 (+, a mutant must compile), L-24 (+, near miss not bent); no new lesson.
- 2026-12-24: consolidated 121 -> ~105 lines: L-25 (T-159) merged into L-14; outcome lists compressed; outcomes added to L-08 (-), L-14 (-), L-22 (+), L-24 (+).
