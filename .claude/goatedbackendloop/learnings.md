# goatedbackendloop learning reference
Sessions: 1 · Last consolidated: 2026-12-26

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
- Adjustment: for a backlog item that refines a rare path, first measure how often the shipped default reaches it and what it moves; build only for a reachable effect above noise, else close the item with the numbers. Before offering "refit X with the new term on", open the code that builds X and list its inputs; if the term cannot reach them, drop the option (merged L-27).
- Evidence: 2026-11-28 · T-94, T-97, T-98 each closed by one script in minutes; 2026-12-25 Q-267's recommended refit read only geometries, so was a no-op (D-355). · Status: validated · Outcomes: +T-115, +T-147, +T-148

### L-18 · A search summary is a lead, not a fact
- Adjustment: read a number in its source before it enters a record, config or message; extract a PDF the fetch tool cannot read locally, in its own directory.
- Evidence: 2026-11-28 · T-96: a summary's HNCO source was about HNCS. · Status: validated (two sessions) · Outcomes: +12-24 (T-160: reading Fig. 6 myself before adding its three values), -T-184 (a pre-registered rule said two molecules had no deuterated rows; both had them), +T-185 (a claim written into a backlog row checked before commit and narrowed)

### L-19 · Measure the noise floor before setting a tolerance
- Adjustment: measure the quantity on the real inputs it will see (all cached cases, cheapest first) and set the tolerance against that spread, or reuse the tolerance the code already reads the property with. Where a feature's benefit depends on a gate, count how often it passes on the real inputs at the production threshold before building. When a proxy gate needs a second retuning, measure the quantity it predicts and gate on that (merged L-03: 2026-11-13/16, three proxy rounds refuted, a bootstrap measured it).
- Evidence: 2026-12-17 · T-146's 0.01 A check misfired on B3LYP ketene (0.015 A); four cached minima sat at 0.013-0.015. · Status: provisional · Outcomes: +T-155 (plateau tolerance checked on a real trace), -T-181 (a 1e-5 A symmetry gate never measured on minima symmetric only to 1e-5 .. 8e-5 A: it skipped 0 of 27), +T-182 (the measured floor caught a 0.00218 mA change at a 0.00211 bar), -T-203 (I counted a new stop rule's reach with a proxy filter, |g_n| > 1e-4, not the rule itself: it missed two suite runs where an unwrapped 2 pi step made the rule fire; count with the rule's own function on its own inputs)

### L-20 · Work out what a suspected artefact does in the reported coordinates before measuring it
- Adjustment: write down what the term contributes in the output's coordinates and what it cancels; measure only what that leaves open.
- Evidence: 2026-12-17 · T-147: the tilt is linear in bond lengths, so no curvature in internal widths; 16 runs then confirmed <= 2.7%. · Status: provisional

### L-21 · Ask the verifier to mutation-test the new tests
- Adjustment: in every verify brief for new code, ask for a mutation pass (one mutation per new branch, wiring call and constant) and close each survivor with a test before calling the task done.
- Evidence: 2026-12-18 · T-149: 10 of 33 mutants survived, mostly config -> runner wiring. · Status: provisional · Outcomes: + in 23 tasks, T-152 .. T-202: each found a real defect or test gap (a symmetric-top defect, a crash, an option that was a no-op on its shipping path, a silent wrong answer, a convention every mirror-symmetric test molecule hid; T-191: 3 of 12 survived because readers silently drop a wrong-size vector, so only a direct length-and-value check on the written state catches them; T-192: 1 of 14, an alternate spelling of the same setting; T-193: a second caller I never grepped for, found by the verifier's caller search, plus 4 wiring/order mutants. Before calling a shared helper fixed, grep every caller of it; T-194: a 380-run sweep across seeds and bases showed the fix holds beyond the one seed I tried, and 4 survivors in branches I had not tested directly; T-195: 4 survivors where the tests checked the answer but not what the result reported about it. Assert the reported fields of a changed path, not only its answer; T-196: 0 survivors, but the verifier found a failure path the change opened (a later probe raising after a saddle); T-197: 6 survivors in the CLI wiring (which optimizer the widths read, order against the Hessian refresh, kwargs carried); my broad suite caught a pickling break the targeted tests missed: run it before the verifier; T-198: the verifier found a design flaw, a curvature test on one term (the quantum surface) where the fit is stationary only on the sum, so test a stationary-point property on the objective the fit minimises; the re-verify of the redesign found a missed case and 10 survivors: re-verify a redesign, not only a patch; T-199: a filter added to drop false readings (kinks) also dropped a true one the old code caught (ClF3 e'): when a change skips cases, test the case it must keep, not only the ones it drops; T-200: 1 of 22 survived, equivalent; the verifier settled two open questions with direct checks (an exact-energy scan showed a second basin; more refresh passes showed a stall's cause), so brief a verifier with the open questions, not only the criteria; T-201: 12 of 31 survived, settings the recompute must carry, all closed with tests; T-202, a measurement: an independent re-implementation found the wrong start in 8 of 21 and a factor-2 yardstick; T-203: a 384-config old-vs-new grid found a wrong radius on the fallback path and a clause applied to a step type that has no such cap; the re-verify found 2 survivors where a test compared two fields with each other but neither with the source); survivors typically 6-13 of 26-40, all non-equivalent ones closed. Brief it on allowed references ("no downloads"); a mutant must compile (T-182: a syntax-error mutant failed 5 unrelated tests and proved nothing).

### L-22 · Check a harness's claim to reproduce a model against that model's own function
- Adjustment: when a harness claims to reproduce a function's model, compare its matrix with that function's output on one case before the batch, name each arm by what it computes, and retire or guard the harness once the arm lands in the engine (else it applies twice). Split an error into parts only with an assertion that they sum to it, and check each part against the source's own printed numbers. To re-run a stored arm, take each run's settings (input files, engine tree) from its own stored output, not from one launcher.
- Evidence: 2026-12-18 · T-151's "engine model" weights were a tighter model (widths 2.4-4.1x narrower); T-153's harness rerun at HEAD whitened already-whitened rows. · Status: provisional · Outcomes: +T-153 (equivalence exposed the nudge defect), +T-155, +T-159 (cached harness matched in every field before relaunch), +T-185 (obs - delta against the source's B0 exposed a default BOB term and a missing electronic term inside "the reference's residual"), -T-186 (re-running a stored arm from one launcher missed per-molecule settings the stored outputs recorded: three molecules failed at start; take each run's settings from its own output), +T-187 (settings taken from the stored outputs and a row-by-row water check against both stored arms: all 21 started and finished), +T-188 (a sum identity on the stored rows, targets = B0 + each computed part, turned a code reading into a checked null: no other shift), +T-189 (rebuilding the shipped table first and feeding it through the patch reproduced the stored run exactly before any leave-one-out run; checking membership in the table, not trusting the name "pool", cut the scope from nine to four), +/-T-202 (the rebuild reproduced the engine's tables exactly, but the yardstick was read without checking it against the run log's delta and sigma_eff, which show sigma belongs to alpha/2; and starts were told apart by object id, which Python reuses)

### L-24 · Write the decision rule down before the held-out results arrive
- Adjustment: when a measurement decides a default, record the pass/fail rule (metric, comparison arm, honesty bounds, cost limit) and commit it before the first result (the commit time is the timestamp; never a clock time from memory), then apply it as written. Check each clause can fail at the sample size; list the outcome cases, including several parts passing and each criterion failing alone; an exact-match clause on threaded code needs an old-vs-old control. Readings found after the verdict are labelled extra and do not change it.
- Evidence: 2026-12-18 · T-155: rule fixed at 12:58 UTC, results from 14:41; the rule, not reading which molecules moved, chose between two error models. · Status: validated · Outcomes: + in 28 tasks, T-155 .. T-190: held in 9, failed in 17, one trade, one finding (T-189 F, a baseline correction); each applied as written; the clauses that mattered were the no-|z|>3 bound and an accuracy bar beside a width gain; near misses (T-160 -8% at 10%; T-182 0.00218 at 0.00211; T-190 ring C-C sign 0.62 at 0.8, C-H 0.39 at 0.5) not bent. Clause defects found: T-178 (passable on 1 of 2), T-180/T-181 (outcome cases missing), T-202 (a yardstick in the wrong units: the table's sigma is the correction's, alpha/2; corrected reading labelled; and a point defined as "the last quantum point" before a capture showed which point that is). Full list: git history before 2026-12-25.

### L-26 · A known answer from another code is one only if it uses the same method
- Adjustment: before holding new code to another implementation's numbers, check that implementation's defaults (gauge, basis, approximations) match; when building on a library's primitives, pin each one's sign and scale against an independent evaluation (a numerical grid, a finite difference) before assembling anything on top.
- Evidence: 2026-12-25 · T-173: a common-origin g-tensor was held to pyscf-properties values that use London orbitals and failed for that reason alone (D-342); after grid quadrature pinned 13 integrals' conventions, the London-orbital code passed translation invariance and reproduced all five recorded values at the first attempt (D-343). · Status: provisional · Outcomes: +T-173 (the verifier's 27 mutations found no physics error)

### L-28 · Gate a narrowing fix on its cause, not its symptom
- Adjustment: when a fix acts only in the cases a check flags, make the check test the mechanism the fix is for (here: the counts agree once the suspected leak is removed), and list the honest ways the symptom can arise before shipping; each needs a test that the fix leaves it alone.
- Evidence: 2026-12-27 · T-201: gated on "isotopologues keep different mode counts", the rule also fired on a mass shift across the cutoff at a stationary point and on a linear/bent split, and blamed the leak; re-gated on the leak, both kept their old treatment. · Status: provisional · Outcomes: none yet

## Retired
- L-23 (test a new mode through the production path; runs say whether it was on): merged into L-04, 2026-12-18.
- L-25 (test a watch on a known match before trusting its silence): merged into L-14, 2026-12-24.
- L-03 (measure what a proxy check predicts): merged into L-19, 2026-12-26.
- L-27 (check what a calibration reads before recommending a refit): merged into L-17, 2026-12-26.

## Changelog
- 2026-11-12 .. 2026-11-28: L-01 .. L-18 added (T-01 .. T-96); consolidated 127 -> ~75 lines (11-20).
- 2026-12-17 .. 2026-12-18: L-19 .. L-24 added; consolidated 205 -> ~120 (T-154); L-24 validated (T-158).
- 2026-12-24 .. 2026-12-25: consolidated 121 -> ~105 (L-25 into L-14); project lessons 100 -> 78; graph 216 -> 127; L-26, L-27 added.
- 2026-12-26: T-181 .. T-184 outcomes added (L-18, L-19, L-21, L-24); no new lesson.
- 2026-12-26 (T-186): outcomes on L-22 (-), L-24 (+).
- 2026-12-27 (T-201): L-28 added; L-21 outcome.
- 2026-12-27 (T-202): outcomes on L-21, L-22, L-24; no new lesson.
- 2026-12-27 (T-203): outcomes on L-19 (-), L-21; no new lesson.
- 2026-12-26 (T-185): consolidated 125 -> ~105: L-03 into L-19, L-27 into L-17; L-21 and L-24 outcome lists compressed; T-185 outcomes on L-18, L-22, L-24; no new lesson.
