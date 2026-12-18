# goatedbackendloop learning reference
Sessions: 0 · Last consolidated: 2026-11-20
## Stated preferences
- (2026-12-01, user) Chase general accuracy, not molecule-specific accuracy: rank work by its average effect on the held-out validation set; a single-molecule deep-dive only to explain a change in that average. ("why are we chasing molecule specific accuracy, shouldn't we be chasing general accuracy improvements?")
- 2026-11-28: "Whatever u lean on do it stop breaking the goatedbackendloop" -- act on my own leans for page items (the user's approval in advance), and never end a what's-next without a Recommended option and a deadline, so the loop keeps running.
- Accuracy and efficiency are both hard goals; anything trading one for the other is flagged, not implemented · scope: all projects · stated 2026-11-11
- Use AskUserQuestion for choices; keep the loop running until told to stop · scope: all projects · stated 2026-11-11
- 2026-11-28: "Why do you keep stopping the loop" -- I had recommended "Done for now" at Q-185 and the deadline took it, ending the loop. Never mark "Done for now" Recommended, and never let a deadline end the loop; only the user ends it. When little is left, recommend the most useful real work (or a measurement) instead.

## Workflow lessons
### L-01 · Size multi-agent workflows to the machine
- Observation: 7 parallel verifiers ran 2 at a time on a 4-CPU container; 3.6 h wall, user asked why.
- Evidence: 2026-11-12 · wf_e5e2e0fe-c99, nproc=4, cap = CPUs-2 = 2.
- Adjustment: run `nproc` before designing a fan-out; on <=4 CPUs scope each agent narrowly and expect serial rounds; state the expected wall time up front.
- Scope: workflow · Status: provisional

### L-02 · A number is not reported until its seed, threads and code hash are
- Observation: quoted FF clouds (seeds 11, 23) could not be reproduced at seed 7, and rto draws differed across BLAS thread counts at one seed.
- Evidence: 2026-11-13 · wf_3a613cec-119 F2; OMP 1 vs 4 moved xi by 1.1-2.0x its size.
- Adjustment: put seed, thread count and commit hash next to every measured number; make random draws a function of the seed alone.
- Scope: workflow · Status: provisional
- Outcomes: +2026-11-16 (rounds 3-6 reproduced the numbers) -2026-11-16 (one CLI ratio without its seed)

### L-03 · When a check keeps needing new thresholds, measure the thing it predicts
- Observation: three rounds retuned a proxy gate for "does the split posterior describe the split estimator"; each refused good cases and passed bad ones; the bootstrap measures it directly.
- Evidence: 2026-11-13/16 · fa9a145, 33f8d01, 867e925 refuted; 55c7472 let the bootstrap run and flag.
- Adjustment: when a proxy gate needs a second retuning, ask whether the predicted quantity can be measured cheaply, and gate or report on the measurement.
- Scope: workflow · Status: provisional

### L-04 · Measure fixes through the user's entry point, with every mode a script covers
- Observation: API checks on analytic water looked clean; the CLI config path showed 14/40 usable refits.
- Evidence: 2026-11-13/16 · 55c7472 (API 200/200 vs CLI 14/40); e927d67 (unit test green, CLI start still wrong).
- Adjustment: for every fix, run a before/after through the CLI on a real config as well as the API, and every mode the reproduction script covers.
- Scope: workflow · Status: provisional · Outcomes: +2026-11-17 (round 10: 19 findings reproduced through the CLI first) +2026-11-21 (T-22: through the CLI the verifier found a multistart selection bug and a thread-count non-determinism the direct-optimizer measurement could not see)

### L-05 · Before fixing to a reference, check what the reference changes
- Observation: two "not converged" verdicts came from comparisons that changed more than one thing (another start; a fresh optimizer, i.e. a fresh Hessian).
- Evidence: 2026-11-16 · round 8 (two fixes tuned to the wrong reference); N6 (same-object restart <= 0.0003 mA vs fresh 97 mA).
- Adjustment: rerun the check changing one thing at a time (same object / start / model) before changing code.
- Scope: workflow · Status: provisional · Outcomes: +2026-11-16 (N6: one run named the cause)

### L-06 · Instrument the failure before hypothesising about it
- Observation: three guessed causes of a CCSD non-convergence were wrong; logging the call's inputs found an unbounded first step (1.23 -> 2.22 A).
- Evidence: 2026-11-10 · Quantize (was project lesson L-P05).
- Adjustment: when a failure surfaces inside a library call, or a runtime patch gives odd numbers, log what that call receives across the failing sequence before theorising.
- Scope: workflow · Status: provisional · Outcomes: +2026-11-19 (a patched prior: the fit read a rigid-projected Hessian, found in one probe) +2026-11-20 (T-14: a guessed Coriolis cause was wrong; logging each alpha term at the three slope points named the harmonic term in one run)

### L-07 · Classify a tool's findings before quoting its count
- Observation: pyflakes' "79 unused imports" was 67 registrations + 9 re-exports; 7 were real.
- Evidence: 2026-11-19 · Quantize dead-code audit.
- Adjustment: sort a static tool's hits into real / intentional / false positive and quote the real number; say what the tool cannot see.
- Scope: workflow · Status: provisional

### L-08 · A `cd` or variable at the head of a backgrounded chain reaches only its first job
- Observation: `cd X && (A) & (B) & wait` ran B in the wrong directory / with SP empty.
- Evidence: 2026-11-20 · twice in one session.
- Adjustment: put the `cd` and variables inside each job's parentheses, or export them on a separate line first.
- Scope: stack: bash · Status: provisional · Outcomes: +2026-11-20 (T-13: per-job `export` in a loop; both halves ran)

### L-09 · Ending a turn on background work: say what runs, how far, how long
- Observation: the user twice asked why the loop had stopped while a benchmark ran in the background.
- Evidence: 2026-11-20 · "why did the loop stop" (Quantize T-07).
- Adjustment: when a turn ends to wait on background work, say what is running, its progress (n of N), an ETA from a measured per-item rate (not a guess), and that the loop resumes on its own; if a job will meet a time limit, start its remainder in parallel rather than wait for the timeout; pass the harness's own timeout explicitly on every background launch (its default is 30 min, whatever the inner `timeout` says).
- Scope: workflow · Status: provisional · Outcomes: +2026-11-20 (T-10, T-13: no "why did it stop" since) -2026-11-20 (T-15: a guessed 15-20 min ETA missed by hours -- projected modes moved every cubic displacement off the cache) +2026-11-21 (T-15: remainder started in a parallel worktree before a 2 h timeout; no rows lost) -2026-11-21 (T-17: a launch without an explicit timeout died at the 30-min default with 1 of 18 rows; resumed from the disk cache)

### L-10 · Give a verifier an experiment that settles the question, not your reading
- Observation: asked to force sigma_x and reproduce, a verifier found a chi2-rescale switch my reading had put down to the width itself.
- Evidence: 2026-11-20 · Quantize T-11 (t11/verify/fine_hf.json).
- Adjustment: state the claim as an experiment the verifier can run (hold X fixed, vary Y, reproduce the rows, by a different mechanism than yours), not as a conclusion to review.
- Scope: workflow · Status: provisional · Outcomes: +2026-11-20 (T-12: "move the threshold to 3 and 5" gave the flip point and the floor) +2026-11-20 (T-13: a source edit instead of my monkeypatch reproduced every row bit for bit and showed the 5.93 best-of needs six rows, not the four I named) +2026-11-20 (T-14: told to make its own edit, the verifier's fix disagreed with my prototype on one row and exposed my prototype's bug) +2026-11-21 (T-15, three verifiers: own projector refuted my gradient-proportional prediction and found the 23.2-28.6 recipe range; own Hessians, frames and grids confirmed the fix but refuted my mechanism; own code on the JSON found 5 misleading statements my figure script could not) +2026-11-21 (T-17: the grid verifier found two things I had not asked -- projection alone worse than none on ozone, theory geometries not tight minima; the fact-checker found two wrong figures) +2026-11-21 (T-18: the fact-checker found 3 wrong figures and the leg / reference / margin gaps my figure script could not) +2026-11-21 (T-19: the CLI verifier found the gradient the answer uses is run_hessian's, not the run_gradient my brief named; the fact-checker found the cost artefact) +2026-11-21 (T-21: the fact-checker found the non-stationary split cells, the shallow-clone date and the reversed derived-data claim) +2026-11-21 (T-23/T-24: measuring what a bug changes, not only that it exists, turned a fix into a note; the fact-checker found the user-facing warning text the change missed) +2026-11-22 (T-29: loading the old module beside the new and diffing 42 fits found the one ordering difference my tests had missed) +2026-11-22 (T-30: own shifted starts and single-threaded pyscf refuted my bit-identical claim, which held only from the fixture's exact minimum; the change was reverted) +2026-11-22 (T-31: end-to-end CLI diff old vs new and own internal-coordinate code confirmed the figure; it also found a wrong median in my docstring and a stale sentence in the fallback note) +2026-11-22 (T-38: own rotated/translated starts and 45 old/new fit pairs confirmed the fix; reading every stacked row family found the conformer mixture the projection breaks, and an unrelated 57.3x unit error in the internal prior) +2026-11-22 (T-41: confirmed the default bit-identical and the figures; found three consumer defects, a near-degenerate case and wrong notes, and a figure from an unreproducible run) +2026-11-22 (T-45: four commits; one held outright, three had 8 defects between them -- covalent priors on intermolecular contacts (dimer 1.95 -> 1.46 A), fallback history and quantum weight, two warning gaps, two wrong descriptions) +2026-11-22 (T-49: 58d159a held; 9c1ad3c had a false stall on internal fits at their own fixed point, a Hessian-floor artefact behind its largest figures, a false stall with a prior target, a wrong README default and 6 uncaught mutations) +2026-11-23 (T-50: the rebuilt check's record held in 10 modes, but its null-space comparison cut its two sides by different rules and its 'last step accepted -> None' rule hid two benchmark stalls) +2026-11-23 (T-53: the figures held; my off-mode wording named a cause I had not measured, wrong in 10 of 11 cases) +2026-11-23 (T-65: rerunning the prototype with the correction added exactly as described found that mine had entered before the Hessian floor, overstating its internal-mode gains, and five overstated figures on a published page) +2026-11-27 (T-85: an edge-case criterion I wrote but had not run -- a stretched start with a target -- found the one real defect, bonds found at the target in internal mode) +2026-11-28 (T-89: a jitter scan and an unrefreshed-ranking run found a symmetry regression and a rule applied outside its measured domain) +2026-11-28 (T-91: a far start and a forced saddle in a directly built optimizer found an unchecked boxed minimiser and an untested branch; a mutation showed the new tests missed it) +2026-11-28 (T-99: running the default on five molecules found a false warning printed on every run, null/typo values silently running the old scheme, two config keys whose meaning changed, and a guard test that passed on the old code) +2026-11-28 (T-102: every permutation of four isotopologues under 16 settings confirmed the rule; it found a one-shot-iterator regression my change introduced, a pre-existing masses: None crash, and an assert of mine that could never fail) +2026-11-28 (T-105: old/new runs on water and HNCO confirmed no number moved; edge runs -- one start, sigma 250, monkeypatched labels -- found five false statements in my new summary text) +2026-11-29 (T-111: an independent SI implementation and non-planar molecules confirmed the physics; displaced geometries found a first-order rotation leak the fix introduced, and a mutant showed my planar-only tests could not see a bc/ac error) +2026-12-17 (T-144: round one found 7 defects incl. a symmetry projector that never applied; round two, on my fix, found a 0.3 mA frame bias it introduced and a two-cycling refinement, each with a minimal reproduction) +2026-12-18 (T-149: independent MP2 minima, a C1 molecule and a forced failure found the untilted fallback, an uncaught SCF error and silent analytic 'MP2'; mutation testing found 10 test gaps)

### L-11 · Time the change itself, not an instrumented stand-in
- Observation: a verifier's monkeypatch computed both variants per call "for the record"; I quoted its wall times as the change's cost.
- Evidence: 2026-11-21 · T-19: 7-14% reported; re-timed with exactly the change, 0% (formyl fluoride) and 4.5% (fluoroethane, repeats 4%). The wrong figure had already reached a gate question.
- Adjustment: before quoting a time as a cost, read what the timed code does per call; time the exact change with nothing recording inside the loop, alternating with the baseline, at least two runs each, and state the repeats' spread beside it.
- Scope: workflow · Status: provisional · Outcomes: -
- Outcomes: +2026-11-23 (T-69: bit-identical fits varied 10-20% between sequential runs, so a cost under that is noise) +2026-11-26 (T-83, T-84: verifiers handed the success criteria and their own experiments found 1 and 3 real defects, each with a repro) +2026-12-02 (T-119: the verifier scaled each real pucker down until the flag went off and found it caught them only at 0.84-0.99 of their size)

### L-12 · Date a change from the full history, not a shallow clone
- Observation: `git log --follow` in a shallow clone showed a default flipping at a grafted root commit; the real change was a day earlier on GitHub.
- Evidence: 2026-11-21 · T-21: README and a commit message said 7216d87 (in .git/shallow); the fact-checker found 6f43c5a, and the wrong date had supplied a false cause.
- Adjustment: before dating a change or naming its cause from history, check `.git/shallow`; when the commit found is listed there, read the history from the remote (the GitHub tools) instead.
- Scope: workflow · Status: provisional · Outcomes: -

### L-13 · Quote the shipped configuration's figures, counted by script
- Observation: two tasks in a row, summary prose mixed populations: a bonds-only median quoted for bonds and angles (T-31); ranges taken across the shipped and an experimental variant, and "6 of 18" counted by eye for 7 (T-32).
- Evidence: 2026-11-22 · both caught only by the independent fact-check (T-31 verifier; T-32 fc32: 4 wrong, 6 imprecise claims in one README paragraph).
- Adjustment: before writing a figure into prose, compute it by script from the data files, for the configuration the reader will run, and name the population it covers (which fits, which coordinates, weight or sigma).
- Scope: workflow · Status: provisional · Outcomes: -2026-11-22 (T-33: figures were computed by script, but the conclusion still outran them twice; the fact-checker caught it -- the lesson covers numbers, not the claim they are used for) -2026-12-02 (T-114: I summed rounded per-molecule values for a mean and published 7.31/3.93/2.64 where the files give 7.30/3.92/2.63; caught by recomputing from summary114.json before the wrap-up) +2026-12-03 (T-124: I wrote '33 molecules' and '47' on the decision page from memory; counting by script gave 35 and 49, corrected within minutes)

### L-14 · In a cloud session, keep a tracked wait running while untracked jobs run
- Observation: long jobs started with nohup survive between turns only while the session counts as active; with nothing harness-tracked running, an idle wait on a question let the container be reclaimed and restarted, stopping a 2-hour B3LYP run and a study mid-way.
- Evidence: 2026-11-26 · T-79: uptime 2 min at 05:16 after a 15-minute question wait with no tracked task; earlier multi-hour waits with a run_in_background until-loop survived.
- Adjustment: whenever untracked long jobs are running and the turn ends, have a run_in_background until-loop (harness timeout set) watching them, and re-arm it before it times out; keep expensive results in an on-disk cache so a restart costs only the job in flight.
- Scope: general (cloud sessions)
- Status: provisional
- Outcomes: +2026-11-26 (T-82: re-armed until-loops kept five detached runs alive for ~9 h across six 2 h limits) -2026-11-26 (T-84: a waiter hit its limit with a harness note not to restart it; I scheduled an hourly send_later instead and ended the turn with nothing tracked; the container was reclaimed within minutes -- last cache write 16:39, uptime 0 at 17:37 -- and the 15 h validation run died mid-thiophene. Revision: when a waiter cannot be restarted, make the job itself tracked -- run it with run_in_background and a timeout under the limit, resuming from its on-disk cache across launches) +2026-11-26 (revised form, T-84 follow-up: the relaunched validation run as a tracked task finished thiophene in 87 min from its cache; the follow-up runs were tracked too) -2026-12-03 (T-129: a waiter's glob matched an earlier task's finished logs and fired at once; name the exact files a waiter watches) +2026-12-17 (T-144/T-145: waiters on exact result files and log 'rc=' counts, re-armed at each 2 h limit, kept seven detached runs alive for ~10 h)

### L-15 · Before running variants in parallel, check what they compute in common
- Observation: three B3LYP variant runs (different prior widths) spent 2 h each on the same 36 Hessians: the correction tables sit at geometries the variant does not change, and each run had its own cache. They also ran with no thread limit, 16 runnable threads on 4 cores.
- Evidence: 2026-11-26 · T-82: caches 357-358 files, all shared between v0, v2 and iw; after pausing two and sharing the cache, the paused ones finished in about 4 min.
- Adjustment: before launching parallel variants of an expensive run, list which inputs the variant changes; point the rest at one shared cache (or run one variant first and the rest after), and set OMP_NUM_THREADS so threads x runs <= cores.
- Scope: workflow · Status: provisional

### L-16 · Give a worktree agent its base commit
- Observation: subagents launched with worktree isolation started from the default branch, 530 commits behind the working branch; one reset its own branch, one was refused the reset and made a new branch from the right commit. Both cost time and could have built on the wrong code.
- Evidence: 2026-11-27 · T-85: both build agents reported the mismatch before editing (bases ede242a vs 9bf5f25).
- Adjustment: in a worktree agent's brief, state the exact base sha and tell it to run `git switch -c <name> <sha>` first and confirm `git log -1` matches before editing.
- Scope: workflow (cloud sessions with a non-default working branch) · Status: provisional

### L-17 · Before building a refinement, measure whether the default path reaches it
- Observation: three backlog refinements turned out not to need code once their exposure was measured. N47's alpha step is never reached: since D-182 the theory minima of linear molecules sit within 7.3e-5 A of the axis. N46's projector drift moved no answer, and the fix slowed fits 2.6x. N51 found the widths honest.
- Evidence: 2026-11-28 · Quantize T-94, T-97, T-98 (scratchpad t94/, t97/, t98/). Each took one script and minutes, against a build-plus-verify cycle.
- Adjustment: for a backlog item that refines a rare path, first measure how often the shipped default reaches it and what it moves. Build only when the measurement shows a reachable effect bigger than noise; otherwise close the item with the numbers.
- Scope: workflow · Status: provisional · Outcomes: + 2026-12-02 (T-115: measuring on the shipped path reversed the prior screen's verdict before anything was built); + 2026-12-17 (T-147: measured before building a curvature-preserving tilt; the measurement showed none is needed); + 2026-12-18 (T-148: measured MP2 targets through the shipped default before proposing any key)

### L-18 · A search summary is a lead, not a fact; read the source before using it
- Observation: a web search summary named arXiv 1607.03799 as giving HNCO's r_e^SE with uncertainties. The extracted PDF is about HNCS. An earlier summary also conflated formaldehyde (H2C18O) constants with water's.
- Evidence: 2026-11-28 · Quantize T-96 (scratchpad t96/dl_arxiv), T-95.
- Adjustment: before a number from a search result enters a record, a config or a message, read it in the source itself. For a PDF the fetch tool cannot read, extract the saved copy locally with pdftotext into its own directory.
- Scope: workflow · Status: provisional · Outcomes:

### L-19 · Measure the noise floor before setting a tolerance
- Observation: T-146 set a 0.01 A check on "is this minimum in start 1's point group" from one old comment ("~2e-4 A from the minimum"); the first noisier real minimum (B3LYP ketene, 0.015 A off C2v) misfired and silently skipped the change on the affected row. A 1-second scan of the cached minima showed four at 0.013-0.015 A.
- Evidence: 2026-12-17 · B3LYP ketene run on 585e135 reported applied False; fixed in a45f024 (the engine's own detection tolerance) and re-measured.
- Adjustment: before fixing a numerical tolerance, measure the quantity on the real inputs it will see (all cached cases, cheapest first) and set it against that spread, or reuse the tolerance the code already reads the same property with.
- Scope: workflow
- Status: provisional
- Outcomes:

### L-20 · Work out what a suspected artefact does in the reported coordinates before measuring it
- Observation: N75 framed the bond tilt's Cartesian Hessian term (-tau K) as softening the prior. The independent check showed in a few lines that the tilt is linear in bond lengths: no curvature in the internal coordinates the widths are reported in, and its Cartesian term only cancels the real surface's gradient term at the tilted minimum. Sixteen runs (about 1.5 h on four CPUs) then confirmed the widths move <= 2.7%.
- Evidence: 2026-12-17 · T-147 verify (c); t147/out.
- Adjustment: before measuring a suspected artefact, write down what the term contributes in the coordinates the output is reported in, and what it cancels; measure only what that leaves open, and say which question the measurement answers.
- Scope: workflow · Status: provisional · Outcomes:

### L-21 · Ask the verifier to mutation-test the new tests
- Observation: tests written beside a feature check what the author thought of; the wiring between layers (config -> runner -> shared setup) is what they most often miss, because each layer's unit test passes on its own.
- Evidence: 2026-12-18 · Quantize T-149: 10 of 33 mutations survived (main not passing the key to run_multistart, run_multistart not passing it on, run_from_config, symmetry projector, Hessian seed, BFGS update, summary, report); added tests killed 37/37. Earlier: T-49 (6 uncaught mutations), T-91, T-111 (a mutant my planar-only tests could not see).
- Adjustment: in every verify brief for new code, ask for a mutation pass over the new tests (one mutation per new branch, wiring call and constant), and close each survivor with a test before calling the task done.
- Scope: workflow
- Status: provisional
- Outcomes: +2026-12-18 T-152: 6 of 26 mutants survived (0.5 factor, guard, map direction, call-site order, multi-species print); new tests killed 16/16; the guard survivor pointed at a real defect (symmetric tops).; +2026-12-18 T-153: 9 of 40 survived (Q, rho, the sanitize and engine whitelists, an uncorrected row's gap); recreated 6/6 killed by new tests, new follow-up code 12/12.

### L-22 · Check a harness's claim to reproduce a model against that model's own function
- Observation: T-151's harness said its weights were "the engine's own error model"; they were not (diagonal sigma_eff^2 against the engine's sigma_meas^2 + S R S), and the widths it reported described a different, tighter model.
- Evidence: 2026-12-18 · the independent verifier rebuilt the engine's constant_error_covariance offline and found widths 2.4-4.1x wider at the same answer; a second arm then measured the engine's model (3.20 -> 2.93 mA, against 2.53 for the harness's).
- Adjustment: when a harness claims to reproduce a function's model, compare its matrix numerically with that function's output on one case before running the batch, and name each arm by what it actually computes.
- Scope: workflow
- Status: provisional
- Outcomes: +2026-12-18 T-153: the engine was compared with the T-151 harness molecule by molecule before its numbers were claimed (1e-8 A on four), which exposed the T-152 nudge defect on aziridine.

### L-23 · Test a new mode through the path production takes, and make runs say whether it was on
- Observation: T-153's correlated weighting passed 15 unit tests and then did nothing in the first real fit: the unit tests set the correction's sigma on a field the production pipeline never fills (it folds that sigma into another field), so the mode's trigger was never true. The run's own report ("correlated False") showed it at once.
- Evidence: 2026-12-18 · Quantize T-153: formaldehyde "on" equalled "off" to 0 A; fixed by marking corrected rows where the pipeline applies corrections, plus a test that builds the input the way the runner does.
- Evidence: 2026-12-18 · Quantize T-152 (found in T-153): a scan for axis crossings used invented corrections between the theory minimum and the reference geometry; production also assigns at nudged starts, where aziridine's ND crossed and moved its answer 0.27 mA. The equivalence runs (engine vs harness) exposed it.
- Adjustment: for a new mode, write at least one test that builds its input through the same entry point production uses (config -> runner -> engine), and have the run's output state whether the mode was active; check that flag on the first real run before measuring anything. When scanning for where a rule fires, scan every geometry production applies it at (each start, each refresh), with the real inputs, not a stand-in pair.
- Scope: workflow
- Status: provisional
- Outcomes:

## Retired

## Changelog
- 2026-11-12 created; L-01 added.
- 2026-11-13 L-02 added (reproducible numbers).
- 2026-11-16 L-03 and L-04 added; L-02 outcome +.
- 2026-11-17 L-06 moved here from the project's lessons; lessons.md consolidated 219 -> ~110 lines; L-04 outcome +.
- 2026-11-20 L-09 outcome +; project L-P04 extended (hand-built stand-ins for a library function's output).
- 2026-11-20 L-10 added (verifiers get experiments, not readings).
- 2026-11-20 L-10 outcome + (T-13).
- 2026-11-20 L-06, L-10 outcomes + (T-14); project L-P04 extended (sentinel encodings).
- 2026-11-20 consolidated: learnings.md 127 -> ~75 lines (observations and evidence compressed, no lesson dropped); lessons.md 161 -> ~80 (L-08 into L-07, validated lessons compressed); L-08 outcome + (T-13).
- 2026-11-21 L-09 revised (measured-rate ETA, parallel remainder before a limit); L-10 outcome + (T-15); project L-21 added, L-P04 / L-09 / L-18 extended.
- 2026-11-21 project L-P02 validated (T-16: a library-version cause found by running on both interpreters); L-09 (project) outcome +.
- 2026-11-21 L-09 revised (explicit harness timeout on background launches); L-10 outcome + (T-17); project L-09 / L-17 / L-18 / L-21 outcomes.
- 2026-11-21 L-10 outcome + (T-18); project L-09 / L-18 outcomes -, L-17 +.
- 2026-11-21 L-11 added (time the change itself); L-10 outcome + (T-19); project L-18 outcome -.
- 2026-11-21 project L-12 / L-15 outcomes + (T-20).
- 2026-11-21 L-12 added (shallow-clone history); L-10 outcome + (T-21); project L-22 added.
- 2026-11-21 L-04 outcome + (T-22).
- 2026-11-21 L-10 outcome + (T-24); project L-18 outcome -.
- 2026-11-26 L-14 added (tracked wait during untracked jobs; container restart in T-79).
- 2026-11-26 L-15 added (shared inputs across parallel variants); L-14 outcome + (T-82).
- 2026-11-26 L-10 outcome + (T-83, T-84).
- 2026-11-26 L-14 outcome - and revised (make the job itself tracked when a waiter cannot be re-armed).
- 2026-11-26 L-14 outcome + (revised form); L-15 moved out of Retired, where it had been filed by mistake.
- 2026-11-27 L-16 added (worktree agents' base commit); L-10 outcome + (T-85).
- 2026-11-28 stated preference added (act on my leans; always a Recommended what's-next); L-10 outcome + (T-89).
- 2026-11-28 L-10 outcome + (T-91).
- 2026-11-28 L-17 (measure a refinement's reach before building) and L-18 (search summaries are leads) added. The stated preference to always give a Recommended option and a deadline held through Q-178..Q-185 (eight auto-picks; the loop never stalled); one default change (page item 18) stayed gated, as D-184 promised.
- 2026-11-28 stated preference added: the loop ends only when the user says so; "Done for now" is never the Recommended option (correction after Q-185).
- 2026-12-02 L-13 outcome - (T-114, means from rounded values).
- 2026-12-02 L-17 outcome + (T-115); project L-38 added.
- 2026-12-02 project L-37 extended (uncertainty confidence levels) and L-38 outcome + (T-116).
- 2026-12-02 project L-39 added (T-117: check a side effect against the reference before removing it).
- 2026-12-02 project L-29 extended and outcome - (T-118: averaged scores and pair spreads miss an out-of-plane pucker).
- 2026-12-02 L-10 outcome + (T-119).
- 2026-12-03 project L-38 outcome + (T-121).
- 2026-12-17 L-14 outcome + (T-145); project L-50 added (contended run times).
- 2026-12-17 · added L-19 (measure the noise floor before setting a tolerance; T-146).
- 2026-12-17 · added L-20 (what a term does in the reported coordinates, before measuring it; T-147); L-17 outcome +.
- 2026-12-18 · added L-21 (mutation-test the new tests; T-149); L-10 outcome +.
- 2026-12-18: L-22 added (T-151: a harness misdescribed the model it used; the verifier caught it).
- 2026-12-18 · L-21 outcome + (T-152).
