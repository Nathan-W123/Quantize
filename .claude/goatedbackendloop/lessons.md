# Project lessons
Last consolidated: 2026-11-20 (161 -> ~80 lines: L-08 merged into L-07;
validated lessons compressed to adjustment + one line of evidence; outcome
lists shortened). Earlier: 2026-11-17 (219 -> ~110). Reasoning before
2026-11-10 lives in the branch's commit messages (this directory was wiped
once by a container swap).

### L-P02 · Cross-check on the CI interpreter before pushing a numerics fix
- Adjustment: for a change touching linear algebra, conditioning or tolerances, run the affected tests under CI's Python before pushing; when a test "passed before, fails now" with no code change, run it on every interpreter and numpy build first, and record the versions beside a measured tolerance.
- Evidence: 2026-11-10 · a nan-asserting fix passed on 3.11, failed on 3.12. +2026-11-21 (T-16: N20's "cause unknown" was numpy 2.4.6 vs 2.5.5 -- T-14's suite ran on 3.11, T-15's on 3.12; found in one run on both). · Scope: project · Status: validated

### L-P03 · Long background runs get reaped; bank the expensive part to disk
- Adjustment: scope a run to one container lifetime, make the expensive intermediate durable (hessian_cache) first, and make the run resumable (saved rows, a part-N log per resume).
- Evidence: 2026-11-10 · the MP2 benchmark died four times; cached Hessians let it resume. +2026-11-20 (T-13: a container restart and a 2 h timeout cost only the row in progress). · Scope: project · Status: validated

### L-P04 · Verify a computed quantity against a value already in the repo
- Adjustment: before adding a derived quantity -- including a hand-built stand-in for a library function's output -- compute it for a case whose answer is in the repo and compare values, shape and multiplicity; no such case is itself a reason for suspicion.
- Evidence: 2026-11-10 · a Costain r_s floor gave 852 mA for ozone against the docstring's 4.1. -2026-11-20 (T-10: candidate offsets one per atom vs measure_offsets' one per bond; a verifier caught it). -2026-11-20 (T-14: a prototype took argmin over moments where "absent" is encoded as inf and zeroed the wrong axis on exactly linear geometries; the verifier's own edit disagreed on one row). -2026-11-20 (T-15: the new projector's own linearity threshold projected out part of a real bend; caught by the stationary-point check before any long run). Extension: before selecting from a library array (argmin / argmax / index), check how it encodes the missing case (inf, 0, NaN); any new rigid / linear treatment goes through rigid_mode_count, never its own threshold. · Scope: project · Status: validated

### L-P06 · A library module with only a script consumer is misplaced
- Adjustment: before committing a module under backend/, list its importers; if none are in backend/, wire it in or move it.
- Evidence: 2026-11-10 · force_field_diagnostics had only the benchmark. · Scope: project · Status: provisional

### L-07 · A finite uncertainty is not a checked uncertainty; two paths must agree
- Adjustment: assert a bound in the quantity's own units (a bond sigma below the bond length), not finiteness; where two paths compute one quantity, make them share the source and assert they agree in scale -- the assertion is the deliverable. (Merged L-08, 2026-11-20.)
- Evidence: 2026-11-10 · sigma 112 A on a 0.958 A bond through a green suite; it showed only once v2 delegated to the method (2871x disagreement). · Scope: project · Status: provisional

### L-09 · Bound tests by a measured scale, never by a round number
- Adjustment: print the quantity and its scale before writing a tolerance; set the bound from the measurement with stated headroom.
- Evidence: 2026-11-10 · atol=1e-18 on a norm-3.1e4 projector. +2026-11-20 (T-15: a bound set by measurement -- water e2e 0.65x -- had measured the defect; when a fix makes such a test fail, check its quantity against an exact reference, here B_e(r_e), before calling either side wrong). +2026-11-21 (T-16: an exact-zero assertion on a re-converged geometry broke under a numpy upgrade; bounded by the measured restart scale, with the defect's own move measured on the other side). -2026-11-21 (T-17: I wrote a new test's bounds and "measured" comments before measuring; two of three failed on first run -- measure, then write the bound). -T-18 (the same slip again in the convergence tests' comments, caught before commit). +T-27 (the rigid-mode test's 1.0 bound passed a leak that widened the bonds 42x; replaced with the measured share 4e-17 and width 2.8e-4 A; F3's own "2 BOM files" was unmeasured -- 57). · Scope: project · Status: validated

### L-11 · A fix in one objective mode can break another
- Adjustment: when a fix touches the step, the certificate or the bootstrap, rerun every reproduction script the verifiers left, on both versions, for every objective mode they cover.
- Evidence: 2026-11-13 · holding the quantum reference fixed joint and broke split (12/12 -> 8/12 usable). · Scope: project · Status: provisional

### L-12 · Check what a "far from the truth" verdict is measured against
- Adjustment: before fixing to a reference, ask what the reference procedure does from the point being judged; if it does not move, the point is valid and the comparator is wrong.
- Evidence: 2026-11-16 · split termini 17-25 widths apart, both stationary; two fixes tuned to the wrong comparator failed. +2026-11-21 (T-20: |defect| > 1 compared every molecule with a planar one; comparing with the config's own structure removed the false positive and kept the catches). · Scope: project · Status: provisional

### L-14 · One value, one reader: validator, builder and CLI share the rule
- Adjustment: when a fix adds a check for a config key, grep every reader and route them through one helper; read provenance from the raw file, never after normalization; read optional numbers with `is not None`, never `or`; test through load_config.
- Evidence: 2026-11-17 · round 10: rng_seed read three ways (7.0 -> 7 / 7 / 42), optimizer keys in two lists. · Scope: project · Status: validated

### L-15 · A green test must be shown to fail, for every branch it claims
- Adjustment: break the guarded property in the code and see the test fail, once per branch its docstring names, with a fixture that exercises it; assert work skipped (call counts), not speed ratios; compare against an inlined old formula, never the function's wrapper; assert the fixture's premise in the test. Mutate how a new function computes, not only whether it runs: each constant, norm, guard and per-mode branch.
- Evidence: 2026-11-17 · round 10 A-4 / A-5 (a residual-only file passing, a sampler compared with itself); +2026-11-19 (a rescale test that widened, not tightened). +2026-11-21 (T-20: each new branch removed in turn failed exactly its own test). +T-27 (leaky physical_basis monkeypatch: the old assertion passed, the new one fails). +T-29 (a removed reset passed its test until the test ran a second run(); every mutation caught after). · Scope: project · Status: validated +T-31 (a surviving mutant showed a guard was dead code; the verifier found the one note branch no assertion covered, the explanation sentence with no figure). +T-36 (three hand-off mutations survived the first tests -- two paths the fixture never took, a Jacobian test too loose on a planar fixture; the target-prior test first ran with the target prior off; each found by mutating and fixed). +2026-11-22 (T-46: a probe, not a test -- model_error.auto looked bit-identical because the fixture already stated a model error; checking that the widths moved exposed it; rerun: 0.20 -> 1.76 mA) -2026-11-22 (T-49: my 4 mutations of split_stall were all caught, but the verifier's 10 left 6 uncaught -- I mutated whether the check runs, not how it computes: its norm, its limit, its guard, its mode branch)

### L-16 · Break an aggregate diagnostic down by row before naming its cause
- Adjustment: before attributing a failed check or ratio to a cause, print it per species and component and check whether the outliers share a property (precision, source, site).
- Evidence: 2026-11-19 · SE100 vinyl fluoride's 0.67% "miss" was five A rows of bad input; the defect probe's 1.66 was the round-number-A species. · Scope: project · Status: provisional

### L-17 · Run a remedy on every molecule it changes before calling it a fix
- Adjustment: list every molecule a change can move and run all of them on every yardstick before reporting a gain; say n when it is small.
- Evidence: 2026-11-20 · per-bond widths: CH2ClF 17.64 -> 2.44 mA, HNCO angle 1.49 -> 16.47 deg. +T-07 (ozone vs r_e, trans H2O2) +T-10 (HNCO moved by a C-Cl member). +T-17 (a per-molecule diagnostic over all nine found the one molecule a Hessian repair moves -- CH2ClF -- before any rerun; base + offsets measured on all nine before adoption). +T-18 (all 12 B3LYP geometries optimised tight before the fix; it moved 4 by 0.15-0.25 mA and 8 by <= 0.01, and every B3LYP row was rerun). · Scope: project · Status: provisional

### L-18 · In results prose, name the row and file each number comes from
- Adjustment: quote each figure with its config, leg (theory / ME / hybrid) and yardstick (best-of / offsets row; vs primary / vs r_e) and its file; when calling a move small, give the largest over every leg, and say against whom a method "wins"; generate before/after pairs from the JSON with a script, derived figures too; have the prose fact-checked against the data.
- Evidence: 2026-11-20 · a fact-check of 622b573 found 4 mixed-row errors. +T-10; -T-11 (README vs docstring mixed by a two-file grep); -T-08 (a hand-computed estimate was wrong). +T-15 (fact-check of ebb41e0 by own code: 0 wrong numbers of ~70, 5 misleading -- a 0.28 that was the ME leg beside a hybrid figure, "wins" without naming the loser; my own progress note had called AF's move 1e-4 from the hybrid leg when its ME leg moved 0.062). -T-17 (fact-check: I quoted CH2ClF's effective-reference move, 0.32, as its move against r_e, 0.29 -- the yardstick has to travel with the number). -T-18 (fact-check of 31f9c84: a tight run's 0.047 quoted for the regenerated geometry's 0.052, an unmeasured cost claim, a stale 5.7; the run behind a number has to travel with it too). -T-19 (a cost read off a verifier's instrumented runs -- its wrapper computed a second gradient per call -- reached a gate question as 7-14%; the change itself costs 0-4.5%; and a 1.75e-4 rounded twice to 1.8e-4). -T-24 (four 'before' figures written from memory or another data set; ranges of per-molecule medians left unlabelled; the report's warning text missed). -T-56 ("the note fires for acetyl fluoride, fluoroethane and that dimer only": my survey imported four of the reference module's lists, and the verifier found acetone and fluorobenzene in the others; a claim of "only" needs the whole population enumerated, not the lists at hand). -T-58 ("0.003 widths by the exact Hessian" was one direction's component, quoted as the fit's distance, a maximum over all directions; T-60's breakdown gave 0.054). -T-70 (page item 9, T-68/T-69 rows: a 'noise band' taken from a run made later than the two being compared (adjacent runs: -9% to +2%); 'internal mode' over a sentence whose +45% was the Cartesian dimer; RMS per component quoted without saying so, beside per-atom figures elsewhere; 'agree better' while 8 of 42 pairs moved apart. Adjustment added: a noise band comes from the runs being compared; every RMS states per atom or per component; a mode or seed label covers only the figures it names). · Scope: project · Status: provisional

### L-19 · A negative result through the engine is conditional on its configuration
- Adjustment: when an engine experiment finds "no effect", name the settings it depends on (weighting, prior, width) and say whether another setting could change it.
- Evidence: 2026-11-20 · T-09: a 13C species 6.00 -> 5.97 mA as configured, 6.63 -> 6.15 with correlated weights. +T-10 (D-43 names its width-rule dependence). · Scope: project · Status: provisional

### L-20 · Screen against the whole decision rule, not the side the last finding was on
- Adjustment: when a run list is cut by a screen on a test's statistic, write the test's full rule (both bounds, every pass, every parameter value compared) and screen each check against all of it before narrowing.
- Evidence: 2026-11-20 · T-13: "rerun B3LYP only where first-pass chi2 > 2.5" missed the lower bound 1/T; scanning every check on both bands found 8 rows (water 0.217, ozone 0.226) that tighten at 3 and 4 but not 5. They moved < 1e-5 mA, so the count held, but it would have been unmeasured. · Scope: project · Status: provisional

### L-21 · Compare two runs only under the same cache state
- Adjustment: before putting a difference between two runs down to code, rerun one side under the other's cache state (warm vs cold) or both cold; record the cache state beside the code vintage.
- Evidence: 2026-11-21 · T-15: 57/117 RHF rows differed between prototype and commit with docstring-only code changes; the prototype on a warm cache reproduced the commit to every digit (fresh vs cache-read Hessians through the 1e-9 A key, amplified to 0.04 mA by fluoroacetylene's tracked fits). Worktrees sharing one exact cache gave bit-identical duplicates (15 rows). +T-17 (engine vs prototype on the same cache: 8.6e-9 mA over 18 rows). · Scope: project · Status: provisional

### L-22 · A per-pass movement threshold is not a stationarity certificate
- Observation: restart chains stopped at the first pass under 1e-4 A; further restarts kept drifting fluorobenzene's split fit 7e-5 to 1.5e-4 A and +0.03 mA per pass, one-signed.
- Evidence: 2026-11-21 · T-21 fact-check (t21/factcheck/extend_split*.py): 10.78 -> 10.99 and 10.63 -> 10.76 over 4-5 more restarts.
- Adjustment: certify stationarity by the trend of the score over three or more restarts, not one pass under a threshold; report a drifting fit as unsettled, with its range. Before claiming a refit (or restart) is a no-op, run it from a start that is not already a minimum, and check the stop reason.
- Scope: project · Status: provisional · Outcomes: -2026-11-22 (T-30: not applied; I called a refit on identical weights a no-op because the fixture starts at an exact minimum; the verifier's shifted start stopped on plateau and the refits kept moving chi2 201.96614 -> 201.96874; D-76 reverted)

### L-23 · Split a step pathology into rigid and internal motion before naming its cause
- Observation: T-35 named "the rotational rows' curvature" from a nonlinearity statistic; the steps were rigid rotations driven by an orientation-dependent prediction (fact-check fc35), and the fix (D-88) removed the crawl.
- Evidence: 2026-11-22 · rigid-body share of the steps >= 0.9998; a 0.01 rad turn moved the distortion prediction 0.5%; after the fix all 18 fits stop in 11-12 iterations.
- Adjustment: before attributing a refused or crawling step to curvature, project it onto the rigid-body directions and check that every row is invariant under rigid motion.
- Scope: project · Status: provisional · Outcomes: +2026-11-22 (T-38: splitting fluoroacetylene's steps found them 95% translation + rotation at once, which pointed at J^T r's rigid part and the finite-difference fallback; my first hypothesis, a wrong rigid-mode count, was ruled out by the same numbers)

### L-24 · Decide a branch outside any loop a derivative can cross, and test at the boundary
- Observation: T-37's per-geometry linear test switched branches between a prediction and its finite-difference steps; NaN filled the Jacobian and a CLI fit crashed. My tests sat away from the threshold; the verifier probed it.
- Evidence: 2026-11-22 · 5731f0c -> 86c99da -> 8ef6bd8: CLI HCN+DCN abort fixed by pinning once per isotopologue; then HNCO and diatomics mis-pinned, fixed by B-alone + 0.4 A off-axis.
- Adjustment: pin a discrete choice once per fit (as the reduction is), never per evaluation; put one test exactly at each threshold and one for each class the rule must reject (here: B and C observed, an off-axis atom, a diatomic).
- Scope: project · Status: provisional · Outcomes: -

### L-25 · Before calling a projection exact, check every row family that reaches it
- Observation: T-38 claimed J = J P for every Cartesian row; I checked rotational constants, distortion rows and the internal prior, not the conformer mixture, whose lab-frame offsets make its rows orientation-dependent. The verifier's mixture fit stopped at chi-square 718 instead of 58.
- Evidence: 2026-11-22 · 7d8c068 -> fixed by skipping the projection for a conformer mixture (test with a premise).
- Adjustment: list every block stacked before the change (grep the call site's builders) and measure each one's invariance; any I skip goes into the docstring as unchecked. For each consumer, also read what its formula assumes the blocks mean (which part is prior, which is noise), not only which blocks it reads.
- Scope: project · Status: provisional · Outcomes: -2026-11-22 (T-41: not applied to consumers -- I checked the coordinate set, not every reader of it; the verifier found the acceptance test, the bootstrap reference and multistart each mishandling it) +2026-11-22 (T-45: grepping every reader of the fallback's split fields before committing found the convergence check and the iteration print crash on None, and the bootstrap's trust-capped test silently reading 0) -2026-11-22 (T-49: I 'corrected' the README's sv_min_abs default from the API's constructor; the config runner, which the README's table names, passes 0. Check every entry path -- API, config runner, CLI -- before writing a default) -2026-11-23 (T-71: I routed every caller of _posterior_blocks, but the bootstrap's error-model target assumed precision = J^T J + prior; adding an exact-curvature block made it too wide by cov K cov, and its gate looser than its own rule -- the T-72 review found it, and the README's '16 of 16 kept' became 14-16)

### L-26 · Check a backlog item is still open before starting it
- Adjustment: before starting a backlog item, check the log and the code for work that already did it (git log --grep, a linter, a grep); when a commit acts on an item, update its row in the same commit.
- Evidence: 2026-11-23 · T-52 started F3's "79 unused imports" eleven days after efabab3 had handled them; the row still listed them. +2026-11-23 (T-54: checked first; three 2026-11-19 commits had done most of the rest). -2026-11-23 (T-72: asked what was waiting on the user, I listed 4 of the decision page's 12 open items from the compaction summary; answer such questions from the record itself -- the page, the backlog -- not from memory). Scope: project · Status: provisional

### L-27 · Do not name a cause in a diagnostic that it does not measure
- Adjustment: a warning states what it measured; where it names a cause, measure that cause's share (decompose the quantity) first, or leave the cause out.
- Evidence: 2026-11-23 · T-53: the new off-mode wording blamed the range-null coupling; decomposed, the coupling explained 1 of 11 cases (a prior target's pull, an unfinished range the others). Scope: project · Status: provisional -T-56 (I called seed 23's 23.5 mA between two fits 'a second minimum' from their distance_to_mode, which reads each fit's own quadratic model and so cannot tell two minima from one point on a stale Hessian; T-57 measured the stale Hessian on one objective with real energies). -T-71 (I called a +3-5% wall-time gap 'the check itself, run every step' and told the user it was real; profiled in T-74, the check was 0.3-2.2% of those fits. A timing difference names no cause until the cause is profiled).


### L-28 · Check a prototype patch computes the change it describes before measuring its effect
- Observation: T-62 to T-64's step patch added the curvature correction to the Hessian before the step floored it, so it also undid the floor and inflated the damping; the internal-mode gains it measured were partly that side effect.
- Evidence: 2026-11-23 · T-65 verifier: internal dimer 0.0006 (patch) against 0.0107 (correction added exactly); formyl fluoride 'reaches the restart answer' did not survive.
- Adjustment: before measuring outcomes, compare the patched step against the intended formula at a few iterations (the step matrix with and without, and their difference against the intended term), and say where the patch enters relative to floors, damping and caps.
- Scope: project
- Status: provisional
- Outcomes: +2026-11-23 (T-71: the real implementation reproduced the prototype's dimer answers bit for bit in both modes, and every benchmark answer the dihedral default leaves alone)

### L-29 · A symmetry-averaged score cannot see a broken structure; check the pairs too
- Observation: the benchmark scores each named bond as the mean of its equivalent pairs, so a ring with one N1-C6 bond 86 mA short and its partner 131 mA long scored 5-6 mA; only a per-coordinate check (the reported widths against the reference, T-77) exposed it.
- Evidence: 2026-11-26 · T-77/T-78: pyrimidine and thiophene offsets priors 96-217 mA from symmetric at both levels, unseen by every row since the molecules were added.
- Adjustment: wherever a score averages over equivalent members, record the spread across them beside it (bond_pair_spread_ma), and when a new kind of molecule (rings, several equivalent pairs) joins a benchmark, look at one structure per pair before trusting its averaged rows. Check the whole shape too (point group of the answer against the theory's, aligned Cartesian RMSD to the reference): per-pair spread does not see an out-of-plane pucker (T-118).
- Scope: project
- Status: provisional
- Outcomes: -2026-12-02 (T-118: the T-78 per-pair fix to the same function left out-of-plane free; the rings' offsets answers stayed puckered 0.04-0.19 A, unseen by every row and by the pair spread; adjustment extended)

### L-30 · An import that reads argv needs a fresh-import test
- Observation: scripts/monofluoro_benchmark.py parses set= from sys.argv at import, which broke the new set= flag; the first test passed only because an earlier test had already imported that module.
- Evidence: 2026-11-26 · T-75 (renamed to scored=; the new test deletes scripts.* from sys.modules first).
- Adjustment: when a flag's test depends on module-level argv parsing anywhere in the import chain, clear those modules from sys.modules in the test.
- Scope: project
- Status: provisional
- Outcomes:

### L-31 · Turning a setting on by default reaches paths its opt-in never ran
- Observation: model_error.auto had been verified as an opt-in, but on by default it ran on every path, including ones no opt-in user took: the runner's dihedral probe building a second optimizer from the same isotopologue list (the engine wrote its fills into the caller's dicts), corrected rows that take the systematic part out of the quoted sigma, a validator rule keyed on the explicit flag, and a covariance guard that ran after the systematic block was added.
- Evidence: 2026-11-26 · T-81: 10 tests failed on the flip, two of them real defects; the independent check found two more (the CLI warning, the geometry move) that no test covered.
- Adjustment: before flipping a default, grep every consumer of the setting and of the fields it fills, and run the real CLI path (run_generic.main on a shipped config) with it on and off, comparing coordinates bit for bit and the report's warnings.
- Scope: project
- Status: provisional
- Outcomes:


### L-32 · Size a proposed mechanism before naming it as the cause
- Observation: T-82 told the user (and page v19) that the HF prior prefers a looser sigma_x because alpha_q's average-curvature mapping makes stiff directions much tighter than sigma_x. Measured afterwards (t82/implied_width.py), the mapping makes the prior's bond widths 0.77 sigma_x at HF (0.66 at B3LYP): it explains x1.3-1.5, while the nine keep improving past x3.
- Evidence: 2026-11-26 · T-82: nine at x1 / x1.5 / x2 / x3 and the 'iw' variant (prior bond widths = sigma_x): 11.05 / 10.10 / 9.45 / 8.54 / 10.43 mA base. Page item 13 rewritten with a 'Corrected' note (v20).
- Adjustment: when a mechanism is offered as the cause of a measured effect, compute its size (here a 20-line script on cached Hessians) before stating it; say "a candidate" until then.
- Scope: project (likely general)
- Status: provisional
- Outcomes: -2026-11-26 (T-83: a code comment stated 'measured' shares before they were measured; caught and corrected within the hour, the real figures 1e-31 / 0.167 differed from the guessed 1e-22 / 0.25)

### L-33 · A test that loads a config with a dev backend must register the backend itself
- Observation: a new config test (water_analytic_endtoend.yaml, quantum.backend analytic_water) passed in its file and in the suite only because an earlier test imported dev.analytic_water_backend; run alone it failed validation ("'quantum.backend' must be one of ...").
- Evidence: 2026-11-27 · T-85: caught by running the new tests alone on the old tree (to see which fail without the change).
- Adjustment: import the backend's registration module inside any test that validates a config naming a dev backend; run each new test file alone, and its new tests one by one, once.
- Scope: project
- Status: provisional
- Outcomes:

### L-34 · A changed default can stale an open proposal's numbers
- Observation: page item 15 (N39) was measured at the old quantum weight; once D-170 changed the default, the proposal's motivating case vanished (acetaldehyde 30.8 -> 0.13 mA apart) and its cost rose (+18% -> +78% of the seed path).
- Evidence: 2026-11-27 · T-87 re-measurement at HEAD.
- Adjustment: when a default changes, list the open page items and backlog proposals whose figures it can move, say so on the page, and re-measure them before the user decides.
- Scope: project
- Status: provisional
- Outcomes: +2026-11-28 (T-93: N49 re-measured on HEAD after D-182, not quoted from T-91's pre-change runs)

### L-35 · An approved rule applies where it was measured, and no further
- Observation: page item 17 was measured on starts refreshed at their answers; I implemented it for every start. The independent check found that unrefreshed the model energy was the worse key (highest true energy picked in 4 of 6 runs), so `--no-hessian-refresh` would have ranked worse than before.
- Evidence: 2026-11-28 · T-89 verify (t89/verify/ms_energy_seed.py); fixed in 1a9d97e by gating the rule on a refresh record.
- Adjustment: when building a measured proposal, write the measured conditions (mode, refresh, symmetry, level) into the rule's guard, and fall back to the old behaviour outside them.
- Scope: project (likely general)
- Status: provisional
- Outcomes:

### L-36 · A guard copied from one path needs that path's check too
- Observation: the new fallback minimiser copied pyscf_backend.optimise's ±0.5 A box but not its convergence and box-hit reporting, whose docstring says why it is needed. From a start 0.52 A out along each bond, it stopped on the box at |g| 4.4e-2 Ha/bohr, and the table was built there and reported as "at its minimum".
- Evidence: 2026-11-28 · T-91 verify (t91v/t_box.py; held A 814974 against 831619 MHz). Fixed by re-centring the box until convergence and checking |g| (CORRECTIONS_STATIONARY_HA_BOHR); a non-stationary stop now falls back with a warning.
- Adjustment: when reusing a safety mechanism (a box, a cap, a trust radius) in new code, reuse its failure check as well, and write the test from the case the guard exists for.
- Scope: project (likely general)
- Status: provisional
- Outcomes:

### L-37 · Settle a compiled source's labels and signs from its own numbers
- Observation: in T-114 the SI's isotopologue labels (aziridine CDc/CDt, CD2; acrolein D5-D8) and the sign of its electronic correction were ambiguous. I took aziridine's dBel sign by guess (wrong; the paper's Eqs. (1)-(2) subtract it) and acrolein's from the data (right). Checking each label against the rigid-rotor constants at the reference structure found one swapped pair (59 MHz otherwise, <= 1.2 MHz as wired) and one impossible species (15N-D A0 above N-D's).
- Evidence: 2026-12-02 · T-114 (t114/tools, re-read agents verify_aziridine/, verify_acrolein/).
- Adjustment: for every compiled constant set, take sign conventions from the source's equations, then test each label and sign against the source's own corrected constants; a printed value that no mass assignment can give is kept but not scored. The confidence level of a quoted uncertainty is a convention too: read it from the source's equations before applying a bar (T-116).
- Scope: project (likely general for transcription)
- Status: provisional
- Outcomes: -2026-12-02 (T-116: I applied the 1-sigma 0.5 mA bar to the paper's 95% half-widths, its Eq. 11; the re-read agent caught it before any run result; adjustment extended)

### L-38 · Judge an offsets rule through quantize run, not the prior
- Observation: T-115's prior-level screen said skipping borrowed offsets helps HF's held-out molecules (ten 27.73 -> 26.08 mA). Through quantize run at today's width it hurts (3.47 -> 4.00). Per molecule, the prior's direction disagreed with the run's for 6 of 12 changes. N41 had been reopened on a narrow-width benchmark row (aziridine 2.89 -> 5.51) that today's width reverses (3.93 -> 1.91).
- Evidence: 2026-12-02 · T-115 (scratch t115/n41b.json, summary115.json).
- Adjustment: use the prior-level screen only to find which molecules a rule changes. Decide from quantize run with offsets at the shipped width. Treat a prior-level or narrow-width 'harm' as a lead until a run confirms it.
- Scope: project
- Status: provisional
- Outcomes: +2026-12-02 (T-116: prior and run agreed in direction on all six molecule-level changes but not in size: HF thiophene prior 40.1 -> 16.2 mA, run 11.59 -> 11.49) +2026-12-03 (T-121: the prior screen said the order rule makes B3LYP ketene worse, 2.15 -> 4.40 mA; the run made it better, 1.25 -> 0.43) +2026-12-03 (T-123: the prior screen said arm C helps HF aziridine, 14.58 -> 11.36 mA; the run made it worse, 1.91 -> 2.25)

### L-39 · Check a side effect against the reference before removing it
- Observation: T-117 removed the bond-only tilt's angle drift (the minimum's angles relaxing away from theory) on the view that it was unintended. Through quantize run, pinning made HF worse (ten 3.47 -> 3.60 mA, angles 0.32 -> 0.35 deg). The drift is the theory's own bond-angle coupling responding to the bond corrections, and at HF it moves the prior's angles toward the reference (pooled 2.03 -> 1.88 deg), a check that took two minutes and was run only after 28 runs.
- Evidence: 2026-12-02 · T-117 (t117/summary117.json; the prior-level angle check in current.md).
- Adjustment: before building a change that removes a side effect, measure the side effect against the reference at prior level (minutes). Build and run (L-38) only if it is harmful there, or say why the prior check cannot tell.
- Scope: project (likely general)
- Status: provisional
- Outcomes:

### L-40 · A rule that splits a pooled correction needs every new class populated before it is judged
- Observation: T-121 split the offsets' C-C class by bond order on today's pool and it lost at B3LYP, because the C=C class held one molecule whose error had the opposite sign to the class mean. After T-123 added five references (class 4 -> 11 members), the same rule won at both levels, and the references alone (no split) lost at both. Judged on the thin pool, the rule would have been dropped for a reason that was about the pool, not the rule.
- Evidence: 2026-12-03 · T-121 (B3LYP 1.870 -> 1.934), T-123 (arm C 1.783, arm B 1.898; t122/summary123.json).
- Adjustment: before measuring a rule that splits a pooled correction, count each new class's members; with one or two, say the result measures that molecule, populate first, or report it as inconclusive rather than a loss.
- Scope: project (likely general)
- Status: provisional
- Outcomes: +2026-12-03 (T-127: a one-molecule aromatic class (pyridazine) helped B3LYP and hurt HF, as the lesson predicts; flagged before the runs)

### L-41 · Measure open proposals that act on the same mechanism together
- Observation: items 21 (C-S references) and 23 (bond-order classes) both change the offsets' class means. Measured apart they gave HF -0.6% / -7% and B3LYP -8% / -3%; together -12% / -17%, more than the sum, because the order rule changes what the C-S references do (single vs double C-S). The user deciding each on its own card would have under-read both.
- Evidence: 2026-12-03 · T-125 (t125/summary125.json).
- Adjustment: when two open proposals touch the same mechanism, measure the combination before asking the user to decide either, and put it on both cards.
- Scope: project (likely general)
- Status: provisional
- Outcomes:

### L-42 · Re-measure a fix on every path that calls the function before changing the function
- Observation: item 22's symmetric correction was measured on the benchmark (where the fitter takes symmetry from the corrected geometry and answers came out puckered). In quantize run, which calls the same function but takes symmetry from the theory minimum, the answers were flat already and the fix only cost bond accuracy (twelve HF 3.13 -> 3.23, B3LYP 1.55 -> 1.60). The proposal as written would have changed the shared function and degraded the shipped path.
- Evidence: 2026-12-03 · T-118 (benchmark), T-126 (quantize run; t125/summary126.json).
- Adjustment: before proposing a change to a shared function, list its callers and measure the change on each path that matters; scope the proposal to the paths where it helps.
- Scope: project (likely general)
- Status: provisional
- Outcomes: +2026-12-03 (T-128: the reverse held on the benchmark path: the route that won in quantize run lost in the benchmark, so each path keeps its own measured choice)

### L-43 · A fix chosen by reading held-out errors is a development result, not validation
- Observation: T-129 diagnosed the aromatic C-N over-correction by comparing offsets with pyridine's and pyrimidine's own theory-minus-reference errors (held-out data), and T-130's fix then improved those same molecules. I first wrote a lean for it on the page; the project's rule (no tuning on the validation set) means its numbers cannot validate it. Corrected within minutes.
- Evidence: 2026-12-03 · T-129, T-130 (D-246; page v54 -> v55).
- Adjustment: before reading any held-out molecule's per-bond theory error to explain a result, note that whatever fix follows will need out-of-sample confirmation; present such fixes as development results with the confirmation as the next step.
- Scope: project
- Status: provisional
- Outcomes: +2026-12-04 (T-132: the fix chosen on held-out data failed on the one new molecule at both levels; the twelve's improvement did not carry over)



### L-44 · Test the field the code uses, not an annotation beside it
- Observation: T-133's placement test checked each species' 'd_atoms' (a provenance annotation) while the fit scores its 'subs'; three mutants that changed only 'subs' passed. My own mutant changed 'd_atoms', so it 'failed as it should' and hid the gap. The independent review found it by mutating the scored field.
- Evidence: 2026-12-04 · T-133 (c64539b, fix commit after it).
- Adjustment: when a record carries both a working field and an annotation of it, the test derives the checked quantity from the working field (and asserts the annotation agrees); mutate the working field to prove the test.
- Scope: general
- Status: provisional
- Outcomes:
  - 2026-12-04 T-140: item 24's benchmark gain (20 better / 3 worse) nearly vanished through quantize run, which also showed an interaction with start selection; my lean A on page v59 came before that path was measured and flipped to B on v61. Strengthened: lean only after the shipped path is measured.

### L-45 · Before improving how a fit chases a data type, check the model reproduces it at the true answer
- Observation: T-113 fixed the distortion rows' derivative (checked against brute force) and the held-out geometry got worse (thiophene B3LYP 2.85 -> 3.72 mA, HF 14.41 -> 19.26). The cheap diagnostic, written last, explained it: at the reference geometry the level's force field misses DJK by -15.6% / -32.5%, so the rows' optimum lies away from the truth and a correct slope reaches it faster. Run first, it would have predicted the outcome in minutes, before ~3 h of fits.
- Evidence: 2026-12-04 · T-113 (t113/refpred113.py; summary113.txt).
- Adjustment: for any new or repaired data type in the joint fit, first predict that data with the model AT the reference structure; if the miss is systematic and comparable to the row's sigma, expect the rows to pull away from the reference whatever their derivative.
- Scope: project (joint fits with model-predicted data)
- Status: provisional
- Outcomes:
  - 2026-12-04 T-135: applied first (2 min, cached Hessians) to N72's ratio idea; it settled the question without any fit. Strengthened.

### L-46 · Re-measure a gap at HEAD, against references that can rank it, before diagnosing it
- Observation: Q-225 offered 'ME beats the hybrid on 4/9 RHF and 3/9 B3LYP calibration rows'; the rows were weeks stale and most references r_s (+-5 mA). Rerun at HEAD against the four r_e, ME is ahead on 2/8 by <= 0.42 mA. The question shrank before any mechanism work; I wrote the option from the stale count.
- Evidence: 2026-12-04 · T-136 (t136/summ136.py).
- Adjustment: before offering or starting a 'why is X ahead' task, rerun the compared rows at HEAD and keep only references that can rank the gap's size; state the re-measured gap in the option.
- Scope: general (comparisons from cached results)
- Status: provisional
- Outcomes:

### L-47 · Align Cartesian answers before comparing or interpolating them
- Observation: T-136 judged 'the hybrid's answer is the best point on the line to ME's' from a straight line between unaligned answers; ME's least-squares answer comes back rotated, and the proxy energy H(x - x0) is not rotation-invariant, so the line ran through rotated, distorted points (water: 65.7 mA RMS apart unaligned, 0.16 aligned). Aligned, RHF benzene's best point is at t = 0.1. A README sentence had to be corrected.
- Evidence: 2026-12-04 · T-136, T-137 (t137/n73.py kabsch).
- Adjustment: Kabsch-align any Cartesian geometry onto the reference frame before differences, lines or frame-dependent terms; report the aligned RMS distance as a sanity check (a large distance between answers with near-equal bonds means a frame mismatch).
- Scope: project (any Cartesian comparison)
- Status: provisional
- Outcomes:

### L-48 · A failed optimiser is not a converged one: check the status before reading 'no gain'
- Observation: T-139's first polish used L-BFGS-B with a finite-difference gradient; on vinyl fluoride and chlorofluoromethane it stopped at iteration 0-1 with ABNORMAL status, which the summary would have read as 'already at the optimum'. Adding a derivative-free pass (Powell) and recording each method's status separated real optima (gain 1e-12) from failures.
- Evidence: 2026-12-04 · T-139 (t139/polish.py methods field).
- Adjustment: whenever a numerical optimiser's result is evidence (a gain, a 'no change'), record its success flag and message, and confirm a 'no change' with a second method that does not share the failure mode.
- Scope: general
- Status: provisional
- Outcomes:

### L-49 · Constrain a solver's parameters with its steps, and test convergence in the full space
- Observation: T-144's review fix gave the tilt refinement the point-group projector, so its Newton steps stayed symmetric, but tau was still solved freely. A minimum converged to ~1e-5 A has unequal targets on equivalent bonds; no symmetric step can reach them, and least squares put an unbounded antisymmetric tilt on them (B3LYP formaldehyde tau -1.33/+1.32 Ha/bohr; a 2.2 Ha/bohr force). The convergence test looked only in the symmetric subspace, so it reported converged; tests passed; the fit then stalled (bonds 2.13 -> 6.99 mA). The real-path measurement caught it, not the tests or the review.
- Evidence: 2026-12-17 · T-144 (70bd885 fix, a36a2f3 follow-up; analytic-water regression gives tau -22/+22 on the old code).
- Adjustment: when a fix restricts where a solver may step, restrict every parameter that feeds those steps to the same space, and measure convergence (gradient, residual) in the unrestricted space. After any fix to a numerical method, re-run one real-path measurement before building on it.
- Scope: general
- Status: provisional
- Outcomes:

### L-50 · Run at most nproc quantum runs at once, and do not read run time from contended runs
- Observation: T-144/T-145 ran five pyscf quantize runs on four CPUs for about ten hours. B3LYP benzene took 35 000 s per arm; the same quantum work timed 734 s vs 1110 s (B3LYP thioformaldehyde without vs with C-S) and 13 300-16 800 s for thiophene's three arms, depending on what else was running.
- Evidence: 2026-12-17 · T-145 qA/qB/qC lanes plus T-144's two benzene runs (pids 9556, 9898), all at once.
- Adjustment: queue quantum runs so no more than nproc run at once (fewer for B3LYP, whose integrals thread); compare cost by gradient/Hessian counts or by paired runs started together, never by wall time across lanes.
- Scope: project
- Status: provisional
- Outcomes: +2026-12-17 (T-147: four lanes, never over four runs; nothing compared by wall time); +2026-12-18 (T-148: scheduler capped at four; cost compared by gradient/Hessian counts)

### L-51 · Copy a measurement worktree's caches back before removing it
- Observation: T-145's cleanup ran `git worktree remove` on t144/frozen and t145/frozen; it removes gitignored files without asking, so the theory minima those worktrees had computed (HF pyrimidine, thiophene, thiazole, pyridine; every B3LYP validation molecule) were lost, and T-146 had to recompute them.
- Evidence: 2026-12-17 · main's output/theory_geometries_*.json had 27 / 21 keys; the worktrees' had the validation molecules too.
- Adjustment: point a measurement worktree's cache directory (output/) at the main tree's (symlink) when creating it, or merge its caches back into main before `git worktree remove`.
- Scope: project
- Status: provisional
- Outcomes: +2026-12-17 (T-146: t146/frozen, before, fixed, fixed2 symlinked output/ caches; no recompute needed after the first); +2026-12-17 (T-147: t147/frozen symlinked, no recompute); +2026-12-18 (T-148: t148/frozen symlinked, unlinked before removal)

### L-52 · Make long run queues restartable from their outputs
- Observation: two container restarts in T-148 (about 00:00 and 01:10 UTC) killed the scheduler and every running quantum job, including HF benzene 50 minutes in. Background processes do not survive a restart.
- Evidence: 2026-12-18 · t148/lanes.log; sched.py rewritten to skip any spec whose output file exists, then relaunched; benzene rerun on 4 threads.
- Adjustment: write each job's result to its own file only when it finishes, and have the queue skip jobs whose file exists, so a restart costs only the jobs in flight. Check the log after any long gap before assuming runs are still going.
- Scope: project
- Status: provisional
- Outcomes:

### L-53 · Split an error with oracle arms, one input at a time, and read a null arm as a weight problem
- Observation: T-150 swapped each fit input for the reference (corrected data, bond targets, both) through the real command; four runs per molecule located the error, and the perfect-data arm changing nothing showed the data's weight, not their value, was the limit.
- Evidence: 2026-12-18 · thiophene 5.06 / 5.15 / 0.93 / 0.82 mA, thiazole 7.25 / 7.25 / 2.61 / 2.57; a linear data-only check then gave the cause (SE 23-61 mA under the independent sigma model).
- Adjustment: when a held-out row is bad, run base / oracle-per-input / all-oracle arms through the shipped path (oracles for diagnosis only); report the interaction term; when a perfect-input arm changes nothing, check that input's weight (its data-only SE against the prior) before improving its value.
- Scope: project
- Status: provisional
- Outcomes:

### L-54 · A rule that reads the fit's own estimate can have two self-consistent answers: measure from both sides
- Observation: the axis assignment is made at the fit's geometry; under a weighting that lets a prior win (arm 1), pyrimidine's fit stayed on the HF side of the crossing, where the old labels are self-consistent, and the fix changed nothing for it.
- Evidence: 2026-12-18 · T-152: arm 1 with the fix 11.70 mA, no reassignment line; today's weighting and arm 2 crossed (5.54, 5.05). The verifier had flagged that both assignments are fixed points of the rule.
- Adjustment: for any estimate-dependent switch (assignment, branch, active set), check which side each run ended on (log the switch) and say so with the result; do not read "the fix is in" as "the fix took effect".
- Scope: project
- Status: provisional
- Outcomes:

