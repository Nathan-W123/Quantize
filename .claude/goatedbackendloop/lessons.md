# Project lessons (Quantize)
Last consolidated: 2026-12-18 (twice: 325 -> ~95, then 85 -> ~79 lines; ids L-nn renamed L-Pnn, so older records' "L-38" is L-P38). Earlier: 2026-11-20, 2026-11-17.
Format: adjustment, then one line of evidence · status · outcomes.

## Measuring and comparing
### L-P04 · Check a computed quantity, or a prototype patch, against a known answer first
- Compute a new derived quantity (or hand-built stand-in) for a case whose answer is in the repo, comparing value, shape and multiplicity; check how a library array encodes "missing" (inf, 0, NaN) before argmin/argmax; route any rigid/linear treatment through rigid_mode_count. For a prototype patch, compare its step with the intended formula at a few iterations and say where it enters relative to floors, damping and caps. Ev: 2026-11-10 Costain floor 852 vs 4.1 mA; T-10, T-14, T-15; T-65 (a patch entered before the Hessian floor, inflating gains). (Merged L-28.) · validated · -T-163 (a harness copied without its fast smoke test crashed 4 min into its first run on a hard-coded path) · +T-164 (new level smoke-tested on water, 2 s, before the rule and the 37 runs)
### L-P12 · Check what a "far from the truth" verdict is measured against
- Ask what the reference procedure does from the judged point; if it does not move, the point is valid and the comparator wrong. Ev: 2026-11-16 split termini; T-20 inertial defect vs a planar comparator. · provisional
### L-P16 · Break an aggregate down by row, pair and shape before naming its cause
- Print a failed check per species and component and look for a shared property; wherever a score averages equivalent members, record their spread, and check the whole shape (answer's point group, aligned RMSD to the reference). Ev: 2026-11-19 five bad A rows; T-77/T-78 rings 96-217 mA asymmetric unseen by averaged rows; T-118 pucker unseen by pair spread. (Merged L-29.) · provisional
### L-P19 · A negative result through the engine is conditional on its configuration
- Name the settings a "no effect" depends on (weighting, prior, width) and whether another could change it. Ev: 2026-11-20 T-09 (13C 6.00 -> 5.97 as configured, 6.63 -> 6.15 correlated). · provisional
### L-P20 · Screen against the whole decision rule
- Write the test's full rule (both bounds, every pass, every parameter compared) before narrowing a run list by its statistic. Ev: 2026-11-20 T-13 missed the 1/T bound (8 rows). · provisional
### L-P21 · Compare two runs only under the same cache state
- Before blaming code for a difference, rerun one side under the other's cache state; record cache state beside the code vintage. Ev: 2026-11-21 T-15: 57/117 rows differed from cache reads alone. · provisional
### L-P23 · Split a step pathology into rigid and internal motion before naming its cause
- Project a refused or crawling step onto rigid-body directions and check every row's rigid invariance. Ev: 2026-11-22 T-35 (steps >= 0.9998 rigid), T-38. · provisional
### L-P32 · Name a cause only after sizing it
- A diagnostic or message states what it measured; before naming a mechanism or a timing as the cause, compute its share ("a candidate" until then). Ev: 2026-11-23 T-53 (coupling explained 1 of 11); T-71 (a +3-5% gap that profiling put at 0.3-2.2%); T-82 (alpha mapping explained x1.3-1.5 of an effect past x3). (Merged L-27.) · provisional
### L-P38 · Decide through the shipped path at HEAD
- Use prior-level or cached screens only to find what a rule changes; decide from quantize run at the shipped width on HEAD, against references that can rank the gap; lean on a page item only after that path is measured. Before removing a side effect, measure it against the reference at prior level (minutes). Ev: 2026-12-02 T-115 (prior and run disagreed on 6 of 12); T-136 (a stale 4/9 gap was 2/8 at HEAD); T-117 (a removed drift was helpful); T-140 (lean flipped A -> B). (Merged L-39, L-46.) · validated · +T-116, +T-121, +T-123
### L-P47 · Align Cartesian answers before comparing or interpolating them
- Kabsch-align onto the reference frame before differences, lines or frame-dependent terms; report the aligned distance. Ev: 2026-12-04 T-136 (65.7 vs 0.16 mA water). · provisional
### L-P53 · Split an error with oracle arms, one input at a time
- Run base / oracle-per-input / all-oracle arms through the shipped path (diagnosis only); a perfect-input arm that changes nothing means check that input's weight before its value. Ev: 2026-12-18 T-150 thiophene 5.06 / 5.15 / 0.93 / 0.82 mA. · provisional
### L-P55 · A stop rule must watch the objective the weights define; log why a fit stopped before reading its failure as physics
- When weights change what the step minimises, move every convergence test to that objective (relative tolerance, checked for sensitivity on a real trace); record each run's termination reason and last-window trend with the result. Ev: 2026-12-18 T-152 read pyrimidine's arm-1 answer as a second self-consistent solution; T-155's termination log showed a plateau stop on the MHz RMS with the weighted RMS still falling 3%/10 iterations (11.98 -> 1.03 mA run on). (Replaces L-P54.) · provisional

## Tests
### L-P02 · Cross-check on the CI interpreter before pushing a numerics fix
- Run tests touching linear algebra or tolerances under CI's Python; when a test flips with no code change, run every interpreter and numpy build first. Ev: 2026-11-10 3.11 vs 3.12; T-16 numpy 2.4.6 vs 2.5.5. · validated
### L-P07 · A finite uncertainty is not a checked uncertainty
- Assert a bound in the quantity's own units; where two paths compute one quantity, share the source and assert they agree. Ev: 2026-11-10 sigma 112 A on a 0.958 A bond through a green suite. · provisional
### L-P09 · Bound tests by a measured scale, never a round number
- Print the quantity and its scale, then set the bound with stated headroom; measure before writing "measured" in a comment. Ev: 2026-11-10 atol 1e-18 on norm 3.1e4; T-16, T-27; -T-17, -T-18. · validated
### L-P15 · A green test must be shown to fail, for every branch and field it claims
- Break the guarded property once per branch and see the test fail; mutate how new code computes (constants, norms, guards, mode branches), not only whether it runs; derive checked quantities from the field the code uses, not an annotation; assert the fixture's premise; run each new test file alone, clearing import-time state (argv parsing, dev-backend registration). Ev: 2026-11-17 round 10; T-49 (6 of 10 verifier mutants uncaught); T-133 (tested d_atoms, scored subs); T-75, T-85 (tests passed only after another test's import). (Merged L-30, L-33, L-44.) · validated
### L-P24 · Decide a branch once per fit, and test at the boundary
- Pin a discrete choice once per fit, never per evaluation inside a derivative; put a test exactly at each threshold and one per rejected class. Ev: 2026-11-22 T-37 (NaN Jacobian across the linear switch). · provisional

## Changing shared code and defaults
### L-P14 · One value, one reader
- Route every reader of a config key through one helper; read provenance from the raw file; read optional numbers with `is not None`; test through load_config. Ev: 2026-11-17 rng_seed read three ways. · validated
### L-P25 · A change reaches every caller, consumer and row family: list them and check each
- Before changing a shared function, default, projection or step, grep its callers, consumers and stacked row families; rerun every mode's reproduction on both versions; run the real CLI on a shipped config with it on and off; read what each consumer assumes the blocks mean; scope a proposal to the paths where it helps; a copied guard brings its failure check. Ev: 2026-11-13 split broken by a joint fix; T-38 conformer mixture; T-71 bootstrap target; T-81 (10 tests failed on a default flip, 2 real); T-91 (box copied without its check); T-126 (item 22 helped one path, hurt quantize run). (Merged L-11, L-31, L-36, L-42.) · provisional · -T-41, +T-45, -T-49, +T-128
### L-P49 · Constrain a solver's parameters with its steps; test convergence in the full space
- When a fix restricts where a solver steps, restrict every parameter feeding those steps the same way and measure convergence unrestricted; re-run one real-path measurement after any numerical fix. Ev: 2026-12-17 T-144 (free tau, 2.13 -> 6.99 mA, reported converged). · provisional
### L-P22 · A threshold or a status is not a convergence certificate
- Certify stationarity by the score's trend over three or more restarts from a non-minimum start; record an optimiser's success flag and confirm a "no change" with a second method. Ev: 2026-11-21 T-21 drift; T-30 (a "no-op" refit moved); T-139 (L-BFGS-B ABNORMAL read as optimal). (Merged L-48.) · provisional

## Proposals, data and validation
### L-P26 · Check a backlog item is still open before starting it
- git log --grep and grep the code first; update the row in the commit that acts on it; answer "what is waiting" from the page and backlog, not memory. Ev: 2026-11-23 T-52; T-72. · provisional
### L-P34 · Keep open proposals' numbers current
- When a default changes, list the open page items it can move and re-measure them before the user decides; measure proposals acting on one mechanism together and put the combination on both cards. Ev: 2026-11-27 T-87 (item 15's case vanished); T-125 (items 21 + 23 together -12% / -17%, more than the sum). (Merged L-41.) · provisional · +T-93
### L-P37 · Settle a compiled source's labels and signs from its own numbers
- Take sign conventions and confidence levels from the source's equations, then test each label against its corrected constants. Ev: 2026-12-02 T-114 (a swapped pair, a guessed sign); T-116 (95% half-widths read as 1-sigma). · provisional
### L-P40 · Populate every new class before judging a rule that splits a pooled correction
- Count each new class's members; with one or two, populate first or report inconclusive. Ev: 2026-12-03 T-121 lost, T-123 won with 11 members; +T-127. · provisional
### L-P43 · A fix chosen by reading held-out errors is a development result
- Present it with out-of-sample confirmation as the next step (no tuning on the validation set); before it becomes a default, confirm it on other molecules and at a second theory level; an approved rule applies only where measured (guard it, fall back outside). Ev: 2026-11-28 T-89 (ranking worse unrefreshed); 2026-12-03 T-129/T-130; T-132 it failed on the new molecule; +2026-12-18 T-156: D-297 (chosen on the 13 at HF, 2.93 -> 1.25 mA) lost out of sample at HF (+14%) and B3LYP (+40%), reverted (D-299). +12-24 T-160: "spread" (chosen on 26) held at HF (-24%) but gained only 8% at B3LYP on three new molecules. · validated
### L-P56 · Before reading a difference as a level effect, check the two arms ran the same molecules
- A comparison across theory levels (or any factor) is confounded when the molecule sets differ; recompute on the shared molecules first. Ev: 2026-12-18 T-157: "total" looked HF-good / B3LYP-bad; B3LYP had no rings, and on the shared nine it lost at both levels. · provisional
### L-P57 · A fit's own residuals cannot size a vibrational correction's error; a second level can
- An error that varies smoothly with isotopic mass is absorbed by the geometry (the r_0/r_e effect), so residual-based scales come out 50-600x small whatever the true error. Size the non-shared part from the correction's difference between two levels (median realised/estimate ~1, partial r 0.80; the spread, 0.2 and 0.55-0.66). It misses error both levels share. Ev: 2026-12-24 T-161 (t161/levels.py, re-checked independently). · provisional · +T-162 (B3LYP: -39% widths, z rms 0.63, but the shared misses made formaldehyde, thioformaldehyde and water worse)
### L-P45 · Before improving how a fit chases a data type, predict that data at the reference structure
- If the model misses it there systematically at about the row's sigma, the rows pull away from the reference whatever their derivative. Ev: 2026-12-04 T-113 (DJK -15.6% / -32.5%); +T-135. · provisional

## Running the quantum jobs
### L-P03 · Bank the expensive part to disk; make queues restartable from their outputs
- Cache Hessians and minima durably; write each job's result only when it finishes and skip jobs whose file exists; check the log after any long gap. Before launching runs over ~1 h, check the harness banks each quantum call (t155/qeng7.py: per-run cache keyed by exact coordinates, plus the chained SCF density; verify a killed-and-resumed run against a finished output). Ev: 2026-11-10 MP2 benchmark died 4 times; T-148 two restarts cost only jobs in flight. (Merged L-52.) -2026-12-18 T-159: not applied at launch; a restart killed four B3LYP ring runs 2 h 45 min in with nothing banked. +12-24 T-160: the cache let three half-done reference runs pause for the decision runs and resume with nothing lost; T-161: 23 runs replayed exactly in seconds each to read their width budgets; T-163: seeding a variant's cache from its baseline's (same start, same coordinates) made 43-61 of each run's calls hits, 4-27 min instead of 40 min-5.5 h; T-164, T-165: the same for 19 variant runs each. · validated
### L-P50 · Run at most nproc quantum runs at once; never read cost from contended runs
- Queue to <= nproc (fewer for B3LYP); compare cost by gradient/Hessian counts or paired runs. Ev: 2026-12-17 T-144/T-145 (734 vs 1110 s for the same work). · validated · +T-147, +T-148. Launch one-job lanes from a dispatcher that keeps <= nproc running: lanes holding partial job lists end early and leave CPUs idle (T-160, ~20 min). Run lane scripts with bash (lane7.sh is not executable).
### L-P51 · Copy a measurement worktree's caches back before removing it
- Symlink its output/ to main's when creating it, or merge caches back before `git worktree remove`. Ev: 2026-12-17 T-145 lost validation minima. · validated · +T-146, +T-147, +T-148

### L-P58 · The quantum prior's width is not an error-bar knob
- Observation: the prior holds half the reported width and claims about twice its centre's measured error, yet narrowing it to that error made the bonds worse on all ten held-out molecules.
- Evidence: 2026-12-24 · T-165, D-318: sigma_x 7 -> 5 mA, z rms 0.54 -> 0.66, mean bond 1.049 -> 1.150 mA, held out 1.08 -> 1.29.
- Adjustment: test any change to the prior's width as an accuracy change first, with an accuracy bar in its rule; to fix the error bars alone, look at widths-only changes or the data side, not the prior's strength.
- Scope: project
- Status: provisional
- Outcomes:

### L-P59 · An overlapping allowance can be covering for a biased estimate
- Observation: the (1-rho) allowance looked double counted against the level-difference estimate; dropping it (T-166) or taking the max (T-167) both left ozone confidently wrong, because the STO-3G estimate runs low (realised/estimate 0.67).
- Evidence: 2026-12-24/25 · T-166, T-167, D-321, D-324: ozone 1.25 (sum) -> 2.07 (max) -> 3.25 mA (dropped).
- Adjustment: before removing a term that overlaps an estimate, check the estimate's bias against realised values (T-164 Stage A style); fix the estimate first, then remove the overlap.
- Scope: project
- Status: under revision (first adjustment, combine by max, failed in T-167)
- Outcomes: -2026-12-25 max did not rescue ozone

## Retired
- 2026-12-18 (second pass): L-P35 merged into L-P43; L-P06 (library module with only a script consumer) retired, one 2026-11-10 instance and no later use.
- L-P54 (an estimate-dependent rule can have two self-consistent answers): its evidence was an early stop (T-155); replaced by L-P55.
- Merged 2026-12-18: L-27 -> L-P32; L-28 -> L-P04; L-29 -> L-P16; L-30, L-33, L-44 -> L-P15; L-11, L-31, L-36, L-42 -> L-P25; L-39, L-46 -> L-P38; L-41 -> L-P34; L-48 -> L-P22; L-52 -> L-P03.
- L-18 (name the row and file behind each number in results prose): covered by the workflow reference's L-13; its yardstick rule (config, leg, reference beside every figure) kept there.
- L-08 merged into L-07 (2026-11-20). (Consolidation due: 84 lines; next session.)
