# Current task
Task: T-158
Status: building
Request: (Q-248 auto-pick, D-301) opt-in correlated_floor "spread" (independent part >= the isotopologue spread of the applied corrections, c = 1 a priori), tested against "measurement" on the 26 runs; no default change

## Brief
- Outcome: a third placement, "spread" = "total" with each corrected row's independent part at least c x sd across isotopologues of the vibrational corrections applied to its constant type (c = 1 fixed a priori). Opt-in only.
- Pieces: apply_corrections_to_isotopologues records each marked row's vibrational correction (vibrational_correction_mhz); SpectralEngine._correction_delta reads it (or a RovibCorrection's delta_vib, delta_vib_constants, delta_total_constants); constant_error_parts raises sig_meas per component; a widening scales it exactly (correction_spread_scale per isotopologue, reset when corrections are re-applied); optimizer, config validation and runner accept "spread".
- Rule, committed before any run: compare "spread" against "measurement" (the default) in the same engine: HF/6-31G on 17 molecules (13 held out + 4 pool), B3LYP/6-31G(d) on 9. Propose "spread" as the default (a gate, the user's call) only if, at each level separately: mean bond RMS below "measurement"'s; pooled z rms <= 1; no |z| > 3; quantum calls <= +10%. Otherwise it stays opt-in and the numbers are reported. The proxy was chosen after looking at these molecules' reference-implied correction errors (T-157; c fixed, not fitted), so a pass is development evidence, not out-of-sample confirmation (that needs molecules outside these 26, backlog B5).
- Baseline: T-155/T-156's "measurement" runs (out3, out4) if three of them reproduce bit for bit at this commit (HF formaldehyde, pyrimidine, thiophene); otherwise "measurement" is rerun for all.

## Graph
- N1 · build · the option, tests (test_correlated_weighting.py, 72) · done · handoff: 63 pass in the file
- N2 · measure · t155/qeng6.py at worktree wt158 (e6def7d): 4 baseline checks (HF formaldehyde, ketene, acrolein; B3LYP water), then "spread" x 26 (4 lanes, lane6.sh, from 18:08) · after: N1 · running
- N3 · verify · independent verifier on the diff (mutation-test the new tests, L-21); full suite · after: N1 · running
- N4 · records, wrap-up, Q-249 · after: N2, N3 · pending

## Progress
- Baseline: HF formaldehyde "measurement" at e6def7d reproduces T-155's bit for bit (coords, counts).
- lessons.md consolidated (85 -> 82 lines: L-P35 into L-P43, L-P06 retired).

## Observations

## Pending question

## Handoff

## Standing context
- Previous tasks: T-156 (D-299) the floor on the total failed out of sample at HF and B3LYP, default back to "measurement"; T-157 (D-300) the "total" gain is on rings, and the corrections' isotopologue spread estimates the non-shared error. Harness and results: scratchpad t155 (qeng3/4/5.py, out3, out4, sum3/4.py, oz2.py), t157 (prior.py, spread.py, calib.py).
- User's standing preferences: learnings.md "Stated preferences" (workflow) and D-295 (project: joint QM + spectra method, not an ME engine; no tuning on the validation set; general accuracy).
- Decision page: https://claude.ai/artifact/144eMMauzGEeS3WLmW51Db at v68; its open items are on the page itself (backlog B6 lists them as of v68: 19, 22, 23, 24, 26 A).
- Environment: venv /tmp/claude-0/s/640900173570/scratchpad/venv (pyscf, numpy 2.5.x; no xdist). Suite: `PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 python -m pytest -q -p no:cacheprovider -m "not network and not orca and not slow"` (2251 passed, 14 skipped at 8010796). At most 4 quantum runs at once (L-P50). output/ caches are untracked: symlink them into measurement worktrees (L-P51).
- Measurement harnesses (scratchpad): t147/out (13 held-out baseline JSONs), t151 (correlated-weighting arms; qgls*.py patch the engine and must not be run at HEAD, which whitens itself), t153 (engine equivalence, compare.py), t148 (MP2 targets).

