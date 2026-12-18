# Current task
Task: T-158
Status: done
Request: (Q-248 auto-pick, D-301) opt-in correlated_floor "spread" (independent part >= the isotopologue spread of the applied corrections, c = 1 a priori), tested against "measurement" on the 26 runs; no default change

## Brief
- Outcome: a third placement, "spread" = "total" with each corrected row's independent part at least c x sd across isotopologues of the vibrational corrections applied to its constant type (c = 1 fixed a priori). Opt-in only.
- Pieces: apply_corrections_to_isotopologues records each marked row's vibrational correction (vibrational_correction_mhz); SpectralEngine._correction_delta reads it (or a RovibCorrection's delta_vib, delta_vib_constants, delta_total_constants); constant_error_parts raises sig_meas per component; a widening scales it exactly (correction_spread_scale per isotopologue, reset when corrections are re-applied); optimizer, config validation and runner accept "spread".
- Rule, committed before any run: compare "spread" against "measurement" (the default) in the same engine: HF/6-31G on 17 molecules (13 held out + 4 pool), B3LYP/6-31G(d) on 9. Propose "spread" as the default (a gate, the user's call) only if, at each level separately: mean bond RMS below "measurement"'s; pooled z rms <= 1; no |z| > 3; quantum calls <= +10%. Otherwise it stays opt-in and the numbers are reported. The proxy was chosen after looking at these molecules' reference-implied correction errors (T-157; c fixed, not fitted), so a pass is development evidence, not out-of-sample confirmation (that needs molecules outside these 26, backlog B5).
- Baseline: T-155/T-156's "measurement" runs (out3, out4) if three of them reproduce bit for bit at this commit (HF formaldehyde, pyrimidine, thiophene); otherwise "measurement" is rerun for all.

## Graph
- N1 · build · the option, tests (test_correlated_weighting.py) · done · handoff: e6def7d; fixed after verify in f2e7c4d, 36e78d2 (78 tests in the file)
- N2 · measure · t155/qeng6.py at worktree wt158 (36e78d2): 4 baseline checks done (bit for bit), then "spread" x 26 (4 lanes, lane6.sh, relaunched 18:33 after the verify fix) · after: N1, N3 · done 20:05 · handoff: t155/out6, sum6.py
- N3 · verify · independent verifier (L-21); full suite · after: N1 · done · handoff: D1 found and fixed (below); 30/34 mutants killed plus 5 new, the 2 survivors equivalent; suite 2287 passed at e6def7d
- N4 · records, wrap-up, Q-249 · after: N2, N3 · done

## Progress
- Verify D1 (major, confirmed by its reproduction): MolecularOptimizer attaches a RovibCorrection to every isotopologue, alpha zeroed after the apply step, and _correction_delta read it first: every correction 0, "spread" == "total" on every optimizer path. The first launch (18:08) was stopped at 18:2x before any "spread" output (4 HF ring runs killed, claims cleared, logs moved to t155/stale6). Fix: the recorded correction first, row by row (f2e7c4d). HF water spread spot check: bond 0.618 mA (meas 0.516, total 0.714), median width 2.68, max|z| 0.23. The rule (committed 18:07:44) is unchanged; no "spread" result had been seen when it was fixed.
- Mutants: the verifier's 34 rerun on f2e7c4d: 30 killed; M08 (inf through the filter) and M28 (optimizer drops the scale) are equivalent now (the reader maps inf to NaN; the engine constructor drops the key); M18/M19/M21 targeted the old reader. Five new mutants of the reader (mut2.py): all killed after test_delta_vib_comes_before_delta_total (36e78d2).
- Baseline: HF formaldehyde "measurement" at e6def7d reproduces T-155's bit for bit (coords, counts).
- lessons.md consolidated (85 -> 82 lines: L-P35 into L-P43, L-P06 retired).

- RESULT (t155/sum6.py; bond RMS mA, "measurement" -> "spread", "total" for reference):
  - HF, 17: mean 2.624 -> 1.876 (-29%; total 1.399), 14 better, 3 worse (thioformaldehyde 0.63 -> 0.89, ozone 2.83 -> 3.08, water 0.52 -> 0.62); angle 0.254 -> 0.201 deg; median width 6.68 -> 5.09; pooled z rms 0.61 -> 0.62; |z| > 3: 0 -> 2 (ozone, max 3.01; total 4.57); quantum calls +0.8%. Rings: thiophene 9.64 -> 5.23, thiazole 8.08 -> 4.44, pyrimidine 5.05 -> 3.04, acrolein 1.81 -> 0.87.
  - B3LYP, 9: mean 0.870 -> 0.937 (+8%; total 1.217), 5 better, 4 worse; water 0.07 -> 1.03 alone accounts for it (without water 0.970 -> 0.926, -4%); angle 0.184 -> 0.143; pooled z rms 0.46 -> 0.49, none |z| > 3; calls +0.4%.
  - RULE: fails at HF (|z| > 3, ozone 3.01) and at B3LYP (mean higher). "spread" stays opt-in; no default change proposed.
  - Water (two isotopologues): the sd of two corrections is half their difference, so c = 1 throws away nearly all of D2O's information; the harmonic H/D dependence is in fact good there (T-157 ratio 0.04-0.96). Changing c or n-dependence would be tuning on these molecules.

## Observations
- The verifier caught a defect every engine-level test missed: the tests built SpectralEngine directly, and the optimizer's placeholder RovibCorrection exists only on the optimizer path. A new option needs one test through the path it ships on (L-04, L-P15). Stopping the lanes at once saved ~1.5 h of runs that would have measured "total" twice.

## Pending question
- Q-249 · what's next after T-158 · options: 1 (Recommended) B3LYP ring check: pyrimidine, thiophene, thiazole under measurement/spread/total, rule committed first, measure only; 2 stall guard and Hessian schedule on the weighted residual (B1b); 3 make "spread" the default despite the rule miss (user's call, never auto-picked); 4 done for now · recommended: 1 · deadline 20:22 UTC · wake-up trig_016U5t2C6BnMeEvr2wEjYJee

## Handoff

## Standing context
- Previous tasks: T-156 (D-299) the floor on the total failed out of sample at HF and B3LYP, default back to "measurement"; T-157 (D-300) the "total" gain is on rings, and the corrections' isotopologue spread estimates the non-shared error. Harness and results: scratchpad t155 (qeng3/4/5.py, out3, out4, sum3/4.py, oz2.py), t157 (prior.py, spread.py, calib.py).
- User's standing preferences: learnings.md "Stated preferences" (workflow) and D-295 (project: joint QM + spectra method, not an ME engine; no tuning on the validation set; general accuracy).
- Decision page: https://claude.ai/artifact/144eMMauzGEeS3WLmW51Db at v68; its open items are on the page itself (backlog B6 lists them as of v68: 19, 22, 23, 24, 26 A).
- Environment: venv /tmp/claude-0/s/640900173570/scratchpad/venv (pyscf, numpy 2.5.x; no xdist). Suite: `PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 python -m pytest -q -p no:cacheprovider -m "not network and not orca and not slow"` (2251 passed, 14 skipped at 8010796). At most 4 quantum runs at once (L-P50). output/ caches are untracked: symlink them into measurement worktrees (L-P51).
- Measurement harnesses (scratchpad): t147/out (13 held-out baseline JSONs), t151 (correlated-weighting arms; qgls*.py patch the engine and must not be run at HEAD, which whitens itself), t153 (engine equivalence, compare.py), t148 (MP2 targets).

