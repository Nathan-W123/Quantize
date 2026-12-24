# Current task
Task: T-161
Status: done
Request: (Q-251 auto-pick, D-307) why are the reported widths 2-4x the errors? Per-bond width budget on existing runs, then a principled fix tested out of sample with a rule committed first; measure first, no default change without the user

## Brief
- Outcome: for each bond, which term of its reported width (stated measurement, the 0.1% relative floor or the spread above it, the correction's shared and within-isotopologue error, the quantum prior, other priors, the systematic remainder) makes it, and for each term its stated size against its realised size (non-shared scatter of the corrected constants, their shared error against r_e^SE, the prior centre's error).
- Approach: replay T-159/T-160's runs from the exact per-run quantum cache (no quantum jobs; 6 s at HF) with t161/qeng8.py, which appends the budget to each start's posterior. The pieces sum to the reported covariance (checked: C vs the Laplace 8e-16, W Sigma W^T = I to 1e-15).
- Fix: principled (derived from what a term models), not a scale fitted to held-out errors; tested on molecules not used before (oxazole and the second-tier candidates), rule committed first. Weights and widths come from one error model here, so a change to a term moves answers too: accuracy is measured with it.
- Success: the dominant terms named with stated vs realised numbers on every replayed run (HF and B3LYP, both modes); a fix proposed with its expected effect, or a reason none is principled.

## Graph
- N1 · build · width-budget harness (t161/qeng8.py, run8.sh, agg.py) · after: none · done
- N2 · verify · replay 23 cached runs (HF and B3LYP, meas/spread/total) and pool them · after: N1 · done (t161/out8, out9, agg9.py; 23 runs exact from the cache)
- N3 · plan · name the inflating terms, stated vs realised; candidate principled fixes · after: N2 · done: the independent term and, through underweighted data, the prior; candidate: level-difference non-shared term (t161/levels.py)
- N4 · gate · next step to the user (Q-252) · after: N3 · done: auto-picked option 1 (D-308)
- N5 · build · prototype mode "ldiff" in the harness (t161/qeng10.py, ldiff.json, sum10.py) · after: N4 · done
- N6 · verify · RULE committed before any run, then 15 HF runs · after: N5 · done: R2, R3 hold, R1 fails (ozone |z| 3.33): not shipped (D-309)
  RULE (HF/6-31G, the 15 with corrections at both levels; "ldiff" against "measurement" = t155 out3/out4/out6 baselines as T-158 used, "spread" reported): R1 honest: pooled z rms over all bonds in [0.6, 1.2] and no molecule with |z| > 3; R2 accuracy: mean bond RMS <= "measurement"'s and better on >= 8 of 15; R3 calls <= +10%. All three hold -> "holds in development": B3LYP and new molecules next, a separate decision put to the user. R1 low -> still loose; R1 high -> too narrow ("total"'s failure); R2 fails -> it costs accuracy; any failure -> recorded, nothing ships.

## Progress
- 06:48 Q-251 auto-picked option 1 (D-307).
- HF "measurement", first three (cyclopropanone, furan, triazole): widths 5.9-11.3 mA rms against errors 0.7-5.0, z rms 0.12-0.44. Shares of the width variance: the 0.1% relative floor (independent per constant) 17-55%, the quantum prior (sigma_x 20 mA at HF, centre tilted by bond-class offsets) 43-75%, the correction's shared error 0.3-7%. Stated vs realised: floor 4-18 MHz per constant against a non-shared scatter of 0.06-2.6 MHz; correction sigma 5-44 MHz against a shared error of 0.2-5.7 MHz.

- Whole HF set (meas and spread, plus water): the independent part (the 0.1% floor, or the spread under "spread") is 17-71% of the width variance, the quantum prior 23-75%, the correction's shared error 0.3-11% (59% on water). The correction's part is about honest (realised shift it causes 0.3-1.5 mA against its stated 0.5-1.9).
- The molecule's own residuals are 50-600x smaller than the error model predicts (rr/expected 0.002-0.034), but they cannot size the correction's error: an error that varies smoothly with mass is absorbed by the geometry (the r_0/r_e effect), so a residual-based scale is not used.
- Widths-only alternatives (weights and answers unchanged), even an oracle independent part, move z rms only 0.12-0.44 -> 0.18-0.60: the prior then holds the width, because the weights underweight the data. The fix has to change the weights, so answers move.
- Realised non-shared correction error / spread: median 0.21 here (T-157's 78 groups: 0.19, max 3.85 ozone). One factor cannot be honest for rings and safe for ozone, SO2 and two-isotopologue molecules.
- The HF minus B3LYP correction, isotopologue by isotopologue (t161/levels.py, 15 molecules at both levels, 45 groups, no new quantum jobs): realised non-shared / level-difference non-shared, median 1.06 (HF corrections) and 1.31 (B3LYP), 5-95% 0.25-3.9, log-log corr 0.94; the spread gives median 0.19-0.23, corr 0.88-0.91. With HF corrections ozone A 1.03 and SO2 A 1.05 where the spread gives 4.3 and 4.6 (with B3LYP corrections ozone A 1.76 against 2.43, SO2 A 0.05 against 0.05). Independent re-check (t161/verify/, own parser): numbers reproduced exactly; the level difference misses error both levels share (3-8x under on thioformaldehyde A, furan C, formic acid C, thiazole A; within-group corr(e_HF, e_B3) median 0.87), only 56-60% of groups within x2; much of the log-log r is scale (r 0.84 against median |delta| alone), partial r 0.80 against 0.55/0.66 for the spread; 90% bootstrap of the medians 0.96-1.50 (HF) and 0.98-1.62 (B3LYP). Taking the last correction table in a log matters (HF furan, pyrimidine, triazole print a first table with A/B swapped by the axis order). Parameter-free: a candidate principled non-shared term. For the shared part the stated s stays (realised/s median 0.31-0.33, 95% 0.7-1.75); the level difference of the mean misses where both levels share an error.

- B3LYP (14 runs): widths 2.1-5.6 mA rms against errors 0.8-4.1, z rms 0.23-0.75; the prior holds 35-86% of the width variance, the independent part 0.5-35%; without the prior's part z rms reaches 0.5-2.9, so at B3LYP the prior's part is needed and the inflation is the underweighted data. All 23 replays reproduce their answers exactly with every quantum call from the cache.

- Prototype "ldiff" (HF/6-31G, 15; t161/sum10.py): mean bond RMS meas 2.734 / spread 1.880 / ldiff 1.307 mA; better than meas on 11/15 (worse: furan 0.72 -> 1.59, water 0.52 -> 0.89, formaldehyde 0.42 -> 0.59, ozone 2.83 -> 3.37); median width 6.34 / 3.87 / 2.18; pooled z rms 0.66 / 0.66 / 0.84; max|z| 2.67 / 3.01 / 3.33 (ozone); calls 807 / 815 / 833. RULE: R1 false (ozone), R2 true, R3 true -> does not hold.
- N7 · records, wrap-up, Q-253 · done

## Observations
- A widths-only check before any reweighting showed early that the fix must move answers (saved designing a widths-only fix).
- The independent re-check reproduced the level-difference numbers and corrected one overstated sentence (the ozone/SO2 spread ratios came from T-157's sample sd and held only for HF corrections) (L-21).
- Replaying from the per-run cache makes a diagnosis of a 2 h B3LYP run cost seconds (L-P03).

## Pending question
- Q-253 (asked 08:22 UTC, deadline 08:38, wake-up trig_01GuafiopvhooJvFVsye4qHo): what next? 1 (Recommended) measure "ldiff" at B3LYP/6-31G(d) on the same 15 with the HF corrections as the second level (the cheap production direction), rule committed first, ~4 h on 4 CPUs, development evidence, no default change. 2 find a principled term for the error both levels share (furan C, water) on replays first, then rerun HF. 3 record "ldiff" as a lead and move to fewer Hessians per run. 4 Done for now.

## Handoff

## Standing context
- Previous tasks: T-160 (D-305, D-306) three new held-out molecules (furan, cyclopropanone, 1H-1,2,4-triazole); "spread" HF -24% (2/3), B3LYP -8% (3/3), short of its 10% bar: not confirmed, stays opt-in; results t155/out6 (hf/b3lyp_{furan,cyclopropanone,triazole_124}_e6_{meas,spread}), t160/sum.py. T-159 (D-303, D-304) B3LYP rings: spread -25% (2/3), B3LYP 12 -8%; R1 and R2 held, default put to the user (Q-250, auto-picked option 1 = this task); results t155/out6, t159/sum.py; harness t155/qeng7.py + lane7.sh (exact per-run quantum cache, t159/resume.sh). T-158 (D-301, D-302) opt-in "spread": HF -29% (17), B3LYP +8% (9, all water), failed its rule narrowly, stays opt-in; results t155/out6, sum6.py. T-156 (D-299) the floor on the total failed out of sample at HF and B3LYP, default back to "measurement"; T-157 (D-300) the "total" gain is on rings, and the corrections' isotopologue spread estimates the non-shared error. Harness and results: scratchpad t155 (qeng3/4/5.py, out3, out4, sum3/4.py, oz2.py), t157 (prior.py, spread.py, calib.py).
- User's standing preferences: learnings.md "Stated preferences" (workflow) and D-295 (project: joint QM + spectra method, not an ME engine; no tuning on the validation set; general accuracy).
- Decision page: https://claude.ai/artifact/144eMMauzGEeS3WLmW51Db at v68; its open items are on the page itself (backlog B6 lists them as of v68: 19, 22, 23, 24, 26 A).
- Environment: venv /tmp/claude-0/s/640900173570/scratchpad/venv (pyscf, numpy 2.5.x; no xdist). Suite: `PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 python -m pytest -q -p no:cacheprovider -m "not network and not orca and not slow"` (2326 passed, 14 skipped at 0dda14f). At most 4 quantum runs at once (L-P50). output/ caches are untracked: symlink them into measurement worktrees (L-P51).
- Measurement harnesses (scratchpad): t147/out (13 held-out baseline JSONs), t151 (correlated-weighting arms; qgls*.py patch the engine and must not be run at HEAD, which whitens itself), t153 (engine equivalence, compare.py), t148 (MP2 targets).

