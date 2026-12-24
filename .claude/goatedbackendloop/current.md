# Current task
Task: T-161
Status: building
Request: (Q-251 auto-pick, D-307) why are the reported widths 2-4x the errors? Per-bond width budget on existing runs, then a principled fix tested out of sample with a rule committed first; measure first, no default change without the user

## Brief
- Outcome: for each bond, which term of its reported width (stated measurement, the 0.1% relative floor or the spread above it, the correction's shared and within-isotopologue error, the quantum prior, other priors, the systematic remainder) makes it, and for each term its stated size against its realised size (non-shared scatter of the corrected constants, their shared error against r_e^SE, the prior centre's error).
- Approach: replay T-159/T-160's runs from the exact per-run quantum cache (no quantum jobs; 6 s at HF) with t161/qeng8.py, which appends the budget to each start's posterior. The pieces sum to the reported covariance (checked: C vs the Laplace 8e-16, W Sigma W^T = I to 1e-15).
- Fix: principled (derived from what a term models), not a scale fitted to held-out errors; tested on molecules not used before (oxazole and the second-tier candidates), rule committed first. Weights and widths come from one error model here, so a change to a term moves answers too: accuracy is measured with it.
- Success: the dominant terms named with stated vs realised numbers on every replayed run (HF and B3LYP, both modes); a fix proposed with its expected effect, or a reason none is principled.

## Graph
- N1 · build · width-budget harness (t161/qeng8.py, run8.sh, agg.py) · after: none · done
- N2 · verify · replay 23 cached runs (HF and B3LYP, meas/spread/total) and pool them · after: N1 · running
- N3 · plan · name the inflating terms, stated vs realised; candidate principled fixes · after: N2 · pending
- N4 · gate · fix and test rule to the user (anything that moves answers or widths by default) · after: N3 · pending

## Progress
- 06:48 Q-251 auto-picked option 1 (D-307).
- HF "measurement", first three (cyclopropanone, furan, triazole): widths 5.9-11.3 mA rms against errors 0.7-5.0, z rms 0.12-0.44. Shares of the width variance: the 0.1% relative floor (independent per constant) 17-55%, the quantum prior (sigma_x 20 mA at HF, centre tilted by bond-class offsets) 43-75%, the correction's shared error 0.3-7%. Stated vs realised: floor 4-18 MHz per constant against a non-shared scatter of 0.06-2.6 MHz; correction sigma 5-44 MHz against a shared error of 0.2-5.7 MHz.

## Observations
- Replaying from the per-run cache makes a diagnosis of a 2 h B3LYP run cost seconds (L-P03).

## Pending question
- (none; Q-251 auto-picked option 1 at 06:48, D-307)

## Handoff

## Standing context
- Previous tasks: T-160 (D-305, D-306) three new held-out molecules (furan, cyclopropanone, 1H-1,2,4-triazole); "spread" HF -24% (2/3), B3LYP -8% (3/3), short of its 10% bar: not confirmed, stays opt-in; results t155/out6 (hf/b3lyp_{furan,cyclopropanone,triazole_124}_e6_{meas,spread}), t160/sum.py. T-159 (D-303, D-304) B3LYP rings: spread -25% (2/3), B3LYP 12 -8%; R1 and R2 held, default put to the user (Q-250, auto-picked option 1 = this task); results t155/out6, t159/sum.py; harness t155/qeng7.py + lane7.sh (exact per-run quantum cache, t159/resume.sh). T-158 (D-301, D-302) opt-in "spread": HF -29% (17), B3LYP +8% (9, all water), failed its rule narrowly, stays opt-in; results t155/out6, sum6.py. T-156 (D-299) the floor on the total failed out of sample at HF and B3LYP, default back to "measurement"; T-157 (D-300) the "total" gain is on rings, and the corrections' isotopologue spread estimates the non-shared error. Harness and results: scratchpad t155 (qeng3/4/5.py, out3, out4, sum3/4.py, oz2.py), t157 (prior.py, spread.py, calib.py).
- User's standing preferences: learnings.md "Stated preferences" (workflow) and D-295 (project: joint QM + spectra method, not an ME engine; no tuning on the validation set; general accuracy).
- Decision page: https://claude.ai/artifact/144eMMauzGEeS3WLmW51Db at v68; its open items are on the page itself (backlog B6 lists them as of v68: 19, 22, 23, 24, 26 A).
- Environment: venv /tmp/claude-0/s/640900173570/scratchpad/venv (pyscf, numpy 2.5.x; no xdist). Suite: `PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 python -m pytest -q -p no:cacheprovider -m "not network and not orca and not slow"` (2326 passed, 14 skipped at 0dda14f). At most 4 quantum runs at once (L-P50). output/ caches are untracked: symlink them into measurement worktrees (L-P51).
- Measurement harnesses (scratchpad): t147/out (13 held-out baseline JSONs), t151 (correlated-weighting arms; qgls*.py patch the engine and must not be run at HEAD, which whitens itself), t153 (engine equivalence, compare.py), t148 (MP2 targets).

