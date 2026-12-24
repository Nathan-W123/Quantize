# Current task
Task: T-165
Status: done
Request: (Q-256 auto-pick, D-316) why the widths stay ~2x the errors: replay the 19 to split each width, then test one principled fix, rule first; measurement only

## Brief
- Outcome: which term of the reported width (stated measurement, the ldiff raise, correction shared/within, quantum prior, other priors, systematic remainder) holds the widths now, and whether a principled change brings the pooled z rms toward 1 without hurting accuracy.
- Approach: t165/qeng11.py = t164/qeng10.py + t161/qeng9.py's budget patch; replays of the 19 T-164 Stage B runs (QTAG _sto, exact cache hits; water checked identical, 3 s). Aggregate as t161/agg9.py did. Then propose a fix with its rule.

## Graph
- N1 · verify · replay the 19 with the width budget · after: none · done: prior 51% of pooled width variance, c_within 26%, raise 17%, stated 0.4%, other 0; z rms without the prior 0.84 (t165/agg.py)
- N2 · plan · read the budget; pick one principled fix (or report none) and commit its rule · after: N1 · done: per-molecule prior width (D-317)
- N3 · verify · 19 B3LYP "ldiff" (STO-3G estimate) runs with the per-molecule prior width (QPRIOR=1, QTAG _prior, caches seeded from _sto), scored by t165/score.py · after: N2 · done: R1 holds (z rms 0.66), R2 fails (1.049 -> 1.150 mA), R3 holds -> not met (D-318)

RULE (t165/score.py; per-molecule width against the flat 7 mA, T-164's runs): R1 0.6 <= pooled z rms <= 1.2 and no molecule |z| > 3; R2 mean bond RMS <= 1.05 x the flat width's (1.049 mA); R3 calls <= 1.10 x. All hold -> "the per-molecule prior width holds" (taking it to the engine is a default change: the user's call). Any failure recorded as it stands.
- N4 · records, wrap-up, next question · after: N3 · done

## Progress
- 21:29 Q-256 auto-picked option 1 (D-316).
- Replay harness checked on water: bond 0.2631 mA identical to T-164, all 23 calls cache hits.
- Budget (19 replays, all calls hits, answers identical): pooled 115 bonds, err rms 1.15, sd rms 2.62, z rms 0.54; shares prior 50.8%, c_within 26.0%, raise 17.3%, c_shared 5.5%, stated 0.4%. Widths-only alternatives with the weights kept (oracle non-shared, spread, lambda) all stay 0.38-0.59: the data part is no longer what holds the widths.
- Prior centre (t165/prior.py, engine bond classes): raw theory 9.71 mA rms, offset centre 5.40; classes with an offset 112 bonds 3.21, without 3 bonds 27.0.

- FINAL (t165/score.py, 19/19): flat 7 mA 1.049 mA / per-molecule 1.150; z rms 0.54 / 0.66; max|z| 1.89 / 2.07 (ozone); median width 2.14 / 1.80; better on 4/19; calls 875 / 875. Held out (10) 1.081 -> 1.285, 0/10 better; offset pool (4) 1.294 -> 1.340, 0/4; others (5) 0.788 -> 0.727, 4/5.

## Observations
- The diagnosis pointed at the right term (the prior), but the fix it suggested traded accuracy for calibration; the pre-set accuracy bar caught it. The user also asked mid-task for a token audit (answered from the transcripts and the app's cost tracker; scripts in scratchpad/tokens).
- I told the user "98 bonds with an offset, 3.0 mA; 17 without, 13 mA" from a class-naming shortcut (bond names); with the engine's bond_classes_of it is 112 / 3.21 and 3 / 27.0. And "8 of the 19 in the offsets' pool": it is 4. Corrected in the next message.

## Pending question
- Q-257 (asked 22:16 UTC, deadline 22:32, wake-up trig_01LqtcpDsEor7xq1VwUaxjyt): what next? 1 (Recommended) the within-isotopologue (1-rho) part of the correction model, 26% of the width and a double count where the level difference already sizes the non-shared error: cap the non-shared total at the level-difference estimate, on the T-164 configuration, rule first with an accuracy bar; measurement only. 2 build the STO-3G level-difference mode into the engine as opt-in (~5% more time when on, ~25% lower bond error in tests) - a trade, the user's call, never auto-picked. 3 a widths-only prior fix (report the covariance with the prior sized to its centre's error, the fit unchanged) - the reported width would no longer come from the model that made the answer, so the user's call. 4 Done for now.

## Handoff

## Standing context
- Previous tasks: T-164 (D-314, D-315) HF/STO-3G serves as the second level: over the 19 at B3LYP 1.049 vs 1.047 mA with the HF estimate (1.394 without), z rms 0.54 vs 0.57, calls equal, ~5% of a B3LYP run; ozone worse (0.28 -> 1.25); harness t164/ (qeng10.py with level sto3g and QTAG, run.sh, stageA.py, make_ldiff.py, scoreB.py; out/b3lyp_*_e6_ldiff_sto.json; caches t159/qcache/b3lyp_*_e6_ldiff_sto). T-163 (D-312, D-313) out of sample (aziridine, acrolein, pyridine, new oxazole) at B3LYP: 1.65 -> 1.00 mA on 4/4, width 4.5 -> 3.1, z rms 0.40 (rule's 0.6 not met), calls +5%; oxazole added to the held-out set (re-read 0 wrong; suite 2336 passed, 21 skipped); a whole HF run is 8.5-16% of the B3LYP run; harness t163/ (qeng10.py, run.sh, dispatch.sh, levels2.py, score.py; worktree wt163 = 3ddb351). T-162 (D-310, D-311) "ldiff" at B3LYP on the 15 holds its rule: mean bond 1.33 -> 1.06 mA (better on 10; rings gain, five small molecules lose, median ratio 0.97), width 3.2 -> 2.0, z rms 0.63, max|z| 1.8, calls +1.5% (t161/sum11.py, out10). T-161 (D-307..D-309) widths loose because the data are underweighted (the independent part ~5x the realised non-shared error; the prior then holds 35-86% of each width); the HF-minus-B3LYP correction difference sizes it (median ratio ~1; t161/levels.py, verified t161/verify/); harness prototype "ldiff" (t161/qeng10.py, ldiff.json) at HF on 15: mean bond 2.73 -> 1.31 mA, width 6.3 -> 2.2, z rms 0.84, ozone |z| 3.33 failed R1, not shipped (sum10.py); width-budget replay harness t161/qeng8.py/qeng9.py, agg9.py. T-160 (D-305, D-306) three new held-out molecules (furan, cyclopropanone, 1H-1,2,4-triazole); "spread" HF -24% (2/3), B3LYP -8% (3/3), short of its 10% bar: not confirmed, stays opt-in; results t155/out6 (hf/b3lyp_{furan,cyclopropanone,triazole_124}_e6_{meas,spread}), t160/sum.py. T-159 (D-303, D-304) B3LYP rings: spread -25% (2/3), B3LYP 12 -8%; R1 and R2 held, default put to the user (Q-250, auto-picked option 1 = this task); results t155/out6, t159/sum.py; harness t155/qeng7.py + lane7.sh (exact per-run quantum cache, t159/resume.sh). T-158 (D-301, D-302) opt-in "spread": HF -29% (17), B3LYP +8% (9, all water), failed its rule narrowly, stays opt-in; results t155/out6, sum6.py. T-156 (D-299) the floor on the total failed out of sample at HF and B3LYP, default back to "measurement"; T-157 (D-300) the "total" gain is on rings, and the corrections' isotopologue spread estimates the non-shared error. Harness and results: scratchpad t155 (qeng3/4/5.py, out3, out4, sum3/4.py, oz2.py), t157 (prior.py, spread.py, calib.py).
- User's standing preferences: learnings.md "Stated preferences" (workflow) and D-295 (project: joint QM + spectra method, not an ME engine; no tuning on the validation set; general accuracy).
- Decision page: https://claude.ai/artifact/144eMMauzGEeS3WLmW51Db at v68; its open items are on the page itself (backlog B6 lists them as of v68: 19, 22, 23, 24, 26 A).
- Environment: venv /tmp/claude-0/s/640900173570/scratchpad/venv (pyscf, numpy 2.5.x; no xdist). Suite: `PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 python -m pytest -q -p no:cacheprovider -m "not network and not orca and not slow"` (2326 passed, 14 skipped at 0dda14f). At most 4 quantum runs at once (L-P50). output/ caches are untracked: symlink them into measurement worktrees (L-P51).
- Measurement harnesses (scratchpad): t147/out (13 held-out baseline JSONs), t151 (correlated-weighting arms; qgls*.py patch the engine and must not be run at HEAD, which whitens itself), t153 (engine equivalence, compare.py), t148 (MP2 targets).

