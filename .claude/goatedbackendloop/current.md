# Current task
Task: T-164
Status: done
Request: (Q-255 auto-pick, D-314) test HF/STO-3G as a cheap second level for the level-difference estimate on the 19 molecules; measurement only; rule first; no engine change

## Brief
- Outcome: whether the accuracy gain of "ldiff" (T-162/T-163) can come at ~1-2% extra cost instead of up to ~16%.
- Approach: harness t164/qeng10.py (t163's plus level sto3g = HF/STO-3G, QTAG variant names), worktree wt163. Stage A: STO-3G "measurement" runs (seconds to minutes each) give the STO-3G correction tables; t164/stageA.py compares the STO-3G-minus-B3LYP and HF-minus-B3LYP estimates with the realised non-shared B3LYP correction error per molecule and constant type (the T-161 measure). Stage B (only if A passes): B3LYP "ldiff" with the STO-3G estimate (t164/ldiff.json, QTAG=_sto, caches seeded from the T-162/T-163 ldiff caches), against the HF-estimate runs (t161/out10 for the 15, t163/out for the 4).
- Smoke test done: water at sto3g in 2 s, its correction table parses (L-P04).

## Graph
- N1 · plan · rules and Stage A script committed before any run · after: none · done
- N2 · verify · Stage A: 18 STO-3G runs (water done), then stageA.py · after: N1 · done: passes narrowly (STO-3G median realised/estimate 0.67, log-log r 0.8538 >= 0.85, within x2 42%; HF on the same 57 groups: 1.05, 0.936, 56%) -> Stage B
- N3 · verify · Stage B: 19 B3LYP "ldiff" runs with the STO-3G estimate (t164/ldiff.json from make_ldiff.py; scored by t164/scoreB.py, committed before launch) · after: N2 · done: RULE B holds on all three (1.049 vs 1.047 mA, z rms 0.54 vs 0.57, calls 875 = 875) -> STO-3G serves (D-315)
- N4 · records, wrap-up, next question · after: N2/N3 · done

RULE A (t164/stageA.py): go to Stage B iff, over all molecule-constant groups with >= 2 isotopologues, the STO-3G estimate's median realised/estimate ratio is in [0.5, 2] and its log-log r >= 0.85 (HF's, on the same groups, reported beside it). Else stop: the cheap level does not track the error.
RULE B (19 molecules, B3LYP; "ldiff" with the STO-3G estimate against "ldiff" with the HF estimate): B1 mean bond RMS <= 1.05 x the HF estimate's; B2 no molecule |z| > 3 and pooled z rms within 0.15 of the HF estimate's; B3 calls <= 1.10 x. All hold -> "STO-3G serves as the second level" (an engine mode stays the user's call: any extra cost is a trade). Any failure recorded as it stands.

## Progress
- 20:06 Q-255 auto-picked option 1 (D-314).
- Stage A runs: 19 STO-3G "measurement" runs, 4205 s CPU in all; pyridine 987 s (62 Hessians) against its B3LYP 19616 s (5%; HF 15%), so the cheap level saves about two thirds of the second level's cost, not 90%.

- Stage B FINAL (t164/scoreB.py, 19/19): HF-est 1.047 / STO-est 1.049 mA; z rms 0.57 / 0.54; max|z| 1.80 / 1.89; median width 2.32 / 2.14; calls 875 / 875. Against "measurement": 1.394 -> 1.049 (-25%, 14/19); T-163's four 1.645 -> 0.967 (4/4). Ozone 0.276 -> 1.251 (the one clear loss). Cost: STO-3G run / B3LYP run median 4.6%, total 5.2%, max thiophene 17.6%.

## Observations
- Stage A's per-group agreement is loose (within x2 only 42% vs HF's 56%), yet the fits land the same: the estimate only raises rows whose measurement sigma is smaller, so the fit is insensitive to factor-of-2 changes in it. The gate passed by 0.004 in r; Stage B carried the decision.

## Pending question
- Q-256 (asked 21:13 UTC, deadline 21:29, wake-up trig_012xqqCXFb1UMP3LASbQcBDV): what next? 1 (Recommended) the widths, still ~2x the errors (pooled z rms 0.54): replay the 19 to split each width into prior and data parts and test one principled fix, rule first; measurement only. 2 build the STO-3G level-difference mode into the engine as an opt-in setting (~5% more time on B3LYP runs when on, ~25% lower bond error in tests; no default change) - a trade, the user's call, never auto-picked. 3 ozone, the one molecule the STO-3G estimate made worse (0.28 -> 1.25 mA). 4 Done for now.

## Handoff

## Standing context
- Previous tasks: T-163 (D-312, D-313) out of sample (aziridine, acrolein, pyridine, new oxazole) at B3LYP: 1.65 -> 1.00 mA on 4/4, width 4.5 -> 3.1, z rms 0.40 (rule's 0.6 not met), calls +5%; oxazole added to the held-out set (re-read 0 wrong; suite 2336 passed, 21 skipped); a whole HF run is 8.5-16% of the B3LYP run; harness t163/ (qeng10.py, run.sh, dispatch.sh, levels2.py, score.py; worktree wt163 = 3ddb351). T-162 (D-310, D-311) "ldiff" at B3LYP on the 15 holds its rule: mean bond 1.33 -> 1.06 mA (better on 10; rings gain, five small molecules lose, median ratio 0.97), width 3.2 -> 2.0, z rms 0.63, max|z| 1.8, calls +1.5% (t161/sum11.py, out10). T-161 (D-307..D-309) widths loose because the data are underweighted (the independent part ~5x the realised non-shared error; the prior then holds 35-86% of each width); the HF-minus-B3LYP correction difference sizes it (median ratio ~1; t161/levels.py, verified t161/verify/); harness prototype "ldiff" (t161/qeng10.py, ldiff.json) at HF on 15: mean bond 2.73 -> 1.31 mA, width 6.3 -> 2.2, z rms 0.84, ozone |z| 3.33 failed R1, not shipped (sum10.py); width-budget replay harness t161/qeng8.py/qeng9.py, agg9.py. T-160 (D-305, D-306) three new held-out molecules (furan, cyclopropanone, 1H-1,2,4-triazole); "spread" HF -24% (2/3), B3LYP -8% (3/3), short of its 10% bar: not confirmed, stays opt-in; results t155/out6 (hf/b3lyp_{furan,cyclopropanone,triazole_124}_e6_{meas,spread}), t160/sum.py. T-159 (D-303, D-304) B3LYP rings: spread -25% (2/3), B3LYP 12 -8%; R1 and R2 held, default put to the user (Q-250, auto-picked option 1 = this task); results t155/out6, t159/sum.py; harness t155/qeng7.py + lane7.sh (exact per-run quantum cache, t159/resume.sh). T-158 (D-301, D-302) opt-in "spread": HF -29% (17), B3LYP +8% (9, all water), failed its rule narrowly, stays opt-in; results t155/out6, sum6.py. T-156 (D-299) the floor on the total failed out of sample at HF and B3LYP, default back to "measurement"; T-157 (D-300) the "total" gain is on rings, and the corrections' isotopologue spread estimates the non-shared error. Harness and results: scratchpad t155 (qeng3/4/5.py, out3, out4, sum3/4.py, oz2.py), t157 (prior.py, spread.py, calib.py).
- User's standing preferences: learnings.md "Stated preferences" (workflow) and D-295 (project: joint QM + spectra method, not an ME engine; no tuning on the validation set; general accuracy).
- Decision page: https://claude.ai/artifact/144eMMauzGEeS3WLmW51Db at v68; its open items are on the page itself (backlog B6 lists them as of v68: 19, 22, 23, 24, 26 A).
- Environment: venv /tmp/claude-0/s/640900173570/scratchpad/venv (pyscf, numpy 2.5.x; no xdist). Suite: `PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 python -m pytest -q -p no:cacheprovider -m "not network and not orca and not slow"` (2326 passed, 14 skipped at 0dda14f). At most 4 quantum runs at once (L-P50). output/ caches are untracked: symlink them into measurement worktrees (L-P51).
- Measurement harnesses (scratchpad): t147/out (13 held-out baseline JSONs), t151 (correlated-weighting arms; qgls*.py patch the engine and must not be run at HEAD, which whitens itself), t153 (engine equivalence, compare.py), t148 (MP2 targets).

