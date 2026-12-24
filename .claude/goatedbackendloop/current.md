# Current task
Task: T-163
Status: done
Request: (Q-254 auto-pick, D-312) out-of-sample test of the level-difference prototype "ldiff" at B3LYP/6-31G(d), HF corrections as the second level, on molecules that did not choose it; harness only; rule first; no default change

## Brief
- Outcome: whether T-162's B3LYP result holds on molecules the estimator never saw.
- Set O: aziridine, acrolein, pyridine (validation entries; HF "measurement" runs and correction tables in t155 out3/logs3; no B3LYP run so far) and oxazole (to be transcribed from the 2026 J. Phys. Chem. A oxazole paper (30 isotopologues; downloads in scratchpad dl/oxazole: epmc_full.xml, s3_si_001.pdf, si1.txt), re-read independently; joins O only if the re-read finds nothing wrong). Not benzene or maleic anhydride (cost).
- Per molecule: (1) B3LYP "measurement" run (t163/qeng10.py meas, engine wt160; oxazole: a new worktree with its entry, HF "measurement" too); (2) its non-shared HF-minus-B3LYP correction difference per constant type (t161/levels.py logic) into t163/ldiff.json; (3) B3LYP "ldiff" run, its quantum cache seeded from (1)'s (same coordinates give the same results; calls are counted before the cache, so R3 is unaffected).
- Cost: 3-4 molecules x 2 B3LYP runs; pyridine the longest (several hours each).

## Graph
- N1 · plan · rule and scoring committed before any run · after: none · done
- N2 · verify · B3LYP "measurement" runs: aziridine, acrolein, pyridine · after: N1 · done
- N3 · build · transcribe oxazole (subagent, new files only) · after: N1 · done: Esselman et al. 2026 JPCA 130, 3623, PMC13158917; Table 5 reSE(final) recommended, 13 independent + 3 dependent, 2-sigma (Fig. 9/10 captions, text); 30 species, 27 scored (3 had only C0'' in the authors' fit); its checks: builder reproduces all 16 to print, rigid offsets -0.71..-0.86% smooth, shift test passes, 90/90 values re-read on renders; initial->final moves C2-N +0.6 mA
- N4 · verify · independent re-read of oxazole (subagent) · after: N3 · done: 0 wrong (90/90 constants on its own extraction, renders and the authors' SPFIT outputs; 30/30 sites against the fit's mass lines and by shift tests; all 16 structure values and the builder; the 3 unscored species supported by text, Table 3 note d and zero weights). Cosmetic only: parent label style, the constants' level could note they are SPFIT 1-sigma standard errors, the dependent-angle test sits 0.000457 deg inside its 0.0005 rounding bound
- N5 · build · register oxazole + tests; worktree wt163; its HF and B3LYP "measurement" runs · after: N4 · registration and test written (118 passed, 1 skipped; mutants: two structure values, NOT_SCORED, a wrong 13C site each fail it; a no-op control passes), committed pending the re-read; the re-read passed: oxazole joins O; worktree wt163 at 3ddb351 (engine identical to wt160: no diff under .github/, dev/pyscf_backend.py, scripts/); B3LYP "measurement" for oxazole launched ~14:25 on the fourth CPU; its HF run follows when a CPU frees
- N6 · verify · level differences, then B3LYP "ldiff" runs · after: N2 (N5 for oxazole) · done: R2, R3 hold; R1 fails low (z rms 0.40): not met (D-313)
- N7 · score, records, wrap-up, next question · after: N6 · done

RULE (B3LYP/6-31G(d), set O as finally run; "ldiff" against "measurement", both from this task's runs; t163/score.py): R1 honest: pooled z rms over all bonds of O in [0.6, 1.2] and no molecule with |z| > 3; R2 accuracy: mean bond RMS <= "measurement"'s and better on at least half of O; R3 calls <= +10%. All hold -> "holds out of sample on these n" (an engine mode and its second-level cost stay the user's call); any failure is recorded as it stands; nothing ships from this task.

## Progress
- 13:42 Q-254 auto-picked option 1 (D-312).
- ~13:55 B3LYP "measurement" runs launched: pyridine, acrolein, aziridine (t163/run.sh, wt160). Oxazole transcription subagent started (new files only).
- t163/levels2.py (the level difference, last correction table of each log) reproduces t161/ldiff.json exactly for all 15 (L-P04); HF tables for aziridine (21 rows), acrolein (27), pyridine (81) parse from t155/logs3.

- 14:26 dispatcher t163/dispatch.sh (chains HF oxazole, then per molecule levels2.py -> seeded cache -> B3LYP ldiff). Baselines: B3LYP aziridine 1.282 mA; HF oxazole 2.832 mA. Aziridine level difference A 12.8, B 11.5, C 1.09 MHz.
- 14:43 aziridine's ldiff run crashed at its first weighting call: the copied harness still wrote its check file to logs10/ (absent in t163). Fixed to $QLOG; relaunched; check file shows 21 of 21 rows raised. The crashed run's cached calls are exact and kept.

- Results so far (t163/score.py): aziridine meas 1.282 -> ldiff 0.789 mA (width 3.96 -> 3.39, max|z| 0.38; cache seeded: 43 of 52 calls hit, 215 s); acrolein 1.913 -> 1.134 (width 5.11 -> 3.14; level difference A 7.0, B 0.13, C 0.13 MHz); oxazole 2.007 -> 0.880 (5.18 -> 3.09; calls 57 -> 62; 54 of 81 rows raised). Three of four: mean 1.734 -> 0.934 mA, z rms 0.38 -> 0.31 (below R1's 0.6), calls +3%. Pyridine's B3LYP baseline 2.5 h in at 16:30 (26 calls cached).

- 16:48 pyridine's B3LYP baseline at ~5 min per Hessian (32 calls cached): ~2.5 h to go, then its ldiff run. On the three idle CPUs, report-only (not part of the rule): HF "ldiff" for aziridine, acrolein, oxazole against their HF baselines (t155 e3 for the first two, t163 for oxazole), since HF is where T-161 failed.

- HF report-only (vs HF baselines): aziridine 0.736 -> 0.965 mA (worse), acrolein 1.809 -> 0.542, oxazole 2.832 -> 1.558; max|z| 0.53 / 0.30 / 0.78.

- FINAL (t163/score.py, n=4): meas mean bond 1.645 / ldiff 0.996 mA; better on 4/4 (pyridine 1.380 -> 1.182, 81 of 81 rows raised); median width 4.53 / 3.11; pooled z rms 0.39 / 0.40; max|z| 0.72 / 0.85; calls 238 / 249. RULE: R1 False (0.40 < 0.6), R2 True, R3 True -> does not hold.

- Full suite after adding oxazole: 2336 passed, 21 skipped, exit 0 (t163/suite.txt; 7 min).

## Observations
- Skipped T-161's smoke test (a fast molecule first) when copying the harness to t163; a hard-coded path crashed the first ldiff run 4 min in. Cost: minutes, not hours, because the cache kept its calls (L-P04 applies to copies too).

## Pending question
- Q-255 (asked 19:50 UTC, deadline 20:06, wake-up trig_01WG4n8CZbuPiKQVkD9z3ScD): what next? 1 (Recommended) test a much cheaper second level (HF/STO-3G corrections against B3LYP) as the level-difference estimate on the 19 molecules, measurement only, rule first: if it matches HF's, the gain costs ~1-2% instead of up to ~16%. 2 build the HF-second-level mode into the engine as an opt-in setting (up to ~16% more time on B3LYP runs when on; no default change) - a trade, the user's call, never auto-picked. 3 why the widths stay ~2.5x the errors (the prior's share), replays first. 4 Done for now.

## Handoff

## Standing context
- Previous tasks: T-162 (D-310, D-311) "ldiff" at B3LYP on the 15 holds its rule: mean bond 1.33 -> 1.06 mA (better on 10; rings gain, five small molecules lose, median ratio 0.97), width 3.2 -> 2.0, z rms 0.63, max|z| 1.8, calls +1.5% (t161/sum11.py, out10). T-161 (D-307..D-309) widths loose because the data are underweighted (the independent part ~5x the realised non-shared error; the prior then holds 35-86% of each width); the HF-minus-B3LYP correction difference sizes it (median ratio ~1; t161/levels.py, verified t161/verify/); harness prototype "ldiff" (t161/qeng10.py, ldiff.json) at HF on 15: mean bond 2.73 -> 1.31 mA, width 6.3 -> 2.2, z rms 0.84, ozone |z| 3.33 failed R1, not shipped (sum10.py); width-budget replay harness t161/qeng8.py/qeng9.py, agg9.py. T-160 (D-305, D-306) three new held-out molecules (furan, cyclopropanone, 1H-1,2,4-triazole); "spread" HF -24% (2/3), B3LYP -8% (3/3), short of its 10% bar: not confirmed, stays opt-in; results t155/out6 (hf/b3lyp_{furan,cyclopropanone,triazole_124}_e6_{meas,spread}), t160/sum.py. T-159 (D-303, D-304) B3LYP rings: spread -25% (2/3), B3LYP 12 -8%; R1 and R2 held, default put to the user (Q-250, auto-picked option 1 = this task); results t155/out6, t159/sum.py; harness t155/qeng7.py + lane7.sh (exact per-run quantum cache, t159/resume.sh). T-158 (D-301, D-302) opt-in "spread": HF -29% (17), B3LYP +8% (9, all water), failed its rule narrowly, stays opt-in; results t155/out6, sum6.py. T-156 (D-299) the floor on the total failed out of sample at HF and B3LYP, default back to "measurement"; T-157 (D-300) the "total" gain is on rings, and the corrections' isotopologue spread estimates the non-shared error. Harness and results: scratchpad t155 (qeng3/4/5.py, out3, out4, sum3/4.py, oz2.py), t157 (prior.py, spread.py, calib.py).
- User's standing preferences: learnings.md "Stated preferences" (workflow) and D-295 (project: joint QM + spectra method, not an ME engine; no tuning on the validation set; general accuracy).
- Decision page: https://claude.ai/artifact/144eMMauzGEeS3WLmW51Db at v68; its open items are on the page itself (backlog B6 lists them as of v68: 19, 22, 23, 24, 26 A).
- Environment: venv /tmp/claude-0/s/640900173570/scratchpad/venv (pyscf, numpy 2.5.x; no xdist). Suite: `PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 python -m pytest -q -p no:cacheprovider -m "not network and not orca and not slow"` (2326 passed, 14 skipped at 0dda14f). At most 4 quantum runs at once (L-P50). output/ caches are untracked: symlink them into measurement worktrees (L-P51).
- Measurement harnesses (scratchpad): t147/out (13 held-out baseline JSONs), t151 (correlated-weighting arms; qgls*.py patch the engine and must not be run at HEAD, which whitens itself), t153 (engine equivalence, compare.py), t148 (MP2 targets).

