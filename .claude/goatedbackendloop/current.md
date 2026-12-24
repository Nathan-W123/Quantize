# Current task
Task: T-162
Status: done
Request: (Q-253 auto-pick, D-310) measure the level-difference prototype "ldiff" at B3LYP/6-31G(d) on T-161's 15 molecules, HF corrections as the second level; rule committed first; development evidence, no default change

## Brief
- Outcome: whether T-161's HF result (accuracy -52%, widths -66%, honest except ozone) holds at the level where the second-level correction is cheap (HF), i.e. the configuration that could ship.
- Approach: t161/qeng10.py mode "ldiff" at b3lyp (engine wt160, the T-160 commit), longest first, 3 lanes while the last T-159 reference run holds a CPU, then 4. New per-run caches (t159/qcache/b3lyp_<k>_e6_ldiff).
- Baselines: "measurement" t155/out4 (nine small, T-156) and out6 (rings T-159, T-160's three); "spread" out6. The engine's measurement path is unchanged since those runs (later engine commits touch "spread" only).
- Cost: ~15 B3LYP runs, rings 2-3 h each; ~4-5 h wall on 3-4 CPUs.

## Graph
- N1 · plan · rule and scoring script committed before any run · after: none · done
- N2 · verify · 15 B3LYP runs · after: N1 · done: R1, R2, R3 hold (D-311)
- N3 · records, wrap-up, next question (deployment cost and new molecules are the user's call) · after: N2 · done

RULE (B3LYP/6-31G(d), the 15; "ldiff" against "measurement", "spread" reported; t161/sum11.py): R1 honest: pooled z rms over all bonds in [0.6, 1.2] and no molecule with |z| > 3; R2 accuracy: mean bond RMS <= "measurement"'s and better on >= 8 of 15; R3 calls <= +10%. All hold -> "holds in development at B3LYP"; with HF's R1 failure (ozone) the combined record is "holds at B3LYP, fails on ozone at HF". Any failure is recorded as such. Nothing ships from this task; the next step (new molecules, the cost of a second-level correction) goes to the user.

## Progress
- 08:38 Q-253 auto-picked option 1 (D-310).

- 08:50 T-159's last reference run done: B3LYP pyrimidine "total" 1.266 mA (meas 1.423, spread 1.453); the three rings under "total" 1.144 mA mean (thiophene 0.782, thiazole 1.384, pyrimidine 1.266) against meas 2.506 and spread 1.874; reference only ("total" failed out of sample on small molecules, D-299).

- B3LYP (t161/sum11.py): mean bond meas 1.327 / spread 1.216 / ldiff 1.061 mA; better than meas on 10/15; median width 3.22 / 2.85 / 1.96; pooled z rms 0.49 / 0.48 / 0.63; max|z| 1.37 / 1.34 / 1.80 (thioformaldehyde); calls 617 / 621 / 626; |z|<1 on 95 / 96 / 91% of 81 bonds. RULE holds. Rings gain (thiazole 4.13 -> 1.48, thiophene 1.97 -> 0.85, furan 1.56 -> 0.80, triazole 1.24 -> 0.77, pyrimidine 1.42 -> 1.29); small molecules lose (formaldehyde 0.36 -> 0.80, thioformaldehyde 0.55 -> 1.06, water 0.07 -> 0.34, formic acid 0.96 -> 1.25, ozone 0.18 -> 0.28); median ratio 0.97, geometric mean 1.01. Patch active in all 15 (logs10/*.ldiff).

## Observations
- Quoted thiophene's baselines from memory mid-run (1.41/0.88; file 1.97/1.51); corrected after scoring (L-13).

## Pending question
- Q-254 (asked 13:26 UTC, deadline 13:42, wake-up trig_01611AiMygQ8emC8aYggnR8n; oxazole data not yet in the repo): what next? 1 (Recommended) out-of-sample test at B3LYP on new held-out molecules (oxazole in reserve, others from B5), HF corrections as the second level, rule committed first, harness only. 2 build it as an opt-in engine mode that computes the HF correction itself (no default change; the extra Hessians are the cost). 3 a term for the error both levels share (the five small molecules that got worse), on replays first. 4 Done for now.

## Handoff

## Standing context
- Previous tasks: T-161 (D-307..D-309) widths loose because the data are underweighted (the independent part ~5x the realised non-shared error; the prior then holds 35-86% of each width); the HF-minus-B3LYP correction difference sizes it (median ratio ~1; t161/levels.py, verified t161/verify/); harness prototype "ldiff" (t161/qeng10.py, ldiff.json) at HF on 15: mean bond 2.73 -> 1.31 mA, width 6.3 -> 2.2, z rms 0.84, ozone |z| 3.33 failed R1, not shipped (sum10.py); width-budget replay harness t161/qeng8.py/qeng9.py, agg9.py. T-160 (D-305, D-306) three new held-out molecules (furan, cyclopropanone, 1H-1,2,4-triazole); "spread" HF -24% (2/3), B3LYP -8% (3/3), short of its 10% bar: not confirmed, stays opt-in; results t155/out6 (hf/b3lyp_{furan,cyclopropanone,triazole_124}_e6_{meas,spread}), t160/sum.py. T-159 (D-303, D-304) B3LYP rings: spread -25% (2/3), B3LYP 12 -8%; R1 and R2 held, default put to the user (Q-250, auto-picked option 1 = this task); results t155/out6, t159/sum.py; harness t155/qeng7.py + lane7.sh (exact per-run quantum cache, t159/resume.sh). T-158 (D-301, D-302) opt-in "spread": HF -29% (17), B3LYP +8% (9, all water), failed its rule narrowly, stays opt-in; results t155/out6, sum6.py. T-156 (D-299) the floor on the total failed out of sample at HF and B3LYP, default back to "measurement"; T-157 (D-300) the "total" gain is on rings, and the corrections' isotopologue spread estimates the non-shared error. Harness and results: scratchpad t155 (qeng3/4/5.py, out3, out4, sum3/4.py, oz2.py), t157 (prior.py, spread.py, calib.py).
- User's standing preferences: learnings.md "Stated preferences" (workflow) and D-295 (project: joint QM + spectra method, not an ME engine; no tuning on the validation set; general accuracy).
- Decision page: https://claude.ai/artifact/144eMMauzGEeS3WLmW51Db at v68; its open items are on the page itself (backlog B6 lists them as of v68: 19, 22, 23, 24, 26 A).
- Environment: venv /tmp/claude-0/s/640900173570/scratchpad/venv (pyscf, numpy 2.5.x; no xdist). Suite: `PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 python -m pytest -q -p no:cacheprovider -m "not network and not orca and not slow"` (2326 passed, 14 skipped at 0dda14f). At most 4 quantum runs at once (L-P50). output/ caches are untracked: symlink them into measurement worktrees (L-P51).
- Measurement harnesses (scratchpad): t147/out (13 held-out baseline JSONs), t151 (correlated-weighting arms; qgls*.py patch the engine and must not be run at HEAD, which whitens itself), t153 (engine equivalence, compare.py), t148 (MP2 targets).

