# Current task
Task: T-156
Status: done
Request: (Q-245 auto-pick, D-298) out-of-sample check of D-297 (floor on the total); measure only

## Brief
- D-297 chose the floor placement on the 13 held-out molecules at HF/6-31G. Check it where it was not chosen: other molecules, and another theory level.
- Set: HF/6-31G on the four benchmark-pool molecules with r_e references and isotopologue data (vinyl fluoride, chlorofluoromethane, water, ozone: bond-offset calibration members, so in-sample for the offsets but not for the weighting choice); B3LYP/6-31G(d) on those four plus the five held-out molecules with cached B3LYP minima (formaldehyde, formic acid, ketene, SO2, thioformaldehyde). The rings need uncached B3LYP minima (hours each): later, if wanted. The calibration-only molecules have no isotopologue data; the five r_s-reference pool rows are too coarse to judge mA differences.
- Rule, fixed before any run (committed 16:08:58 UTC in 7c17a12; first output 16:10:43): raise D-297 with the user if, at either level separately, "total" has a mean bond RMS more than 10% above "measurement", or a pooled z rms above 1, or any |z| > 3. Otherwise D-297 stands and the numbers are reported. The set is small (4 + 9 molecules); a pass is weak evidence, a fail is a strong signal.

## Graph
- N1 · plan · inventory and rule · done
- N2 · measure · t155/qeng4.py (qeng3 at a chosen level) via lane4.sh, worktree wt156 at c9df022: HF x4 molecules x2 placements, then B3LYP x9 x2 · after: N1 · done · handoff: rule fails at both levels; out4, sum4.py
- N3 · gate · Q-246: what to do with the D-297 default · after: N2 · done · handoff: auto-picked option 1 at 17:22 UTC (D-299)
- N4 · build · default back to "measurement" (quantize.py, spectral.py, run_generic comment, README, the default test), D-299 · after: N3 · done · handoff: water and ozone HF with the key unset reproduce the "measurement" runs bit for bit (t155/qeng5.py); suite 2274 passed, 14 skipped (commit 18c0366)
- N5 · records, wrap-up, what's next · after: N4 · done · handoff: D-299, B1 rewritten, L-P43 validated, L-24 tightened; Q-247 asked

## Progress
- HF/6-31G done 16:12 (bond RMS mA, meas -> total): CH2ClF 1.962 -> 1.844; ozone 2.831 (|z| 2.67) -> 4.367 (|z| 4.57); vinyl fluoride 1.255 -> 0.559; water 0.516 -> 0.714. Mean 1.641 -> 1.871 (+14%). RULE FAILS at HF (mean > +10% and ozone |z| > 3), so D-297 goes to the user (Q-246) once B3LYP is in.
- Ozone diagnosis (t155/oz.py, applied minus reference-implied vib correction, MHz): common offset A +182, B +60, C +59; spread across isotopologues A 31.6, B 5.65, C 3.60, against the total-floor independent part (~0.1% floor: B 12.6, C 11.2 vs sigma_eff 33.7, 27.3). The isotopologue-to-isotopologue part of the correction error is not shared at rho = 0.99, and "total" leaves it almost no independent variance. This is the N1 risk of D-292 showing up out of sample. Water: A spread 2326 MHz on 2 isotopologues (s 9118). Vinyl fluoride, CH2ClF: small spreads.
- Mechanism check, all 17 HF molecules (t155/oz2.py): ratio of the isotopologue spread of the correction error to the modelled non-shared part sqrt(1-rho)*s. Mostly < 1 (the model is conservative). Above 1: ozone B 1.68 C 1.32, water A 2.55 B 1.46 (both lost under "total"), ketene A 1.25 (lost slightly), thioformaldehyde A 2.17 (gained). Supports the mechanism but does not separate winners from losers cleanly; the ratio needs the reference, so it is not a runtime guard.
- B3LYP/6-31G(d) x9 x2 done 17:06 (t155/sum4.py b3lyp; bond RMS mA, meas -> total): CH2ClF 3.080 -> 2.973; formaldehyde 0.364 -> 0.856; formic acid 0.958 -> 1.202; ketene 1.247 -> 1.115; ozone 0.177 -> 2.069 (|z| 3.24); SO2 0.720 -> 0.651; thioformaldehyde 0.552 -> 1.135; vinyl fluoride 0.659 -> 0.638; water 0.072 -> 0.317. Mean 0.870 -> 1.217 (+40%); angle 0.184 -> 0.135 deg; pooled z rms 0.46 -> 1.31; |z| > 3: 0 -> 2. RULE FAILS at B3LYP on all three conditions. Quantum calls and seconds unchanged.
- Out of sample (everything except the HF 13 that D-297 was chosen on, 13 runs): meas 1.107 vs total 1.418 mA mean. Including the HF 13: total 1.335 vs meas 2.017. The D-297 gain does not carry outside the set it was chosen on.

## Observations
- The pre-registered rule made the decision mechanical: it failed at HF on all three conditions and at B3LYP on all three; no molecule-by-molecule reading was needed (L-24).
- The rule's timestamp in this file had been guessed ("16:20"); the commit time (16:08:58) is what proves it came first. L-24 tightened.
- The level matters: at B3LYP the "measurement" placement is already good (0.87 mA over nine) and "total" hurts bonds; at HF on the 13, "total" helped a lot. A weighting gain measured at one level can be compensating for that level's prior (backlog B1a).

## Pending question
- Q-247 (asked 17:28 UTC, deadline 17:44 UTC, wake-up trig_01EtQzk5LcGNKrVH2TCXH3dm): what next? 1 (Recommended) B1a measure only: why "total" helps at HF on the 13 and hurts at B3LYP / out of sample (compensating for the HF prior?) and whether the non-shared correction error can be estimated without a reference; 2 B3LYP baseline of the shipped default on the rest of the 13 (ring minima uncached, hours each); 3 B1b stall guard and Hessian schedule on the weighted residual; 4 Done for now. Recommended: 1.

## Handoff

## Standing context
- Previous task: T-155 done (D-297): plateau stop on the weighted residual; floor on the total by default; 13 held out at HF/6-31G 2.93 -> 1.25 mA, widths 6.7 -> 2.4 mA, pooled z rms 0.66. Harness and results: scratchpad t155 (qeng3.py, out3, sum3.py).
- User's standing preferences: learnings.md "Stated preferences" (workflow) and D-295 (project: joint QM + spectra method, not an ME engine; no tuning on the validation set; general accuracy).
- Decision page: https://claude.ai/artifact/144eMMauzGEeS3WLmW51Db at v68; its open items are on the page itself (backlog B6 lists them as of v68: 19, 22, 23, 24, 26 A).
- Environment: venv /tmp/claude-0/s/640900173570/scratchpad/venv (pyscf, numpy 2.5.x; no xdist). Suite: `PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 python -m pytest -q -p no:cacheprovider -m "not network and not orca and not slow"` (2251 passed, 14 skipped at 8010796). At most 4 quantum runs at once (L-P50). output/ caches are untracked: symlink them into measurement worktrees (L-P51).
- Measurement harnesses (scratchpad): t147/out (13 held-out baseline JSONs), t151 (correlated-weighting arms; qgls*.py patch the engine and must not be run at HEAD, which whitens itself), t153 (engine equivalence, compare.py), t148 (MP2 targets).

