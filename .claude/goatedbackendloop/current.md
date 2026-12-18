# Current task
Task: T-155
Status: building (measuring)
Request: (Q-244 auto-pick, D-296) make the tighter weighting (T-151 arm 1) safe; measure first

## Brief
- Arm 1 weights corrected rows with Sigma = diag(sigma_eff^2) + rho s s off-diagonal (same component), so only ~(1-rho) s^2 stays independent and isotopologue contrasts are trusted ~7x more than today (D-292 keeps the 0.1% relative floor as independent noise). It measured 13-molecule bond RMS 2.07 mA against 2.92 today, but pyrimidine fails (11.70 mA, max|z| 6.6).
- Success: a version of arm 1 that (1) fixes pyrimidine without a reference, (2) keeps the gain on the other 12, (3) keeps widths honest (pooled z rms <= ~1, no |z| > 3), (4) costs no extra quantum work (else flagged), (5) nothing tuned on the held-out set.

## Graph
- N1 · explore · offline: can each molecule's own residuals estimate the independent part (REML)? · after: none · done
- N2 · explore · instrumented arm-1 pyrimidine (t155/qarm1.py: qgls.py + keyed cache + engine weighting off + histories): (a) default stop, (b) no plateau stop (conv_freq 1e-6), (c) started from the shipped answer · after: N1 · running (started 11:40 UTC)
- N3 · build · whichever fix N2 supports, in the engine (opt-in first) · after: N2 · pending
- N4 · verify (independent, mutation pass) · N5 · measure on 13 · N6 · records · pending

## Progress
- N1 (t155/vc.py, vc13.jsonl; no quantum work): at the shipped answers every molecule's REML estimate of the independent part hits its lower bound; projected contrast chi^2 at today's 0.1% is 0.001-1.4 over 5-62 dof. But the reference shows the corrections' real isotopologue-to-isotopologue errors are large where the data cannot see them: formaldehyde A 120 MHz, ketene A 96, thioformaldehyde A 309 (vs rings 0.1-0.6). Those errors are geometry-shaped (H/D shifts in A mimic a structure change), so they vanish into the fitted geometry and no residual-based estimate can find them. The planned per-molecule estimate is refuted: it would pick arm-1 tightness everywhere, including the three molecules arm 1 made worse.
- N1 finding on pyrimidine: arm 1's answer (t151 n85) has a weighted data chi^2 of ~1.0e5 under its own model (contrast RMS 35 MHz, parent A-B 95 vs 210 observed), not a plausible minimum. Every start stopped on the plateau rule ("rank-16 spectral floor", freq RMS 40-45 MHz flat within conv_freq 1 MHz, steps < 1e-3 A), which watches the unweighted MHz RMS, not the weighted objective. Hypothesis: arm 1's pyrimidine failure is an early stop, not bistability (T-152's reading). N2 tests it.

- N1 cont. (t155/chi13.py): arm 1's own weighted data chi^2 at its 13 answers: 0.1-4.8 on twelve, 101,887 on pyrimidine. Pyrimidine's arm-1 answer is a failed fit; at it the parent's in-plane axes are swapped relative to the HF minimum (log: "m-C4H4N2 ... A takes the B correction"), i.e. the fit went through the parent's A = B crossing, where constants sorted by size have a kink.

## Observations
- The planned estimator was refuted offline in minutes (L-20, L-17): what the data cannot see, the data cannot estimate.

## Pending question

## Handoff

## Standing context
- Previous task: T-153 done (D-293): correlated data weighting is the default; 13 held out at HF/6-31G 3.19 -> 2.92 mA bond RMS, widths 7.19 -> 6.69 mA, pooled z rms 0.51.
- User's standing preferences: learnings.md "Stated preferences" (workflow) and D-295 (project: joint QM + spectra method, not an ME engine; no tuning on the validation set; general accuracy).
- Decision page: https://claude.ai/artifact/144eMMauzGEeS3WLmW51Db at v68; its open items are on the page itself (backlog B6 lists them as of v68: 19, 22, 23, 24, 26 A).
- Environment: venv /tmp/claude-0/s/640900173570/scratchpad/venv (pyscf, numpy 2.5.x; no xdist). Suite: `PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 python -m pytest -q -p no:cacheprovider -m "not network and not orca and not slow"` (2251 passed, 14 skipped at 8010796). At most 4 quantum runs at once (L-P50). output/ caches are untracked: symlink them into measurement worktrees (L-P51).
- Measurement harnesses (scratchpad): t147/out (13 held-out baseline JSONs), t151 (correlated-weighting arms; qgls*.py patch the engine and must not be run at HEAD, which whitens itself), t153 (engine equivalence, compare.py), t148 (MP2 targets).

- N1 cont. (t155/chi13.py): arm 1's own weighted data chi^2 at its 13 answers: 0.1-4.8 on twelve, 101,887 on pyrimidine. Pyrimidine's arm-1 answer is a failed fit; at it the parent's in-plane axes are swapped relative to the HF minimum (log: "m-C4H4N2 ... A takes the B correction"), i.e. the fit went through the parent's A = B crossing, where constants sorted by size have a kink.

## Observations
- The two lesson files had used overlapping ids since 2026-11-20 (L-07 .. L-23 in both); a graph edge to L-23 was ambiguous. Renumbered project lessons to L-Pnn.

## Pending question
- Q-244 (asked 11:18 UTC, deadline 11:34 UTC, wake-up trig_015xcpCoUpMszd48kekhdstr): what's next after T-154? 1 (Recommended) B1/N86 make the tighter weighting safe (measure-first: each molecule's independent correction-error part from its own contrasts); 2 B3LYP check of correlated weighting; 3 B2(c) stacked per-call overhead (N89); 4 done for now.

## Handoff
