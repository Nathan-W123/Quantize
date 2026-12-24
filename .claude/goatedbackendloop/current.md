# Current task
Task: T-160
Status: building
Request: (Q-250 auto-pick, D-305) confirm "spread" out of sample: 2-3 new held-out molecules (published r_e^SE + isotopologue constants), transcribed and re-read, then "measurement" vs "spread" at HF and B3LYP with a rule committed first; measure only, no default change

## Brief
- Outcome: a test of "spread" on molecules it was not designed on. The 26 used so far informed the proxy (T-157) and picked the rings (T-159), so they are development evidence (L-P43).
- Candidates: Q-250 named pyridazine, 1,2,3-triazole and glycolaldehyde, but D-226 had already set them aside (pyridazine: only a non-recommended subset passes, and it is now an A2 calibration reference; 1,2,3-triazole: constants only in an AIP supplement the session could not fetch; glycolaldehyde: O-H r_e^SE differs 2.5 mA between methods). D-248's lead: 1H-1,2,4-triazole (2022, 26 isotopologues). So N1 searches first.
- Bar (D-226): r_e^SE <= 0.5 mA at 1 sigma on every bond, isotopologue A0/B0/C0 with sigmas, semirigid, <= 11 atoms, sources open or downloadable here; not among the 26, the calibration-only references (methyl chloride, HCN, H2O2, thiirane, thioketene, three thiadiazoles, HNCS), the pool (acetyl fluoride, fluoroethane, formyl fluoride, fluoroacetylene, HNCO) or A2's pyridazine/benzene.
- Transcription as before (dev/validation_molecules/<name>.py + <name>.numbers.json provenance; downloads each in their own directory, python -I), then an independent re-read.
- Rule: written and committed after the molecules are fixed and before any run.
- RULE (committed before any "measurement" or "spread" run on these three; engine = the commit that adds them, identical to 36e78d2 apart from README, records and the held-out entries; scored by scratchpad t160/sum.py, written with the rule):
  - C(level), for HF/6-31G and for B3LYP/6-31G(d) separately, on furan, cyclopropanone and 1H-1,2,4-triazole: "spread" mean bond RMS at least 10% below "measurement"'s, "spread" better on at least 2 of 3, no |z| > 3 under "spread", pooled z rms (all bonds of the three) <= 1 under "spread", and quantum calls (gradients + Hessians, the three summed) within +10%.
  - Both levels hold: "confirmed out of sample"; Q-250's option 2 (make "spread" the default) goes back to the user as a gate with this evidence, never auto-picked. One level: not confirmed; "spread" stays opt-in and the miss is reported; no default proposal from this test. Neither: stays opt-in; B1(a) records it.
  - Every run counts as it comes out: no engine or setting change between runs; a crash is rerun unchanged; a molecule that cannot finish at a level fails that level. If the re-read (N3) changes a number, the affected molecule is fixed before its first run and the rule is unchanged.
  - Reported, deciding nothing: angle RMS, median width, "measurement"'s z, wall time.

## Graph
- N1 · explore · literature search for candidates passing the bar (subagent) · after: none · done: four pass (furan 2026 JPCA, 44 iso, <= 0.15 mA 1s; cyclopropanone 2026 JACS, 10 iso, <= 0.18; 1H-1,2,4-triazole 2022 JPCA, 26 iso, <= 0.45; oxazole 2026 JPCA, 30 iso, initial/final differ 0.6 mA, kept in reserve), all CCSD(T)/cc-pCVTZ-corrected; downloads in scratchpad dl/ (PMC S3 open-data bucket, Europe PMC XML, NSF PAR); ruled out 2H-1,2,3-triazole (1 mA), cyclopropenone (1 mA), cyclobutenone, propynal, HN3 (constants in an AIP SI)
- N2 · build · transcribe furan, cyclopropanone, triazole_124 (one subagent each, own new files only; registration, tests and README by me after) · after: N1 · done: 44 / 10 / 26 species (triazole [1,3-2H] not scored, as the authors); every builder rebuilds its printed parameters (furan's dependent C3-C4 0.14 mA high from rounding); registered in dev/validation_references.py with tests; 7 of 7 mutations caught (triazole literal 3/5 D, cis/trans swap, digit typo, wrong 13C site, NOT_SCORED dropped, halving forgotten, O-C2 typo); 112 + 241 tests pass
- N3 · verify · independent re-read of every number, one subagent per molecule on its own download; triazole's 3/5 D swap tested adversarially · after: N2 · furan done (664 checks, 0 wrong; one wording fix: 44 observed species weight 1, 10 placeholder slots weight 0), cyclopropanone done (601 checks, 0 wrong; constants' (n) shown to be 1-sigma standard errors, recorded), triazole done (273 checks, 0 wrong; the 3/5 D swap confirmed four ways: rigid offsets, the authors' own CCSD(T) ratios, kappa of the near-oblate [1,3-2H], and Kraitchman coordinates from the constants alone put each C-D deuterium 1.078 A from the other carbon; Fig. 6's dependent R(N4-C5) 1.3171(4) and two angles, read off the figure by me, added with a test). No reference number changed: the runs' worktree (feadfc4) holds the same geometry and constants
- N4 · build · commit the rule · after: N2 · done with this commit (minima started before it on the free CPU; they decide nothing)
- N5 · measure · minima (t160/min, HF then B3LYP, one CPU) then meas/spread at HF and B3LYP (qeng7.py, worktree at this commit) · after: N3, N4 · running since 02:45: HF minima merged; B3LYP furan and cyclopropanone done, triazole running; 3 lanes (t155/lane8.sh, wt160 at feadfc4, jobs t160/jobs.txt), a 4th starts when the minima are merged (t160/after_min.sh); score with t160/sum.py
- N6 · records, wrap-up, next question · after: N5 · pending

## Progress
- HF done (03:45): furan meas 0.721 / spread 1.157 (+60%), cyclopropanone 1.714 / 1.114 (-35%), triazole 4.998 / 3.342 (-33%); mean 2.478 -> 1.871 (-24%), 2/3 better, spread z rms 0.28 (meas 0.28), max|z| 0.64, calls 194 -> 197 (+1.5%): C(hf) holds. Both modes' widths are ~3x the errors here (z rms 0.28): honest but loose.
- B3LYP so far (05:30): furan meas 1.562 / spread 1.325 (-15%), cyclopropanone 1.755 / 1.712 (-2%, angle 0.251 -> 0.071); triazole meas and spread running (started 04:57).
- T-159's three "total" reference runs (decide nothing) paused at 02:45 to free CPUs for T-160, about half done (cache t159/qcache/*_total keeps every quantum call; claims and logs moved to t155/stale6/paused_0245). Resumed at 05:32 on the CPUs T-160 no longer needed (t160/dispatch_total.sh, one-job lanes, at most 4 runs); add them to T-159's record when done.

## Observations
- 12-24: the first three lanes got only the jobs whose minima were ready, so they ended early and left CPUs idle for ~20 min; a dispatcher of one-job lanes (t160/dispatch.sh, at most 4 runs) fixed it. Also lane7.sh is not executable (run it with bash): three resume launches failed at once with "Permission denied" and nothing was claimed.
- 12-24: the triazole paper's 3/5 D labels contradict its own structure (2.4-5.8 % off with them, -0.77 to -0.91 % swapped); the transcriber found it through the rigid-offset check, I reproduced it, and a test now pins it. The generic checks (rigid offsets, shift sites) earn their keep again.

## Pending question

## Handoff

## Standing context
- Previous tasks: T-159 (D-303, D-304) B3LYP rings: spread -25% (2/3), B3LYP 12 -8%; R1 and R2 held, default put to the user (Q-250, auto-picked option 1 = this task); results t155/out6, t159/sum.py; harness t155/qeng7.py + lane7.sh (exact per-run quantum cache, t159/resume.sh). T-158 (D-301, D-302) opt-in "spread": HF -29% (17), B3LYP +8% (9, all water), failed its rule narrowly, stays opt-in; results t155/out6, sum6.py. T-156 (D-299) the floor on the total failed out of sample at HF and B3LYP, default back to "measurement"; T-157 (D-300) the "total" gain is on rings, and the corrections' isotopologue spread estimates the non-shared error. Harness and results: scratchpad t155 (qeng3/4/5.py, out3, out4, sum3/4.py, oz2.py), t157 (prior.py, spread.py, calib.py).
- User's standing preferences: learnings.md "Stated preferences" (workflow) and D-295 (project: joint QM + spectra method, not an ME engine; no tuning on the validation set; general accuracy).
- Decision page: https://claude.ai/artifact/144eMMauzGEeS3WLmW51Db at v68; its open items are on the page itself (backlog B6 lists them as of v68: 19, 22, 23, 24, 26 A).
- Environment: venv /tmp/claude-0/s/640900173570/scratchpad/venv (pyscf, numpy 2.5.x; no xdist). Suite: `PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 python -m pytest -q -p no:cacheprovider -m "not network and not orca and not slow"` (2302 passed, 14 skipped at c3f123d). At most 4 quantum runs at once (L-P50). output/ caches are untracked: symlink them into measurement worktrees (L-P51).
- Measurement harnesses (scratchpad): t147/out (13 held-out baseline JSONs), t151 (correlated-weighting arms; qgls*.py patch the engine and must not be run at HEAD, which whitens itself), t153 (engine equivalence, compare.py), t148 (MP2 targets).

