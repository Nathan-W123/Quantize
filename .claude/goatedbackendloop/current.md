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

## Graph
- N1 · explore · literature search for candidates passing the bar (subagent) · after: none · done: four pass (furan 2026 JPCA, 44 iso, <= 0.15 mA 1s; cyclopropanone 2026 JACS, 10 iso, <= 0.18; 1H-1,2,4-triazole 2022 JPCA, 26 iso, <= 0.45; oxazole 2026 JPCA, 30 iso, initial/final differ 0.6 mA, kept in reserve), all CCSD(T)/cc-pCVTZ-corrected; downloads in scratchpad dl/ (PMC S3 open-data bucket, Europe PMC XML, NSF PAR); ruled out 2H-1,2,3-triazole (1 mA), cyclopropenone (1 mA), cyclobutenone, propynal, HN3 (constants in an AIP SI)
- N2 · build · transcribe furan, cyclopropanone, triazole_124 (one subagent each, own new files only; registration, tests and README by me after) · after: N1 · running since ~02:20
- N3 · verify · independent re-read of every number (subagent) · after: N2 · pending
- N4 · build · commit the rule · after: N3 · pending
- N5 · measure · minima, then meas/spread at HF and B3LYP (qeng7.py, 4 lanes) · after: N4 · pending
- N6 · records, wrap-up, next question · after: N5 · pending

## Progress
- T-159's three "total" reference runs still running (t155/out6, b3lyp_<ring>_e6_total.json); add them to T-159's record when done.

## Observations

## Pending question

## Handoff

## Standing context
- Previous tasks: T-159 (D-303, D-304) B3LYP rings: spread -25% (2/3), B3LYP 12 -8%; R1 and R2 held, default put to the user (Q-250, auto-picked option 1 = this task); results t155/out6, t159/sum.py; harness t155/qeng7.py + lane7.sh (exact per-run quantum cache, t159/resume.sh). T-158 (D-301, D-302) opt-in "spread": HF -29% (17), B3LYP +8% (9, all water), failed its rule narrowly, stays opt-in; results t155/out6, sum6.py. T-156 (D-299) the floor on the total failed out of sample at HF and B3LYP, default back to "measurement"; T-157 (D-300) the "total" gain is on rings, and the corrections' isotopologue spread estimates the non-shared error. Harness and results: scratchpad t155 (qeng3/4/5.py, out3, out4, sum3/4.py, oz2.py), t157 (prior.py, spread.py, calib.py).
- User's standing preferences: learnings.md "Stated preferences" (workflow) and D-295 (project: joint QM + spectra method, not an ME engine; no tuning on the validation set; general accuracy).
- Decision page: https://claude.ai/artifact/144eMMauzGEeS3WLmW51Db at v68; its open items are on the page itself (backlog B6 lists them as of v68: 19, 22, 23, 24, 26 A).
- Environment: venv /tmp/claude-0/s/640900173570/scratchpad/venv (pyscf, numpy 2.5.x; no xdist). Suite: `PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 python -m pytest -q -p no:cacheprovider -m "not network and not orca and not slow"` (2302 passed, 14 skipped at c3f123d). At most 4 quantum runs at once (L-P50). output/ caches are untracked: symlink them into measurement worktrees (L-P51).
- Measurement harnesses (scratchpad): t147/out (13 held-out baseline JSONs), t151 (correlated-weighting arms; qgls*.py patch the engine and must not be run at HEAD, which whitens itself), t153 (engine equivalence, compare.py), t148 (MP2 targets).

