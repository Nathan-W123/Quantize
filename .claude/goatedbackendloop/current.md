# Current task
Task: T-225
Status: done
Request: Q-317 option 1 (auto-picked 10:44 UTC, D-461): what would the B14 fix (projecting start 1 onto its group) move: every benchmark and shipped-config start's distance from its group, and could any measured answer change? Measurement only.
## Brief
- Benchmark fits start from the cached theory minima (output/theory_geometries_{hf_6-31g,b3lyp_6-31gd}.json) under symmetry auto, built directly with MolecularOptimizer (scripts/accuracy_upgrades_benchmark.py hybrid_fit; scripts/monofluoro_benchmark.py run_fit): no multistart, so a fix in symmetrize_starts cannot reach them.
## Graph
- N1 · explore · distance of 67 cached benchmark starts from their detected group · after: none · done · handoff: median 4.3e-5 A, 21 above 1e-4, 4 above 1e-3 (formaldehyde HF 0.014, B3LYP 0.013; thiirane HF 0.014; ketene B3LYP 0.015 A), but interatomic distances change <= 0.24 mA: the rest is a rigid tilt of the detection frame
- N2 · explore · shipped configs with coordinates (4) · after: none · done · handoff: exactly symmetric (1e-16 A); the SMILES-built ones (benzene, CO2, OCS, SO2, H2CO, water) not reachable offline
- N3 · verify · fit formaldehyde HF, cyclopropanone HF, ketene B3LYP from as-is and projected starts · after: N1 · done · handoff: answers differ 0.0007, 0.0001, 0.074 mA (ketene: a different path)
- N4 · explore · why the moves are large: refine each detected frame · after: N1 · done · handoff: detect_symmetry keeps the first frame within 0.05 A; on-axis noise set formaldehyde's x 0.88 deg out of plane; 4 of 54 starts tilted 0.5-0.9 deg; best-frame distances <= 0.03 mA
- N5 · verify · fits in the detected vs best frame · after: N4 · done · handoff: formaldehyde HF 0.0007, B3LYP 0.0001, ketene B3LYP 0.074 mA (18 vs 11 iterations); folded into dev/start_group_offsets.py (offsets, frames, fit), rerun reproduces
## Progress
- 10:44 Q-317 auto-picked (D-461).
- No verifier: measurement only; the script's three commands were rerun and reproduce the numbers.
## Observations
- The T-222 flag's distance (largest atom move under the fixed-frame projection) is dominated by frame tilt: 0.014 A for formaldehyde's theory minimum whose distances are 0.2 mA from C2v.
## Pending question
- Q-318 (asked 10:56 UTC): what's next? 1. add pyridazine (B5) as a held-out validation molecule (Recommended); 2. fix detect_symmetry's frame choice (the user's call: moves working runs); 3. quantize validate checks a stated group places; 4. Done for now. Deadline 11:12 UTC, wake-up trig_0152i5dEJNVVzKfyp37UxGoC.
- Q-308b (asked 03:11 UTC, re-asked 05:59 and 06:03 UTC, an approval, never auto-picked): delete the stray /t215v folder (108 KB, the T-215 verifier's stubs) and /probes_colarge.log (191 B, a Dec 25 verifier's error log), both outside the project?
## Handoff
