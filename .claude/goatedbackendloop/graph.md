# goatedbackendloop context graph
Started 2026-11-20. Consolidated 2026-12-29 (224 -> 72 lines; T-200..T-229 folded into their components, their task edges dropped, governs edges kept and merged by target; L-P61 merged into L-P47). Consolidated 2026-12-27 (197 lines; T-180..T-199 folded into their components, their task edges dropped, governs edges kept). Consolidated 2026-12-26 (156 lines; T-166..T-179 folded into their components, their task edges dropped, governs edges kept). Consolidated 2026-12-25 (216 lines; T-144..T-165 folded into their components, their task edges dropped, governs edges kept). Consolidated 2026-12-18 (472 -> ~110 lines): tasks before T-144 are folded into the components they touched (each component's "history" lists them; their details are in decisions.md and git history); edges kept are component dependencies, governing decisions still in force, lessons' scope, and tasks from T-144 on. Lesson ids: L-nn = workflow reference (learnings.md), L-Pnn = this project (lessons.md).

## Components
- C:joint-optimizer · hybrid joint fit (spectral residuals + quantum prior), steps, termination, data weighting (correlated rows since D-292), distortion rows · .github/backend/quantize.py (MolecularOptimizer), .github/backend/spectral/spectral.py (SpectralEngine.stacked, weighting_covariance), .github/backend/spectral/SVD.py · history: T-04, T-71, T-113, T-135, T-136, T-137, T-139..T-141 (polish, plateau stop), T-144, T-151, T-152, T-153, T-155, T-156, T-158, T-161, T-162, T-191, T-192, T-193, T-195, T-197, T-198, T-199, T-203, T-204
- C:quantum-prior · calibrated alpha_q on the rigid-projected Hessian, prior target, bond-width match · quantize.py (_project_quantum_terms, quantum_prior_weight), SVD.py (_calibrated_alpha_q) · history: T-06, T-82, T-85, T-86, T-98, T-100, T-101, T-104, T-106, T-107
- C:chi2-rescale · sigma rescaling by reduced chi2, floored at the model-error part; Birge on correlated rows · quantize.py run(), SpectralEngine.scale_sigma · history: T-03, T-153, T-155, T-158
- C:bond-offsets · bond-class offsets (surface tilt in quantize run, D-274), prior widths, opt-in MP2 tilt targets · .github/backend/spectral/bond_offsets.py, bond_offset_tilt.py, prior_widths.py, data/bond_offsets_by_level.json · history: T-06..T-08, T-78, T-82, T-85, T-107, T-115..T-118, T-121, T-123, T-144, T-145, T-147, T-148, T-149, T-150, T-177, T-188, T-189
- C:correction-tables · rovibrational corrections, harmonic alpha held at the correction level's minimum (D-182), axis assignment (D-291) · .github/backend/spectral/correction_models.py, rovib_tables.py, harmonic_alpha.py · history: T-05, T-14, T-91, T-93, T-94, T-97, T-99, T-102, T-109..T-112, T-150, T-158, T-181, T-182, T-183, T-186, T-187, T-188, T-201, T-202, T-205, T-206, T-207, T-211, T-230, T-231
- C:references · benchmark molecules, constants, r_e / r_e^SE references, calibration-only pool members · dev/monofluoro_references.py · history: T-02, T-07, T-09, T-10, T-75, T-77, T-88, T-90, T-92, T-94..T-96, T-145, T-160
- C:benchmark · accuracy-upgrades benchmark, archived rows, shape column · scripts/accuracy_upgrades_benchmark.py, reports/accuracy_upgrades/ · history: T-01, T-07, T-11..T-14, T-78, T-79, T-100, T-101, T-119, T-134, T-136, T-145, T-159, T-189, T-190, T-202, T-225
- C:cli-config · CLI, config validation, builder, runner · .github/runner/ · history: T-05, T-72, T-81, T-84..T-86, T-89, T-91, T-93, T-95, T-99, T-105, T-144, T-146, T-149, T-153, T-155, T-156, T-158, T-181, T-182, T-183, T-188, T-193, T-194, T-195, T-197, T-198, T-199, T-200, T-205, T-206, T-208, T-209, T-218, T-219, T-220, T-222, T-224, T-227, T-228, T-229
- C:readme · results tables and claims · README.md · history: T-01, T-07, T-08, T-14, T-75, T-79, T-85, T-91, T-92, T-99, T-103, T-112, T-114, T-144, T-145, T-146, T-152, T-153, T-155, T-156, T-158, T-159, T-160, T-161, T-162, T-163, T-164, T-165, T-166, T-167, T-168, T-169, T-170, T-171, T-172, T-173, T-174
- C:electronic-g · rotational g-tensor for the electronic correction: London-orbital HF magnetizability from core pyscf, pyscf-properties if installed · .github/backend/spectral/electronic_g.py · history: T-173, T-173, T-174
- C:validation · held-out validation set (r_e^SE, never pooled): eighteen molecules (oxazole, T-163; hydrazoic acid, T-179); validation tests · dev/validation_references.py, dev/validation_molecules/ · history: T-114, T-120, T-132, T-133, T-160, T-163, T-179, T-179, T-226
- C:uncertainty · Laplace posterior, exact-curvature correction, systematic covariance, bootstrap and gate · quantize.py (laplace_approximation, _systematic_covariance), .github/backend/uncertainty/ · history: T-71, T-77, T-81, T-83, T-84, T-89, T-161 (width budget), T-162, T-144, T-146, T-147, T-151, T-153, T-155, T-156, T-158, T-161, T-162, T-163, T-164, T-165, T-166, T-167, T-168, T-169, T-170, T-171, T-172, T-173, T-176, T-178, T-179, T-180, T-205
- C:multistart · starts, shared start symmetry, per-start Hessian refresh, selection, held-table first assignment · .github/backend/multistart.py, runner/run_generic.py · history: T-87, T-89, T-91, T-140, T-141, T-144, T-146, T-191, T-192, T-193, T-194, T-195, T-196, T-198, T-199, T-200, T-206, T-221, T-222, T-228
- C:symmetry · point-group detection, stated-group placement (unweighted coordinate-spread frame), projection · .github/backend/symmetry.py · history: T-223, T-224, T-225, T-227
- C:internal-coords · internal-coordinate step, dihedral auto, reach rule · quantize.py (_resolve_ic_dihedrals), .github/backend/internal/ · history: T-76, T-81, T-83

## Tasks
- T-01 .. T-229 · folded into the components above (T-01..T-143 on 2026-12-18, T-144..T-165 on 2026-12-25, T-166..T-179 on 2026-12-26, T-180..T-199 on 2026-12-27, T-200..T-229 on 2026-12-29) · done
- T-230 · opt-in use_builtin_bob: zero_centred (D-391 arm C); unknown text refused · 2026-12-28 · done
- T-231 · BOB default / false / zero_centred measured under the engine default: no measurable effect (held-out ten and all 19) · 2026-12-29 · done (OOS three still running)
- T-232 · validate and run share the bond-offset tilt check; opt-in output.cache_dir for the MP2 reference minimum · 2026-12-29 · done

## Edges
- C:quantum-prior --depends-on--> C:joint-optimizer · 2026-11-20
- C:bond-offsets --depends-on--> C:references · 2026-11-20
- C:benchmark --depends-on--> C:bond-offsets, C:correction-tables · 2026-11-20
- C:cli-config --depends-on--> C:correction-tables · 2026-11-20
- C:validation --depends-on--> C:references · 2026-12-02
- C:bond-offsets --never-pools--> C:validation · 2026-12-02 (D-154/D-155)
- C:multistart --depends-on--> C:bond-offsets · 2026-12-17 (the tilt is set up once per run, after the held corrections)
- C:multistart --depends-on--> C:correction-tables · 2026-12-18 (held_assignment_coords)
- D-29, D-36, D-37, D-38, D-396 --governs--> C:benchmark · 2026-11-20 .. 2026-12-27
- D-32, D-35 --governs--> C:references · 2026-11-20
- D-33 --governs--> C:quantum-prior, C:bond-offsets · 2026-11-20
- D-35, D-38, D-43, D-45, D-160, D-283, D-285, D-364 --governs--> C:bond-offsets · 2026-11-26 .. 2026-12-25
- D-50, D-287, D-376, D-379, D-393, D-421, D-423, D-469 --governs--> C:correction-tables · 2026-11-20 .. 2026-12-29
- D-145, D-165, D-309, D-311, D-313, D-315, D-318, D-321, D-324, D-327, D-330, D-332, D-336, D-339 --governs--> C:uncertainty · 2026-11-26 .. 2026-12-25
- D-146, D-148, D-279, D-293, D-405, D-407, D-409, D-411, D-457, D-458, D-464 --governs--> C:multistart · 2026-11-23 .. 2026-12-28
- D-147, D-163 --governs--> C:internal-coords · 2026-11-26
- D-274 --governs--> C:bond-offsets, C:multistart, C:cli-config · 2026-12-17
- D-276 --governs--> C:bond-offsets, C:references · 2026-12-17
- L-P50, L-P03 --applies-to--> C:benchmark · 2026-12-17
- D-281 --governs--> C:bond-offsets, C:uncertainty · 2026-12-17
- L-P32 --applies-to--> C:joint-optimizer · 2026-12-18
- D-289, D-292, D-293, D-401, D-403, D-425 --governs--> C:joint-optimizer · 2026-12-18 .. 2026-12-27
- D-291 --governs--> C:correction-tables, C:joint-optimizer · 2026-12-18 (amended by D-293)
- D-293 --supersedes--> D-291 · 2026-12-18 (amends: first assignment at the first start)
- D-297, D-299, D-302, D-304, D-306 --governs--> C:joint-optimizer, C:uncertainty · 2026-12-18 .. 2026-12-24
- L-P22 --applies-to--> C:joint-optimizer · 2026-12-18
- D-299 --supersedes--> D-297 · 2026-12-18 (the "total" default only; the weighted plateau stop stands)
- L-P12 --applies-to--> C:benchmark · 2026-12-18
- L-P57 --applies-to--> C:uncertainty, C:correction-tables · 2026-12-24
- D-343 --supersedes--> D-342 · 2026-12-25
- D-343, D-351, D-358 --governs--> C:electronic-g · 2026-12-25
- L-26 --applies-to--> C:electronic-g · 2026-12-25
- L-P60 --applies-to--> C:electronic-g · 2026-12-25
- D-385 --governs--> C:correction-tables · 2026-12-26 (BOB default noted, unchanged)
- D-388 --governs--> C:correction-tables, C:cli-config · 2026-12-26 (use_builtin_bob default: user decision)
- D-391, D-466 --governs--> C:correction-tables, C:cli-config · 2026-12-27 .. 2026-12-28
- D-413, D-454, D-455, D-456, D-463, D-465 --governs--> C:cli-config · 2026-12-27 .. 2026-12-28
- D-415 --governs--> C:multistart, C:joint-optimizer · 2026-12-27
- C:multistart --depends-on--> C:symmetry · 2026-12-28
- D-459, D-460, D-461 --governs--> C:symmetry · 2026-12-28
- L-P47 --applies-to--> C:symmetry · 2026-12-28
- D-462 --governs--> C:validation · 2026-12-28
- T-230 --touched--> C:correction-tables, C:cli-config · 2026-12-28
- T-230 --decided--> D-466 · 2026-12-28
- T-231 --touched--> C:correction-tables · 2026-12-29
- T-231 --decided--> D-467, D-468, D-469, D-470 · 2026-12-29
- T-231 --taught--> L-09, L-17 · 2026-12-29
- T-232 --touched--> C:cli-config, C:bond-offsets · 2026-12-29
- T-232 --decided--> D-471, D-472 · 2026-12-29
- D-472 --governs--> C:cli-config, C:bond-offsets · 2026-12-29
- T-232 --taught--> L-21, L-29 · 2026-12-29
