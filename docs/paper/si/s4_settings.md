# S4. Settings, limits and commands

Equation and section numbers are those of the paper. The code behind each line is listed in `docs/paper/methods_code_map.txt`.

## Software and machine

PySCF 2.15.1, NumPy 2.5.5, SciPy 1.18.1, Python 3.13.18; every version is pinned in `docs/paper/requirements-frozen.txt`. One thread per run (`OMP_NUM_THREADS=1`), because with more threads PySCF does not repeat to the last bit. Every result file records the commit, the package versions, the machine and its load. A table is refused if its files come from different commits or from a changed working copy.

Times are CPU times on one thread of an Intel Xeon at 2.1 GHz, with up to four jobs side by side. The g tensors were timed on their own, with the B3LYP minimum they need added for the HF fits; every fit of the constants bears that cost. The cheapest rivals are the improved bond lengths without any fit.

## Electronic structure

| item | value |
|---|---|
| fit levels | RHF/6-31G; B3LYP/6-31G(d) with VWN-RPA correlation (libxc 402), spherical d functions, exact integrals, PySCF grid level 3 |
| theory minimum | L-BFGS-B in Cartesian coordinates, largest gradient component below 2 × 10⁻⁵ Ha/Å, started from the reference structure plus normal random shifts of 0.03 Å (seed 11) |
| MP2 targets | frozen-core MP2/cc-pVTZ minimum by BFGS from the fit level's minimum and Hessian, within the point group, to 10⁻⁵ Ha/Å, at most 40 steps of at most 0.05 Å |
| CCSD(T) rung | frozen-core CCSD(T)/cc-pVTZ minimum with analytic gradients, same search, from the B3LYP minimum |
| g tensors | B3LYP/6-31G(d) at that level's own minimum, every species, in `docs/paper/electronic_g.json` with the CPU time of each molecule |
| bonded atoms | two atoms closer than 1.2 times the sum of their covalent radii |

## Corrections to the constants

| item | value |
|---|---|
| place | the fit level's own minimum, minimised again on the real surface; it must be stationary (below 5 × 10⁻⁴ Ha/bohr) and not a saddle |
| cubic force constants | central differences of analytic Hessians along the 3N−6 normal coordinates of the parent, 2(3N−6) of them; step 0.175 of the zero-point amplitude, at least 0.005 and at most 0.05 Å amu^½ |
| modes left out | below 50 cm⁻¹ (none in these molecules ⟨to be confirmed on the final runs⟩) |
| their standard deviation (the matrix D of Eq. (7)) | 15% of the summed sizes of the harmonic, Coriolis and anharmonic parts, but at least 0.5 MHz and at least the numerical error of the finite differences |
| warnings | the program prints that a series is "not converging" when the anharmonic part of a constant is more than 20 times the sum of the harmonic and Coriolis parts. In planar molecules that sum is almost nothing for *C*, so the message appears there; it says nothing about the size of the correction itself. The same message appears when the numerical error of the anharmonic part exceeds that part (or 1 MHz, if that is larger) |

## The fit

| item | value |
|---|---|
| unknowns | internal displacements that keep the point group, which is detected at each start |
| step | damped Gauss–Newton, solved inside the space of those displacements (option `optimizer.symmetric_subspace_step`, off by default in the program: the default projects a step solved in the full space and can stop up to 0.7 mÅ short of the optimum when an isotopologue breaks the symmetry); trust radius 0.005 (Å or rad) and damping 1.6 × 10⁻⁴ at the start, both adapted at each step |
| a step is accepted | if the objective falls by more than 10⁻⁴ of the predicted amount |
| surface between quantum calculations | quadratic about the last gradient; a new gradient when the structure has moved by 0.005 Å (rms), a new Hessian with every second gradient at the start, then every first to eighth |
| end of a search | rms misfit below 1 MHz, step below 10⁻⁶ along directions the constants determine and below 10⁻⁵ along the others; or energy converged and misfit unchanged over 20 steps; or misfit unchanged over 10 steps and structure settled; or misfit unchanged at 40 steps in a row, even if the structure still moves; or 500 steps. The search after it and the check below matter more than which rule ended it |
| after it | the Hessian is computed again at the answer and the search repeated from there, up to three times, until the structure is within 0.005 Å (rms) of the place of its Hessian |
| check | a refit from the saved constants, weights, gradient and Hessian by a separate least-squares routine returns the answer to within ⟨…⟩ mÅ in the bond error (largest over all fits) |
| starts | three: the theory minimum and two copies with normal random shifts of 0.03 Å (seed 42), projected onto the point group |
| choice among them | of the starts whose rms misfit in MHz is at most twice the best one's (or 0.05 MHz), the one lowest in energy on the shifted surface |
| τ_b | Newton iteration, at most eight rounds, until every bond is within 0.01 mÅ of its target, each round minimised to a largest force of 2 × 10⁻⁵ Ha/bohr on the shifted surface. The result is accepted if every bond is within 0.1 mÅ and the force below 2 × 10⁻⁴ Ha/bohr |
| closing the rings | class-offset targets are fitted with the theory's angles, 0.02 Å per degree (S5 says how far this moves them) |
| reported standard deviations | inverse of the second derivative of Eq. (1) over the same displacements; along the three softest directions the exact second derivative of the data's part (by finite differences) replaces the Gauss–Newton one where that changes the whole curvature, prior included, by more than half. It is not used if the whole curvature becomes negative, if halving the finite-difference step changes the data's part by a quarter or more, or if the answer would then be more than two standard deviations from the optimum (`scripts/paper_curvature.py`: ⟨n⟩ of the main fits) |

## Separate predicates

*As run*: least squares in Cartesian coordinates from the theory minimum (relative tolerances 10⁻¹² on the step and on the sum of squares, 10⁻⁸ on the gradient). Equivalent bonds and angles are tied by extra rows 10⁴ times stiffer than the predicates. It stops after 4000 evaluations at the latest. For dimethyl ether at HF with single substitution that was before the minimum (S5). *Held in symmetry*, and every other refit: the same kind of unknowns as the hybrid's. Least squares (tolerances 10⁻¹³, at most 100 evaluations) is followed by Newton steps in a trust region with the second derivatives of all rows. A refit is refused if the curvature at its end is not positive or if the step still to be made is above 10⁻⁶ Å.

## Commands

Each line is one process. `PAPER_EXACT_STEP=1` and `PAPER_ELECTRONIC=1` switch on the exact step and the electronic term; the program's defaults use neither.

```
export OMP_NUM_THREADS=1 PAPER_EXACT_STEP=1 PAPER_ELECTRONIC=1
python -I scripts/paper_benchmark.py run <molecule> hf|b3lyp theory|hybrid|hybrid_mp2 <results>          # full data
python -I scripts/paper_benchmark.py run <molecule> hf|b3lyp hybrid|hybrid_mp2 <thin> natural|parent      # sparse data
python -I scripts/paper_benchmark.py run <molecule> hf|b3lyp hybrid_bowl|hybrid_mp2_bowl <ablation>       # quadratic surface
python -I scripts/paper_cost_ladder.py <molecule> <results>                                               # CCSD(T)
python -I scripts/paper_electronic_g.py run <molecule> <file>; python -I scripts/paper_electronic_g.py add docs/paper/electronic_g.json <file>   # the g tensors; needed before the runs
python -I scripts/paper_controls.py hessians <results>      # one frequency calculation per molecule and level
python -I scripts/paper_controls.py power <results>         # the simulations in S5; reads no score
python -I scripts/paper_targets.py <results>                # Tables 1 and 2, S1: targets; no fit
python -I scripts/paper_prior_shape.py run hf|b3lyp <dir>   # Sec. 3.10; then `table <dir>`
python -I scripts/paper_controls.py fit <results> [processes]   # the refits, those with held parameters included, about two minutes each; then `table`, `correlations`, `corrections`
python -I scripts/paper_controls.py fit <thin>; python -I scripts/paper_controls.py table <thin> <results>   # the same for the sparse data
python -I scripts/paper_curvature.py <results>
python -I scripts/paper_shifted_corrections.py run <results> hf|b3lyp <molecule> <dir>   # S2; then `table <results> <dir>`
python -I scripts/paper_figures.py all <results> <figures>
python -I scripts/paper_figures.py sparse <results> <thin> <figures>   # Figure 2; `errors <results> <figures>` draws Figure 3, `method <figures>` Figure 1, `molecules <figures>` Chart 1
python -I scripts/paper_example.py <results> <thin> [hf|b3lyp]   # Table 5
python -I scripts/paper_results.py <results>                # S1: every fit and every bond
python -I scripts/paper_results.py <thin> docs/paper/si s1_sparse   # S1: the same for the sparse data, molecule by molecule
python -I scripts/paper_si.py                               # S2 and S3
python -I scripts/paper_blind.py fit <blind>; python -I scripts/paper_blind.py table <blind> <results>
```

A user can run the hybrid itself with `quantize run <file>`; the program's defaults give Eq. (7) weights and class offsets, without the exact step and the electronic term.
