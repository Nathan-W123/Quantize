# Draft: equilibrium structures from rotational constants and a cheap quantum energy surface

The working draft is now a Google Doc in the author's Drive, made from this file on 2026-12-29.
Edit the Doc; this file is the first outline, kept for the record. It predates the refit of the
offsets (D-497) and the thin-data runs (D-494), which are in the Doc.

Status (2026-12-29): an outline with the introduction, the results plan, the limits and the
statements drafted. The methods section will be filled from a draft written against the frozen
code (commit 25f3e23), with every claim checked against a file and line. Every number in
⟨angle brackets⟩ comes from the frozen rebuild (`scripts/paper_benchmark.py table`) or the ablation
(`scripts/paper_benchmark.py ablation`). Nothing here is final until those tables exist.

Target journal: J. Chem. Phys. (AIP, REVTeX template) or J. Phys. Chem. A (ACS, achemso
template). The structure below fits either.

---

## Title (working)

Equilibrium structures from isotopologue rotational constants and a low-cost quantum energy
surface used as a correlated, bias-corrected prior

## Authors

⟨First author⟩, ⟨affiliation⟩. A field expert's read is advised before submission, as a co-author
or in the acknowledgements.

## Abstract (about 200 words; numbers to fill)

Semi-experimental equilibrium structures reach about 0.1–0.5 mÅ, but they need high-level
rovibrational corrections and enough isotopologues to fix every coordinate. Where either is
scarce, the usual remedy is mixed estimation: computed parameters added as predicates with
hand-chosen widths. We fit isotopologue rotational constants together with a cheap quantum
level's own energy surface as the prior. Its Hessian sets a fully correlated prior covariance on
every coordinate, scaled by one width per level of theory. The surface is tilted so that its minimum carries
bias-corrected bond lengths, from either bond-class offsets calibrated on reference molecules or
the molecule's own MP2/cc-pVTZ minimum, which needs no calibrated offsets. On ⟨n⟩ molecules held out of
every calibration, at HF/6-31G and B3LYP/6-31G(d), the mean bond error against semi-experimental
references is ⟨x⟩ mÅ, against ⟨y⟩ for the theory alone and ⟨z⟩ for mixed estimation given the
same corrections and data weighting. That costs ⟨c⟩ CPU seconds per molecule, against ⟨C⟩ for a
CCSD(T)/cc-pVTZ minimum. An ablation with a fixed quadratic in place of the surface shows
⟨what the ablation shows⟩. We report where the method loses, and how well its uncertainties
hold up.

---

## Introduction

Equilibrium structures are the reference geometries of molecular physics. The semi-experimental
(SE) method obtains them from ground-state rotational constants of several isotopologues,
corrected to equilibrium with computed rovibrational constants, and is accurate to a few tenths
of a mÅ when the corrections come from a high-level anharmonic force field and the isotopologues
determine every coordinate [Demaison, Vogt]. Both conditions are expensive. The corrections need
a cubic force field at a correlated level, and many coordinates (those of hydrogen atoms, or of
atoms on a symmetry element) are poorly determined by the moments of inertia.

When the data cannot fix a coordinate, structure determinations borrow it from theory. Mixed
estimation adds computed bond lengths and angles as predicates with chosen uncertainties
[Demaison & Craig 2011; Vogt et al. 2018]. Electron-diffraction programs do the same with
restraints, as in SARACEN and UNEX [Mitzel & Rankin 2003; Vishnevskiy 2012]. The Moscow
regularisation school added a stabiliser that keeps the geometry and force field close to their
ab initio values, as a Euclidean norm with one common weight [Kochikov et al. 1998–2001;
Kuramshina & Yagola 2017]. In all of these the theory enters as values, and how much to trust each
value is set by hand.

The quantum calculation knows more than values. Its Hessian says how stiff each direction is
and how the coordinates are correlated, and its gradient says which way a geometry moves when a
restraint pulls on it. Quantum refinement in crystallography uses the energy itself as the prior
[Ryde et al. 2002, 2003], but it keeps the level of theory's systematic errors, which for a
cheap level are large: HF/6-31G puts C–F bonds about 25–31 mÅ too long.

We combine the two, in this order:
- The energy surface of a cheap level is the prior, so its Hessian supplies a fully correlated
  prior covariance on every coordinate, scaled by one width per level of theory.
- The surface is tilted by a linear term in each bond length, so its minimum sits at
  bias-corrected bond lengths: either the level's class offsets, calibrated on reference
  molecules, or, with no calibrated offsets, the molecule's own MP2/cc-pVTZ bond lengths.
- The rotational constants of the isotopologues then decide what they can determine, and the
  tilted surface decides the rest.

We test this against SE references on ⟨n⟩ molecules held out of every calibration, including one
flexible molecule (dimethyl ether), and compare it with the theory alone, with mixed estimation
given the same corrections and data weighting, with a fixed quadratic in place of the surface,
and with a CCSD(T)/cc-pVTZ minimum. The aim is not to beat SE structures, which use far costlier
corrections. It is the accuracy each CPU second buys when corrections or isotopologues are scarce.

What we do not claim: the first gas-phase structure fit with an ab initio regulariser (the Moscow
work precedes it by 25 years), the first quantum refinement, or an anharmonic prior that matters
(the fixed-quadratic ablation measures that).

## Methods

To be filled from the code-checked draft (from `quantize run` at commit 25f3e23). Subsections:
1. Data: isotopologue B0, the rovibrational corrections (harmonic and anharmonic, from the fit
   level's Hessian and cubic force field, built once at the theory minimum and held).
2. The objective: correlated data weighting; the quantum prior and its weight per level; the
   quadratic model between quantum updates; the Hessian refresh at the answer; internal
   coordinates and symmetry.
3. The tilt: E′(x) = E(x) − Σ τ_b r_b(x), summed over bonds b; fitting τ; the class offsets and their pool; the MP2
   targets and the fallback.
4. Multistart and selection.
5. Uncertainties: the posterior widths and the z score.
6. Baselines: theory alone, theory plus offsets, mixed estimation (three forms), the fixed
   quadratic, and CCSD(T)/cc-pVTZ.
7. Scoring and cost: bond and angle RMS against r_e^SE, z rms, CPU seconds on one thread.

## Test set

See `test_set.md`. In short:
- Held out of every calibration: ten molecules (aziridine, acrolein, pyridine, oxazole, furan,
  cyclopropanone, 1,2,4-triazole, pyrimidine, thiazole, thiophene), five small ones
  (formaldehyde, formic acid, ketene, SO2, thioformaldehyde), three out of sample (benzene,
  maleic anhydride, hydrazoic acid) and one flexible one (dimethyl ether, two methyl rotors).
- Calibration pool: nine molecules (acetyl fluoride, chlorofluoromethane, fluoroacetylene,
  fluoroethane, formyl fluoride, isocyanic acid, ozone, vinyl fluoride, water). Reported
  separately and never averaged with the held-out set.
- References: published r_e^SE structures, with their sources and stated uncertainties, in the SI.
- Left out: cis-hexatriene (its reference fails our 0.5 mÅ bar, and one published dihedral is
  misprinted).

## Results (plan; every table from one commit)

### Accuracy

Table 1: mean bond and angle RMS per group and level, for theory, theory plus
offsets, the three mixed-estimation forms, the hybrid, and the MP2-target variants. Figure 1:
per-molecule bond error, theory against mixed estimation against hybrid, held-out molecules only.

### What each comparison isolates

- Theory against theory plus offsets: the offsets alone.
- Mixed estimation with per-constant weights against the same with the hybrid's own correlated
  data term: the data weighting.
- Mixed estimation with the hybrid's data term against the hybrid: the prior (diagonal widths on
  bonds and angles, against the Hessian on every coordinate).
- Hybrid against the fixed quadratic (next subsection): the real surface against its harmonic expansion.
- Offsets against MP2 targets: calibration against none.

### Ablation: the fixed quadratic

The same fit, with every energy, gradient and Hessian it reads
replaced by the tilted surface's quadratic expansion at its minimum, in that minimum's Eckart
frame (`prior_surface: harmonic`, `backend/spectral/harmonic_prior.py`). The corrections, the
tilt and the data are unchanged. The fit makes no quantum calls. Table 2: real against fixed per
level and group, with the largest change per molecule and the fit's CPU. The runs come from a
later commit than Table 1; the table states which engine files differ between the two, and
reruns of the default at the later commit must reproduce Table 1's runs.

An earlier measurement during development found the two within 0.1 mÅ at B3LYP, with the
real surface much better for isocyanic acid at HF (6.9 against 22.4 mÅ). That measurement also
changed a second setting. If Table 2 agrees, the paper's statement is: at B3LYP the gain comes
from the Hessian-weighted prior and the tilt, and the full surface matters only where the fit
moves far (HF isocyanic acid).

### Uncertainties

Table 3: pooled z rms per group, level and arm. Under the default the widths are
⟨about twice⟩ the errors (z rms ⟨0.47⟩ before the rebuild). Report them as conservative, unless
a calibrated data weighting is adopted first; that choice is the author's.

### Cost

Table 4: median CPU seconds per molecule (one thread, one machine): theory minimum,
hybrid fit, MP2 search alone, mixed estimation. Table 5: the CCSD(T)(fc)/cc-pVTZ minimum on nine
small molecules, its error and CPU, against the B3LYP hybrid. Figure 2: bond error against CPU
seconds on a log axis, one point per method and molecule.

### Without calibrated offsets

The MP2-target variant against the offsets, at both levels: what calibration
buys, what it costs (the MP2 search), and where MP2/cc-pVTZ's own bias shows (C=O 5–7 mÅ long).

## Limits (numbers to update from the rebuild)

- **Calibration.** The bond-class offsets are fitted on nine reference molecules. A bond class
  missing from that pool gets no correction (listed per molecule in the SI). The held-out
  molecules were never in the pool, and the pool's rows are reported apart.
- **The calibration-free variant** uses MP2(fc)/cc-pVTZ bond lengths, which carry MP2's own bias
  (C=O about 5–7 mÅ long). It needs no reference molecules, but costs one MP2 optimisation per
  molecule, which dominates the run at HF on larger rings.
- **Uncertainties.** Under the default the reported widths are wider than the errors ⟨z rms⟩;
  they are conservative, not calibrated.
- **Test set.** ⟨n⟩ small molecules, mostly rigid and closed-shell, of first- and second-row atoms.
  One flexible molecule (dimethyl ether). No open-shell molecules or electronic-state effects
  (left out by design), and no large-amplitude motion beyond methyl rotors.
- **Levels.** Only HF/6-31G and B3LYP/6-31G(d) as the fit levels.
- **Where it loses.** Mixed estimation beats the hybrid on some molecules (for example water, a
  calibration molecule: 0.21 against 0.52 mÅ). Report each one in the SI table, not only the means.
- **The CCSD(T) rung** is a single-point-level minimum (no core correlation, no basis-set limit),
  so it is a cost marker, not the best structure theory can give. SE structures remain more
  accurate than anything here.
- **Reproducibility.** PySCF with more than one OpenMP thread is not bit-reproducible, so every
  run used one thread. Timings are from one machine (⟨CPU model⟩).

## Conclusions

To write once the tables exist.

---

## Statements

**Data and code availability.** The engine, the benchmark scripts, every configuration and the raw
result files (one JSON per molecule, level and arm, each with its commit and timings) are at
⟨repository URL and archived DOI, e.g. Zenodo⟩. Every table is regenerated by
`scripts/paper_benchmark.py table` and `ablation`.

**Use of AI tools.** Code development, the benchmark harness and the literature search were done
with the help of an AI assistant (Claude, Anthropic). The author directed the work, checked the
results and the references, and takes full responsibility for the content. (Check the journal's
current wording: AIP and ACS both ask for this disclosure, and neither allows an AI as an author.)

**Conflicts of interest.** None.

## Supporting information (list)

- S1. Per-molecule tables: every leg, both levels, with left-out molecules and the reason.
- S2. References: each molecule's r_e^SE source, isotopologues used and uncertainty.
- S3. The bond-class offsets and their pool.
- S4. The configurations and the exact commands (below).
- S5. The ablation's per-molecule rows and its controls.

## Reproduction

```
git checkout 25f3e23
OMP_NUM_THREADS=1 python -I scripts/paper_benchmark.py run <molecule> <hf|b3lyp> <theory|hybrid|hybrid_mp2> out/
OMP_NUM_THREADS=1 python -I scripts/paper_cost_ladder.py <molecule> out/
python -I scripts/paper_benchmark.py table out/
# the ablation, at its own commit, into its own folder:
OMP_NUM_THREADS=1 python -I scripts/paper_benchmark.py run <molecule> <level> <hybrid_bowl|hybrid_mp2_bowl> ablation/
python -I scripts/paper_benchmark.py ablation out/ ablation/
```

## References to cite (verify every DOI and author list before submission)

The full list, with how far each was read, is in `literature_refs.json` and
`literature_refs_moscow.json`. `references.bib` holds the 20 main ones, taken from their DOI records. Must cite:
- Kochikov et al., J. Mol. Struct. 445, 243 (1998); 485–486, 421 (1999); 550–551, 429 (2000);
  567–568, 29 (2001). The originals are still unread (paywall); read the 1999 paper before
  submission.
- Kuramshina & Yagola, Eurasian J. Math. Comput. Appl. 5(3), 53 (2017).
- Vogt, Demaison, Rudolph et al., J. Chem. Phys. 148, 064306 (2018); Demaison & Craig, J. Phys.
  Chem. A 115, 8049 (2011); the Demaison & Vogt book (2020).
- Mitzel & Rankin, Dalton Trans. 2003, 3650; Vishnevskiy et al., Chem. Eur. J. 18 (2012).
- Ryde, Olsen & Nilsson, J. Comput. Chem. 23, 1058 (2002); Ryde & Nilsson, THEOCHEM 632, 259
  (2003); Zubatyuk et al., Nat. Commun. 16, 9224 (2025).
- Yurchenko et al., J. Mol. Spectrosc. 268, 123 (2011); Lee & McCarthy, J. Phys. Chem. A 124, 898
  (2020); Zdanovskaia et al., J. Phys. Chem. A 129, 10737 (2025).
- The r_e^SE source of every molecule in the test set (S2), PySCF, and the basis sets.
