# Equilibrium structures from isotopologue rotational constants and a low-cost quantum energy surface used as a correlated, bias-corrected prior

*Working draft. The Google Doc in the author's Drive carries the same text. Numbers in ⟨angle brackets⟩ wait for the
runs from commit 6ea2e21; no result is written before its run exists. The file and line behind every statement in the
methods are in `methods_code_map.txt`.*

⟨First author⟩, ⟨affiliation⟩

## Abstract

Semi-experimental equilibrium structures reach a few tenths of a milliångström, but they need rovibrational corrections
from a high-level force field and enough isotopologues to fix every coordinate. When the isotopologues do not suffice,
the usual remedy is mixed estimation: computed bond lengths and angles enter the fit as extra observations, each with
an uncertainty chosen by hand. We replace those separate observations with the energy surface of one inexpensive level
of theory. Its Hessian gives a prior covariance over all coordinates, correlations included, scaled by a single width
per level. Because an inexpensive level has large systematic bond errors, the surface is first tilted so that its
minimum carries corrected bond lengths, taken either from element-pair offsets measured on reference molecules or from
the molecule's own MP2/cc-pVTZ minimum. We test the method at HF/6-31G and B3LYP/6-31G(d) on 19 molecules kept out of
the offsets, against semi-experimental structures. The mean bond error is ⟨x⟩ and ⟨x⟩ mÅ, against ⟨y⟩ and ⟨y⟩ for the
theory alone and ⟨z⟩ and ⟨z⟩ for mixed estimation given the same constants, corrections, targets and data weights. With
the parent species alone the figures are ⟨…⟩. A fixed quadratic in place of the surface gives ⟨…⟩. We report where
the method loses, how well its stated uncertainties hold, and what it costs.

## 1. Introduction

Rotational spectroscopy measures the moments of inertia of a molecule to seven or more digits. Turning them into a
structure is limited by two other things. The measured constants belong to the vibrational ground state, so they must
be corrected to equilibrium. And a molecule has more structural parameters than one species has constants, so several
isotopologues are needed. The semi-experimental method [Demaison2011; DemaisonVogt2020; Piccardo2015; Penocchio2015]
answers the first point with computed vibration–rotation corrections and the second with isotopic substitution. With
corrections from a correlated cubic force field and a full set of isotopologues it reaches a few tenths of a
milliångström, and in the best cases less [Zdanovskaia2025].

Often the isotopologues do not suffice. Atoms near a principal axis or plane barely affect the moments, and enriched
samples may not exist. The missing information then has to come from theory. In mixed estimation, computed bond lengths
and angles are added to the least-squares system as extra observations, or predicates, each with an assigned uncertainty
[Demaison2011; VogtSugars2016; Vogt2018]. Gas electron diffraction has long done the same through restraints: SARACEN
uses flexible restraints on computed parameters [Brain1996; Mitzel2003], and the UNEX program adds a regularisation term
toward computed values [Vishnevskiy2012]. The Moscow group's regularising algorithm keeps both the geometry and the force
field close to their ab initio values, with one regularisation parameter in front of the sum of squared deviations
[Kochikov1998; Kochikov1999; Kochikov2000; Kochikov2001; Kuramshina2017].

In all of these, theory enters as a list of values, and how far to trust each value is decided by the analyst or by a
common multiplier. The calculation itself knows more. Its Hessian says that a bond is stiff and a ring angle is not, and
that moving one coordinate relaxes others. Crystallography uses this in quantum refinement, where the energy of a
quantum calculation replaces empirical restraints in the target function [Ryde2002; Ryde2003; Zheng2017; Zubatyuk2025].
A quantum energy used directly has a cost, however: it also brings in the level's systematic error, and at an
inexpensive level that error is far larger than the precision of rotational data. HF/6-31G makes C–F bonds 26–35 mÅ too
long in the reference molecules used here.

Those errors are regular, though. They depend mostly on which two atoms are bonded, and corrections by bond type, fitted
on reference structures, are an established way to improve computed geometries [Piccardo2015; Penocchio2015].

This paper combines these pieces. We fit the equilibrium rotational constants of the available isotopologues together
with the energy surface of one inexpensive level of theory, after tilting that surface so that its minimum has corrected
bond lengths. We claim one thing as new: the prior for a rotational structure fit is built from a single inexpensive
calculation, with a full covariance from its Hessian, one width per level of theory, and a centre corrected for the
level's bond-length bias. We found no earlier rotational-constant fit that does this. We do not claim the first use of
theory as a regulariser in a gas-phase structure fit, nor the first refinement against a quantum energy.

The questions we ask are narrow and testable:

1. Does the energy surface make a better prior than separate predicates with the same centres and the same average bond
   width, given identical data?
2. Does the surface itself matter, or only its quadratic expansion?
3. What happens when only a few isotopologues, or only the parent, are available?
4. What does correcting the bias from the molecule's own MP2 minimum give, compared with offsets fitted on other
   molecules?
5. Do the stated uncertainties match the errors?

The purpose is not to compete with semi-experimental structures built on high-level force fields, which serve here as
the reference. It is to see how much structure an inexpensive calculation can add to the constants at hand.

## 2. Theory

### 2.1 The objective

Let x be the nuclear coordinates and B(x) the rigid-rotor constants of every isotopologue. The fit minimises

  Φ(x) = ½ r(x)ᵀ Σ⁻¹ r(x) + α E′(x),  r(x) = Bₑ − B(x).  (1)

Bₑ are the measured constants corrected to equilibrium, Σ is their covariance (Sec. 3.3), E′ is the tilted energy
surface (Sec. 2.3) and α, in inverse energy, sets how much the surface counts. In Bayesian terms Eq. (1) is the negative
logarithm of a posterior whose likelihood is Gaussian in the constants and whose prior is proportional to exp(−αE′). The
prior has the form of a classical Boltzmann distribution, with 1/α in the place of k_BT.

### 2.2 Relation to mixed estimation

Near the minimum x₀ of E′ the surface is quadratic, and the prior term becomes

  α E′(x) ≈ const + ½ (x − x₀)ᵀ αH (x − x₀),  (2)

a Gaussian prior with covariance (αH)⁺, where H is the Hessian. Mixed estimation adds instead

  ½ Σₖ [(qₖ(x) − qₖ⁰)/sₖ]²,  (3)

with chosen coordinates qₖ, computed values qₖ⁰ and assigned widths sₖ. Equation (2) can therefore be read as mixed
estimation in which the predicates cover every coordinate and their covariance is the inverse Hessian rather than a
diagonal matrix chosen by the analyst. The two approaches differ in the shape of the prior. Where they share a centre
and an average bond width, any difference in the result comes from that shape and, for large moves, from the anharmonic
part of E′. We build our main comparison on this (Sec. 3.7).

### 2.3 The tilt

The minimum of an inexpensive surface is in the wrong place by a known amount. We move it with a linear term in each
covalent bond length r_b:

  E′(x) = E(x) − Σ_b τ_b r_b(x).  (4)

The constants τ_b are chosen so that the minimum of E′ has given target bond lengths (Sec. 3.4). Being linear in the bond
lengths, the tilt adds no stretching or bending force constant of its own: in internal coordinates that include the
bonds, the Hessian of E′ is that of E at the shifted geometry. Bond angles and torsions are not targeted. They take the
values the surface gives them once the bonds have their targets.

### 2.4 The width

One number per level of theory sets α. We choose α so that the prior by itself gives the covalent bonds a mean-square
standard deviation of σₓ²:

  α = (1/(n σₓ²)) Σ_b s_bᵀ H⁺ s_b,  (5)

where s_b is the Cartesian gradient of bond length b and n the number of bonds. We use σₓ = 0.020 Å for HF/6-31G and
0.007 Å for B3LYP/6-31G(d). These are round estimates of each level's uncorrected bond error, set early in development on
nine molecules (the calibration and no-reference groups of Sec. 3.6) and not adjusted since. For comparison, over the bonds of the present
reference pool the rms error is 27.5 and 10.3 mÅ before the offsets and 8.0 and 3.2 mÅ after them. The widths are thus
generous for a surface whose bias has been removed. We kept them because narrowing them would mean fitting a second
quantity to the same pool, and we show the consequence in the reported uncertainties (Sec. 4.5).

Everything else about the prior follows from the Hessian: a stiff bond gets a narrower width than a soft one, an angle
gets a width without anyone choosing it, and coordinates that relax together are correlated.

### 2.5 Is the energy the right shape for a prior?

Nothing guarantees that the errors of an electronic-structure method are distributed like thermal displacements on its
own surface. This is the central assumption of the method, and part of it can be checked. ⟨To be rerun with the released
script on the reference pool; the values below come from Hessians stored during development, for 19 molecules at B3LYP and
18 at HF.⟩ With α from Eq. (5), the prior's standard deviations for individual bonds run from 4 to 9 mÅ at B3LYP and
from 13 to 27 mÅ at HF. Its standard deviations for valence angles have an rms of 0.95° and 2.71°. The ratio of angle to
bond width is 0.14° per mÅ at both levels.

The errors themselves can be measured on the 23 reference molecules taken from Ref. [Piccardo2015], none of which is in
the held-out set. After the class offsets (each molecule corrected with offsets from the others), the rms bond and angle
errors are 2.8 mÅ and 0.49° at B3LYP and 7.2 mÅ and 1.48° at HF: ratios of 0.18 and 0.20° per mÅ. (At HF, ammonia alone,
which that level makes too flat by 9°, supplies much of the angle rms; the ratio of medians is 0.11.) So the surface
divides its doubt between bonds and angles about as the real errors do, and is too wide by a factor of about two to three
overall, which is the choice of σₓ rather than the shape. This check covers the average over angles. It does not show
that each correlation in H⁻¹ is matched by a correlation in the errors.

## 3. Methods

### 3.1 Electronic structure

The fit levels are RHF/6-31G and B3LYP/6-31G(d), with analytic gradients and Hessians from PySCF [Sun2020PySCF]. They were
chosen as inexpensive levels with large, regular errors, not as recommended levels for structures. Each fit starts from
the level's own minimum.

### 3.2 Equilibrium constants

Only constants determined in the original studies are used. The equilibrium constants are

  Bₑ = B₀ + ½ Σᵣ αᵣ + ΔB_BO.  (6)

The vibration–rotation constants αᵣ (not to be confused with the weight α) come from second-order vibrational
perturbation theory at the fit level: the harmonic and Coriolis parts from the Hessian, and the anharmonic part from
cubic force constants obtained by central differences of analytic Hessians along the 3N−6 normal coordinates. They are
computed once, at the fit level's own untilted minimum, and are held fixed. Modes below 50 cm⁻¹ would be left out, and no
separate treatment of large-amplitude motion is applied. The same inexpensive level therefore supplies both the prior
and the corrections. Using it for the corrections is the largest departure from standard semi-experimental practice.

ΔB_BO is a small Born–Oppenheimer breakdown term with order-of-magnitude Watson parameters, each given an uncertainty equal
to its value; it moves bond lengths by less than 0.004 mÅ. The electronic contribution to the moments, which depends on
the molecular g tensor, is not included; it is estimated in Sec. 5.3.

### 3.3 Data weights

The covariance of the corrected constants is

  Σ = diag(σₘ²) + S R S.  (7)

S holds the uncertainty of each vibrational correction: half of the largest of 15% of the summed magnitudes of the three
parts of Σαᵣ, the finite-difference error, and 1 MHz. R correlates the same constant (A, B or C) across isotopologues with
coefficient 0.99, because one force field makes nearly the same error for each of them. A, B and C are not correlated with
one another. The independent part σₘ combines the measurement and breakdown uncertainties, with a floor of 0.1% of the
constant.

That floor matters. A relative change of 0.1% in a rotational constant corresponds to about 0.05% in a length, 0.7 mÅ for
a 1.4 Å bond. It is far above the measurement precision, so the floor and the correction uncertainty, not the spectra,
decide how strongly the constants pull. It stands for whatever Eq. (6) leaves out, and it applies equally to every
method compared under "the same data weights".

### 3.4 Bond targets

*Class offsets.* The target of each bond is its length at the fit level minus the mean theory-minus-reference error of its
class. A class is a pair of elements, so C–C and C=C share one offset. The offsets come from a pool of 36 reference
molecules at B3LYP and 34 at HF (two have a different conformer as their HF minimum), with 97 and 94 bonds. Four of these
molecules are also scored below, as a separate group; the other 32 serve only as references, 23 of them from Ref.
[Piccardo2015]. All are equilibrium or semi-experimental equilibrium structures, and a bond counts only if its stated
uncertainty is at most 0.5 mÅ. Classes without a reference (N–N, N–O, S–O) get no offset. The offsets, their spread and
every contributing bond are in the supporting information (S3).

*MP2 targets.* The targets are the bond lengths of the molecule's own frozen-core MP2/cc-pVTZ minimum, found by a
quasi-Newton search from the fit-level minimum. These targets need no reference molecules, although σₓ still rests on
some.

For either kind, the τ_b are found by Newton iteration on the real surface until every bond is within 0.1 mÅ of its
target, with equal τ for symmetry-equivalent bonds. If that fails, or the MP2 search does, the molecule is excluded from
every table at that level and listed.

### 3.5 Minimisation and uncertainties

Equation (1) is minimised by damped Gauss–Newton steps in internal coordinates inside a trust region, with the gradient
and Hessian of E′ added to the normal equations. Each step is confined to displacements that keep the point group, so
isotopic substitution cannot lower the symmetry of the fitted structure. Between quantum calculations E′ is represented
by its quadratic model about the last computed point: the gradient is recomputed after a move of 0.005 Å (rms), the
Hessian after every one to eight gradients. At convergence the Hessian is recomputed at the answer and the fit is
converged again. Three starts are used, the theory minimum and two copies with 0.03 Å random displacements that keep the
point group. Among the starts whose residuals agree with the best (within the larger of a factor of two and 0.05 MHz), the
one with the lowest E′ is reported.

The reported standard deviations are those of the Gaussian approximation to the posterior at its maximum: the inverse of
the second derivative of Φ over the symmetry-allowed internal directions. They are not rescaled by the residuals.

### 3.6 Test set

The 28 molecules fall into three sets (S2 lists every reference, its source and every constant fitted).

- *Held out, 19 molecules.* None contributes to the offsets. Ten small organic molecules, most of them rings: aziridine, acrolein, pyridine, oxazole, furan, cyclopropanone, 1,2,4-triazole, pyrimidine, thiazole and
  thiophene. Five small molecules: formaldehyde, thioformaldehyde, formic acid, ketene and sulfur dioxide. Three added
  after the method's settings were fixed: benzene, maleic anhydride and hydrazoic acid. One flexible molecule with two
  methyl rotors, dimethyl ether.
- *Calibration, 4 molecules* that are also in the offsets pool: water, ozone, vinyl fluoride and chlorofluoromethane.
  Reported apart.
- *No equilibrium reference, 5 molecules:* acetyl fluoride, fluoroacetylene, fluoroethane, formyl fluoride and isocyanic
  acid. Only substitution or effective structures exist, so their differences from the reference are not errors of an
  equilibrium structure. Reported apart, never averaged with the others.

"Held out" means held out of the offsets. It does not mean unseen. The first fifteen held-out molecules were scored many
times while the program was written, and some of its defaults, among them the correlated weights of Eq. (7) and the
recomputed Hessian at the answer, were kept after checks that included them. No parameter was fitted to them. Benzene,
maleic anhydride, hydrazoic acid and dimethyl ether came later, and we give their results separately as well.

The references are semi-experimental structures from the literature, most of them determined from the same published
constants that we fit. The comparison therefore does not test the measurements. With the full data it tests whether an
inexpensive force field, a bias-corrected prior and generic weights recover what a dedicated high-level analysis obtained
from those constants. With reduced data it tests how much of that structure survives when most of the constants are
withheld.

### 3.7 Baselines

Every mixed-estimation fit uses the constants of Eq. (6) and predicates on each distinct bond length (width σₓ) and
valence angle (width 1.5° at HF, 0.525° at B3LYP, centred on the theory minimum). The angle widths are close to the
levels' measured angle errors on the reference molecules (1.48° and 0.49°, Sec. 2.5), so the baseline is not handicapped
by a poor choice; ⟨the effect of halving and doubling them is given in S1⟩.

- *ME/theory:* bond predicates centred on the theory minimum.
- *ME/targets:* bond predicates centred on the same targets as the tilt. The constants are weighted one by one.
- *ME/targets, same weights:* as above, with the full Σ of Eq. (7) that the hybrid used. **This is the comparison that
  isolates the prior**, and it is our main one.
- *Targets alone:* the target bond lengths themselves, with no rotational data. A method that does not beat this has
  learned nothing from the data.

We also run the hybrid with E′ replaced by its own quadratic expansion about the tilted minimum, everything else equal,
and compare with a frozen-core CCSD(T)/cc-pVTZ minimum on nine small molecules as a cost and accuracy marker.

### 3.8 Reduced data

Each held-out molecule except benzene, which has no parent constants, is also fitted to two smaller sets: the parent with
every species that carries exactly one substituted heavy atom and no deuterium (3 to 7 species, roughly what natural
abundance gives), and the parent alone. The corrections, targets, widths and baselines are unchanged. The two sets were
fixed before any of these runs.

### 3.9 Scores and statistics

The bond error of a molecule is the rms difference from the reference over its distinct bonds, and a group's error is the
mean over its molecules. A molecule counts only if every method gave a valid result at that level.

The main comparison was fixed, in writing, before the results existed: the hybrid against ME/targets with the same
weights, over the held-out molecules, with class offsets as the main arm and MP2 targets as the second. For each level we
give the mean paired difference in bond error with a 95% interval, taken at each end as the wider of the paired t
interval and a bootstrap over molecules, the geometric mean ratio, and the number of molecules on each side. We call one
method more accurate only if the whole interval lies on one side of zero, and otherwise say that this set does not
distinguish them. The result is repeated without the most influential molecule. The four main intervals (two levels, two
kinds of target) are not corrected for multiplicity.

Uncertainties are judged by z = (fitted − reference)/(reported standard deviation) for each bond. The reference's own
uncertainty is not included in z.

Times are CPU times on one thread of one machine (⟨CPU⟩). The hybrid's time covers everything except the initial theory
minimum: the corrections, the tilt, any MP2 search and all three starts. Mixed estimation needs the same corrections and
targets, so its own least-squares time, a fraction of a second, is not a fair measure of its cost, and we give both.

## 4. Results

⟨Every number in this section comes from the runs of commit 6ea2e21.⟩

### 4.1 Accuracy with the full data

⟨Table 1: mean bond and angle error by group and level for theory, targets alone, the three mixed-estimation fits, and
the hybrid, for both kinds of target. Figure 1: bond error of each held-out molecule.⟩

⟨Main comparison: four paired intervals in the words fixed in Sec. 3.9. Which molecules the hybrid loses on, by name.⟩

### 4.2 Surface against its quadratic expansion

⟨Table 2: real surface against fixed quadratic, per level and group, with the largest change for any molecule.⟩

### 4.3 Reduced data

⟨Table 3 and Figure 2: mean bond error against data set for the hybrid, mixed estimation and the targets alone, with
bonds to hydrogen shown apart.⟩

### 4.4 Offsets against MP2 targets

⟨Same tables, read across the two kinds of target. MP2/cc-pVTZ has its own bias: its C=O bonds are 5–7 mÅ too long.⟩

### 4.5 Uncertainties

⟨Table 4 and Figure 3: rms z by group and level, and the cumulative distribution of |z| against the normal one.⟩

### 4.6 Cost

⟨Table 5 and Figure 4: median CPU time and bond error for theory, the hybrid with either target, and CCSD(T)/cc-pVTZ.⟩

## 5. Discussion

### 5.1 What the prior contributes

⟨To be written from Secs. 4.1–4.3.⟩ With the full data the constants alone nearly fix most of these structures, so the
prior can only matter in the few directions they leave open. The reduced sets are the more telling test, because there the
result depends on how the prior divides the misfit between coordinates.

### 5.2 When to use it

⟨To be written from Secs. 4.3 and 4.6.⟩

### 5.3 Limits

*The corrections are the weakest physical input.* They come from HF or B3LYP cubic force fields with a small basis. The
15% uncertainty assigned to them is an assumption, not a measurement.

*The electronic contribution is left out.* It scales with the electron-to-proton mass ratio times the diagonal elements of
the g tensor. At least 14 of the 19 held-out references include it, so leaving it out counts against us. In fits with a
development version, adding it from measured g tensors lowered the bond error of formaldehyde by 0.18 mÅ, of
thioformaldehyde by 0.51 mÅ and of sulfur dioxide by 0.03 mÅ. It is therefore worth a few tenths of a milliångström where
the g tensor is large.

*The offsets are coarse.* A class ignores bond order, so C=O and C–O share one offset, and some classes rest on few bonds:
C–N on three, O–O on two or three. Bonds of a class without references keep the level's full error unless the data
correct it; hydrazoic acid, 1,2,4-triazole and sulfur dioxide have such bonds.

*One choice used the held-out set.* The offsets were refitted once, against equilibrium structures only, after an earlier
version had used some substitution and effective structures. The rule, set beforehand, was to adopt the new table if the
mean error of the held-out molecules' bond targets, before any fit, did not rise at either level. It fell from 17.35 to
14.42 mÅ at HF and from 4.94 to 4.41 mÅ at B3LYP. The offsets were not fitted to the held-out molecules, but this one
decision looked at them. The MP2-target results do not depend on it.

*The reference uncertainties are read as printed.* Ref. [Piccardo2015] does not state their confidence level. Two C–S
references (1,2,4-thiadiazole and isothiocyanic acid) meet the 0.5 mÅ limit only when their published intervals, 0.6 and
0.7 mÅ, are read as 95% half-widths.

*The set is small and mostly rigid.* It holds closed-shell molecules of up to twelve atoms, with first- and second-row
elements. Dimethyl ether is the only one with large-amplitude motion, and its methyl torsions are treated like any other
vibration. Nothing here speaks to open-shell, metal-containing or floppy molecules, or to molecules with several
conformers.

*Two levels of theory.* We expect better levels to need smaller corrections and to allow narrower priors, but we have not
shown it.

## 6. Conclusions

⟨To be written from the results.⟩

## Data and code availability

The program, the benchmark scripts, the configurations and every raw result file (one per molecule, level and method, with
its commit, package versions and timings) are at ⟨repository and archive DOI⟩. All results come from commit 6ea2e21. A
clean installation from the pinned package versions reproduced two of the stored results to the last digit.

## Use of AI tools

Program development, the benchmark scripts, the literature search and drafts of this text were produced with the help of an
AI assistant (Claude, Anthropic). ⟨The author directed the work, checked the results and the references, and takes full
responsibility for the content.⟩

## Conflicts of interest

⟨None.⟩

## Supporting information

- S1. Results for every molecule, method and level, with excluded molecules and the reason; sensitivity of the baseline
  to its angle widths.
- S2. Reference structures with sources and uncertainties; every rotational constant fitted.
- S3. The bond-class offsets, every contributing bond, and the reference pool.
- S4. Configurations, package versions and the commands that reproduce every table and figure.
- S5. The quadratic-surface comparison and the reduced-data results for every molecule.

## References

BibTeX keys refer to `references.bib`.
