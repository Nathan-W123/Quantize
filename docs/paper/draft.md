# Is the Hessian of an inexpensive calculation a better prior than separate predicates? Equilibrium structures from rotational constants

*Working draft, revised after review round 2. The Google Doc in the author's Drive will carry the same text. Items in
⟨angle brackets⟩ wait for the runs of commit 6531649 or for a decision of the author; no result is written before its run
exists. The file and line behind every statement in the methods are in `methods_code_map.txt`.*

⟨First author⟩, ⟨affiliation⟩

## Abstract

The available isotopologues often do not fix every bond and angle of a molecule. The usual remedies hold some parameters at computed
values or add computed bond lengths and angles to the least-squares fit as extra observations, with uncertainties chosen by the
analyst (mixed estimation). We test an alternative, the hybrid fit. The energy surface of one inexpensive calculation, HF/6-31G or
B3LYP/6-31G(d), is added to the fit, and its force constants decide how firmly each bond and angle is held and how they are
correlated; one overall width per level is still set by hand. The minimum of the surface is first moved to corrected bond lengths,
taken from the average error of each pair of bonded elements in reference molecules (class offsets) or from the molecule's own
MP2/cc-pVTZ minimum. The vibrational corrections come from the same inexpensive level. Because they are approximate, no constant is
trusted to better than 0.1%, and at that weight even a full set of isotopologues leaves a typical bond uncertain by about 15 mÅ: the
computed surface influences every fit reported here. The methods are compared on molecules with published equilibrium structures that
did not enter the offsets, though all of them influenced at least one choice made during development. With class offsets (18
molecules) the mean rms bond error is ⟨x⟩ mÅ at HF and ⟨x⟩ mÅ at B3LYP, against ⟨z⟩ and ⟨z⟩ mÅ for mixed estimation with the same
constants, weights and bond lengths (hybrid minus mixed estimation: ⟨d, interval⟩ and ⟨d, interval⟩). With only the parent and its
singly substituted heavy-atom species ⟨…⟩. ⟨What the direct test of the covariance on reference molecules says.⟩ ⟨Conclusion in one
sentence.⟩

## 1. Introduction

Rotational spectroscopy measures the moments of inertia of a molecule to seven or more digits. Two other things limit the
structure they give. The measured constants belong to the vibrational ground state and must be corrected to equilibrium.
And a molecule has more structural parameters than one species has constants, so several isotopologues are needed. The
semi-experimental method [Demaison2011; DemaisonVogt2020; Piccardo2015; Penocchio2015] answers the first point with
computed vibration–rotation corrections and the second with isotopic substitution. With corrections from a correlated
cubic force field and a full set of isotopologues it reaches a precision of a few tenths of a milliångström [Zdanovskaia2025].

Often the isotopologues do not suffice. Atoms near a principal axis or plane barely affect the moments, and enriched
samples may not exist. The missing information then comes from theory. The simplest way is to hold some parameters at computed values,
or at values transferred from a similar molecule [Piccardo2015]. In mixed estimation [TheilGoldberger1961; Bartell1975;
Demaison2011; VogtSugars2016; Vogt2018; Mendolicchio2017], computed bond lengths and angles are added to the least-squares
system as extra observations, or predicates, each with an assigned uncertainty. Gas electron diffraction does the same through
restraints. SARACEN puts flexible restraints on computed parameters and on differences between them [Blake1996; Brain1996;
Mitzel2003], and the UNEX program adds a regularisation term toward computed values [Vishnevskiy2012]. The Moscow group's regularising
algorithm keeps both the geometry and the force field close to their ab initio values, with one regularisation parameter in front of
the sum of squared deviations [Kochikov1998; Kochikov1999; Kochikov2000; Kochikov2001; Kuramshina2017]. Regularisation has also been
proposed for fits to rotational constants alone when the data are too few [Krasnoshchekov2006].

We call *prior* what is assumed about the structure before the constants are used: a most likely structure (its centre), how far each
bond and angle may depart from it (its widths), and how those departures go together (its correlations). Predicates with uncertainties
are one such prior, and there the analyst sets the widths and nearly always leaves out the correlations. The calculation itself knows
more. Its Hessian says that a bond is stiff and a ring angle is not, and that moving one coordinate relaxes others.

Computed surfaces have entered structure fits before. In gas electron diffraction, DYNAMITE and SEMTEX minimise a molecular-mechanics
energy for the outer atoms inside the refinement, the latter after correcting it toward an ab initio geometry [Hinchley2004;
Kafka2007]. Crystallography has long minimised an energy and the misfit to the data together [JackLevitt1978], and quantum refinement
takes that energy from a quantum calculation or a machine-learned stand-in for one [Ryde2002; Ryde2003; Zheng2017; Zubatyuk2025].
Restraint parameters have been derived from a computed Hessian [Nilsson2003], and the statistical reading, a Boltzmann factor of the
energy as the prior, is standard in structure determination from NMR data [Rieping2005; Habeck2006].

A quantum energy also brings its level's systematic error into the fit, and at an inexpensive level that error is far
larger than the precision of rotational data: HF/6-31G makes C–F bonds 26–35 mÅ too long in the reference molecules used
here. Much of this error is regular, and corrections by type of bond are old [Schafer1982]. Pulay's group corrected low-level
geometries with "offset forces" along the bonds [Fogarasi1992], and Sigfridsson and Ryde carried such forces into a joint fit to
crystallographic data and a quantum energy, where the refined bonds proved insensitive to them [Sigfridsson2002; Ryde2003]. Bond lengths
corrected by pair of elements improve computed geometries [Penocchio2015], have been proposed as predicates [Ceselin2021], and a
correction taken from the same bond in another molecule has been used in one [DemaisonLievin2024].

Every ingredient of this paper is therefore known: a quantum energy in the target function and its reading as a prior, weights from a
Hessian, a linear term that shifts the minimum, and corrected bond lengths as prior centres. What we have not found is a fit to
rotational constants whose prior covariance is the inverse Hessian of a quantum calculation, or a controlled test, in such fits, of
whether that covariance helps. That test is the subject of the paper. We call the method the *hybrid fit*.

The main questions are four:

1. Given identical data and bond targets, does the hybrid fit give better structures than mixed estimation with separate predicates?
2. Do real errors of an inexpensive level follow its inverse Hessian, correlations included, better than they follow separate widths?
3. What happens when only a few isotopologues, or only the parent, are available?
4. Do the stated uncertainties match the errors?

Two further ones are answered more briefly: whether the surface matters beyond its quadratic expansion, and what the molecule's own MP2
minimum gives as the source of the bond targets, compared with offsets from other molecules.

The purpose is not to compete with semi-experimental structures built on high-level force fields, which serve here as the reference. If
the Hessian proves the better prior, one frequency calculation can replace a table of hand-set widths. If it does no better, separate
predicates suffice, and what matters is where they are centred. Either answer tells an analyst what to do.

*Figure 1 (`fig_method`). How theory enters the two kinds of fit, drawn for an invented molecule with one bond and one angle; it shows no
result. (a) A term linear in the bond length moves the minimum of the computed surface E to the target length. Here τ is negative because
the bond must shorten; each curve is drawn with its minimum at zero. (b) The cross is the structure expected before the constants are
used, and the grey band holds the structures that agree with the constants. The ellipses are one and two standard deviations of the prior:
orange, separate widths for bond and angle; blue, the same widths with the correlation given by the surface's force constants. The markers
are the resulting fits. Centre and widths are drawn equal so that only the correlation differs, as in the matched diagonal test
(Sec. 3.7). In the main comparison the centre and the widths of the angles differ as well.*

## 2. Theory

### 2.1 The objective

Let x be the nuclear coordinates and B(x) the rigid-rotor constants of every isotopologue. The fit minimises

  Φ(x) = ½ d(x)ᵀ C⁻¹ d(x) + λ E′(x),  d(x) = Bₑ − B(x).  (1)

Bₑ are the measured constants corrected to equilibrium, C is their covariance (Sec. 3.3), E′ is the shifted energy surface
(Sec. 2.3) and λ, in inverse energy, sets how much the surface counts. In Bayesian terms [Rieping2005; Habeck2006] Eq. (1) is the
negative logarithm of a posterior whose likelihood is Gaussian in the constants and whose prior is proportional to exp(−λE′) near one
minimum of the surface. The prior has the form of a classical Boltzmann distribution with 1/λ in the place of k_BT; at the widths
used here 1/λ corresponds to roughly 20 K at B3LYP and 200 K at HF ⟨to be recomputed⟩. This is not the temperature of the sample; it
only expresses how firmly the surface holds the structure.

### 2.2 Relation to mixed estimation

Near the minimum x₀ of E′ the surface is quadratic, and the prior term becomes

  λ E′(x) ≈ const + ½ (x − x₀)ᵀ λH (x − x₀),  (2)

a Gaussian prior with covariance (λH)⁺. Here x₀ is the minimum of E′, H the matrix of its second derivatives there, and ⁺ the inverse
taken over the internal motions only. Mixed estimation adds instead

  ½ Σₖ [(qₖ(x) − qₖ⁰)/wₖ]²,  (3)

with chosen coordinates qₖ, computed values qₖ⁰ and assigned widths wₖ. Mixed estimation in its general form allows any
covariance for the predicates [TheilGoldberger1961], so Eq. (2) *is* a mixed estimation, one whose predicates cover every
coordinate and whose covariance is the inverse Hessian instead of a diagonal matrix set by the analyst. What is tested here
is that choice of covariance and, for large moves, the anharmonic part of E′.

### 2.3 The shifted surface

The minimum of an inexpensive surface is in the wrong place by a roughly known amount. Following the offset-force idea
[Fogarasi1992], we move it with a term linear in each covalent bond length r_b:

  E′(x) = E(x) − Σ_b τ_b r_b(x).  (4)

The constants τ_b are solved for each molecule so that the minimum of E′ has given target bond lengths (Sec. 3.4). Being
linear in the bond lengths, the term adds no stretching or bending force constant of its own: in internal coordinates that
include the bonds, the Hessian of E′ is that of E at the shifted geometry [AllenCsaszar1993]. Bond angles and torsions are
not targeted. They take the values the surface gives them once the bonds have their targets.

### 2.4 The width

One hand-set width per level of theory, σₓ, fixes λ for each molecule. We choose λ so that the prior by itself gives the
covalent bonds a mean-square standard deviation of σₓ²:

  λ = (1/(n σₓ²)) Σ_b ∇r_bᵀ H⁺ ∇r_b,  (5)

where n is the number of bonds and H the Hessian of E′ at the last point where it was computed; λ is updated with it.
Everything else about the prior follows from H: a stiff bond gets a narrower width than a soft one, an angle gets a width
without anyone choosing it, and coordinates that relax together are correlated.

Equation (5) averages over all displacements, including those that break the symmetry of the molecule, while the fit moves
only along those that keep it. For a set of p equivalent, weakly coupled bonds the prior on their common length is
therefore about √p narrower than σₓ. At HF, where σₓ is 20 mÅ, it is 14 mÅ for the O–H bonds of water and 16 mÅ for the C–H
bonds of formaldehyde. A predicate in mixed estimation has no such factor. This is one of three differences, besides correlation,
between the hybrid fit and the mixed estimation it is mainly compared with. Sec. 3.7 lists them and describes the fits that remove them.

We use σₓ = 20 mÅ for HF/6-31G and 7 mÅ for B3LYP/6-31G(d), estimates of each level's uncorrected bond error made early in development.
Sec. 3.4 compares them with measured errors and Sec. 3.6 gives their history. With MP2 targets the same widths are inherited, not
estimated.

## 3. Methods

### 3.1 Electronic structure

The fit levels are RHF/6-31G and B3LYP/6-31G(d), with analytic gradients and Hessians from PySCF [Sun2020PySCF]. They were
chosen as inexpensive levels with large errors, not as recommended levels for structures. Each fit starts from the level's own minimum.
B3LYP is the variant with the VWN-RPA correlation functional (libxc 402), d functions are spherical, integrals are exact (no density
fitting), and the integration grid is PySCF's level 3. S4 lists the convergence limits, the finite-difference steps and the rule that
decides which atoms are bonded.

### 3.2 Equilibrium constants

Only constants determined in the original studies are used. The equilibrium constants are

  Bₑ = B₀ + ½ Σᵥ aᵥ + ΔB_BO.  (6)

The vibration–rotation constants aᵥ come from second-order vibrational perturbation theory at the fit level: the harmonic
and Coriolis parts from the Hessian, and the anharmonic part from cubic force constants obtained by central differences of
analytic Hessians along the 3N−6 normal coordinates. They are computed once, at the fit level's own unshifted minimum, so that the same corrections serve every method and
both kinds of target. ⟨The change when they are computed at the shifted minimum instead, for one molecule with a C–S and one with a C=O
bond, is given in S2.⟩ When
substitution exchanges the order of two principal axes, their corrections are exchanged with them; the corrections are
otherwise held fixed during the fit. Modes below 50 cm⁻¹ would be left out, and no separate treatment of large-amplitude
motion is applied. The same inexpensive level therefore supplies both the prior and the corrections. B3LYP corrections are
established in semi-experimental work, with larger basis sets than this one [Piccardo2015]; Hartree–Fock cubic constants have a longer
history [Pulay1978] but are not used for accurate structures today. Supporting table ⟨S2⟩ compares them with
published corrections where those exist, and lists the equilibrium inertial defect of every planar species, which would
vanish if the corrections were exact.

ΔB_BO is a small Born–Oppenheimer breakdown term with order-of-magnitude Watson parameters [Watson1980], each given an
uncertainty equal to its value or larger. It scales bond lengths by at most about 25 parts per million, 0.04 mÅ. The
electronic contribution to the moments, which depends on the molecular g tensor, is larger, up to 0.16% for the A constant of
formaldehyde. It is not included in the main fits; Sec. 5.3 gives the fits repeated with it.

### 3.3 Data weights

The covariance of the corrected constants is

  C = diag(σ_ind²) + D R D.  (7)

Each vibrational correction ½Σaᵥ is given a standard deviation of half the largest of three numbers: 15% of the sum of the absolute
values of the harmonic, Coriolis and anharmonic parts of Σaᵥ; the numerical error of the finite differences; and 1 MHz. These standard
deviations form the diagonal matrix D. R correlates the same constant (A, B or C) across isotopologues with coefficient 0.99, because one
force field makes nearly the same error for each of them. A, B and C are not correlated with one another. The independent part σ_ind
combines the measurement and breakdown uncertainties, with a floor of 0.1% of the constant.

That floor decides how much the data can say. It is far above the measurement precision, and the reader should not think of the
full-data fits as ones in which the constants decide the structure. With this floor they do not, for most of these molecules. The
standard deviation the constants alone leave on a bond has a median of 15 mÅ over the 87 bonds of the held-out molecules (linearised
estimate; the 0.1% floor dominates it at both levels), and exceeds 7 mÅ for 67 of them. For comparison, the prior allows 7 mÅ at B3LYP
and 20 mÅ at HF. The prior therefore takes part in every fit here, not only in directions the isotopologues leave open, and the
comparisons show how two priors behave with data of that weight.

The floor stands for what Eq. (6) leaves out, and it is not a realistic picture of that. Errors of the corrections are mostly common to
all isotopologues of a molecule. For H₂CS, published B3LYP and CCSD(T) corrections differ by 0.06 to 0.10% of the constant, but by the
same amount in each singly substituted species to within a few ten-thousandths of a per cent [Muller2019]. An independent floor instead
blurs the small differences between isotopologues, which is where isotopic substitution carries its information: one heavy atom changes a
constant by about 1%, and with an independent 0.1% error a singly substituted species is little more than a repeat of the parent. We keep
Eq. (7) for the main results because it was the program's setting when the comparison was fixed. We add a second error model, the same for
every method, in which the correction error is a common 0.1% along each principal axis of the parent and only 0.01% is independent
(*shared-error weights*). Attached to the parent's axes, the common part also stays right when substitution turns the axes. In Eq. (7) it
does not, because R goes by the label of the constant; seven of the held-out rings have species whose *a* axis is turned by more than 20°
(furan, oxazole, 1,2,4-triazole, pyridine, pyrimidine, benzene, aziridine) [Esselman2026; Mehalko2026]. Sec. 4.5 also gives the main fits with the
floor of Eq. (7) lowered.

Neither the floor nor its form was chosen for this paper, but both have a history. Another use of the same 0.1%, as a bound on the total
uncertainty, more than halved the HF error of the 13 molecules then held out and was dropped because it gave overconfident uncertainties
on molecules outside that set. Weights sized by the difference between two levels of theory gave a mean bond error of 0.7 mÅ on ten held-out
molecules at B3LYP, against 1.9 mÅ with Eq. (7); they were developed on these molecules and are not used here. The weights of this paper
are therefore not the most accurate ones we know.

### 3.4 Bond targets

*Class offsets.* A class is a pair of elements, so C–C and C=C share one offset: the mean theory-minus-reference error of
the bonds of that class in a pool of reference molecules. The corrected lengths are not simply theory minus offset. They come
from a least-squares geometry that weighs the corrected bond lengths against the angles of the theory minimum (a departure of 1° from a
theory angle counts as much as one of 0.02 Å from a corrected length), so that in a small or strained ring, where bonds and angles cannot
all be had, a target can miss its corrected length. ⟨By up to 20 mÅ, in thiophene and thiazole at HF; every target is listed in S1.⟩ The
pool has 36 reference molecules at B3LYP and 34 at HF, because two of the 36, hydrogen peroxide and isothiocyanic acid, have a differently
shaped minimum at that level; they contribute 97 and 94 bonds. Four of these molecules are also scored below, as a separate
group; the other 32 serve only as references, 23 of them from Ref. [Piccardo2015]. All are equilibrium or semi-experimental
equilibrium structures, and a bond counts only if its stated uncertainty is at most 0.5 mÅ. Classes without a reference (N–N,
N–O, S–O) get no offset. The offsets and every contributing bond are in S3.

*MP2 targets.* The targets are the bond lengths of the molecule's own frozen-core MP2/cc-pVTZ minimum, found by a
quasi-Newton search from the fit-level minimum. These targets need no reference molecules, although σₓ still rests on some.

For either kind, the τ_b are found by Newton iteration on the real surface until every bond is within 0.1 mÅ of its target,
with equal τ for symmetry-equivalent bonds. If that fails, or the MP2 search does, the molecule is excluded from every table
at that level and listed.

*How good the targets are.* Table 1 sets the widths of the prior against the errors of the bond lengths it is centred on. After the
offsets, the errors are 1.4 to 2.5 times smaller than σₓ; before them they are larger. The average hides a difference between kinds of
bond, shown in Table 2 for each reference molecule corrected by offsets from the others. The offsets work for bonds to hydrogen at both
levels and for sulfur and halogens. For bonds among C, N and O they help at B3LYP but barely at HF, because at HF the sign of the error
depends on the bond order, which a class ignores. The four C=O bonds of the pool are 5–7 mÅ too long at HF; the C–O offset, set mostly by
single bonds, makes them 7–9 mÅ too short. Six held-out molecules contain C=O. MP2/cc-pVTZ errs the other way on the same bond, by 5–7 mÅ
too long. That basis also lacks the tight d function that sulfur needs [Martin1998; Martin1999SO3], and MP2 with it makes the S–O bonds of
sulfur dioxide 29 mÅ too long.

*Table 1. Errors of bond lengths before any fit, against the prior width (mÅ). Pool rows are rms values over 94 (HF) or 97 (B3LYP) bonds;
held-out rows are means over molecules of each molecule's rms. They use theory minus the class offset, before the compromise with the angles.
The last two rows are the quantity by which the final offsets were accepted (Sec. 5.3), so they are not an independent check.*

| | HF/6-31G | B3LYP/6-31G(d) |
|---|---:|---:|
| prior width σₓ | 20 | 7 |
| reference pool, uncorrected | 27.5 | 10.3 |
| reference pool, after offsets, same molecules | 8.0 | 3.2 |
| reference pool, after offsets, each molecule left out in turn | 10.4 | 3.8 |
| held-out molecules after offsets, 19 | 14.4 | 4.4 |
| the same without sulfur dioxide, whose bond has no offset | 8.3 | 2.8 |
| held-out molecules, MP2 targets | ⟨…⟩ | ⟨same⟩ |

*Table 2. RMS errors by kind of bond in the reference pool (mÅ), uncorrected and after offsets from the other molecules. A bond without
another molecule in its class is left out.*

| bonds | HF: n | uncorrected | corrected | B3LYP: n | uncorrected | corrected |
|---|---:|---:|---:|---:|---:|---:|
| to hydrogen | 49 | 11.4 | 3.8 | 50 | 7.3 | 1.9 |
| C–C, C–N, C–O | 29 | 12.5 | 10.6 | 29 | 5.9 | 3.6 |
| with S, Cl or F | 14 | 65.2 | 13.7 | 15 | 20.7 | 6.8 |
| O–O | 2 | 21.2 | 42.3 | 3 | 6.8 | 8.0 |

### 3.5 Minimisation and uncertainties

Equation (1) is minimised by damped Gauss–Newton steps in internal coordinates inside a trust region, with the gradient and
Hessian of E′ added to the normal equations. Steps are projected onto the displacements that keep the point group, so
isotopic substitution cannot lower the symmetry of the fitted structure. ⟨Pending the author's decision: in the runs reported
here the step is solved inside that space from the start. The program's default projects a step solved in the full space,
which stops up to 0.7 mÅ short of the optimum when an isotopologue breaks the symmetry; 12 of the 19 held-out molecules have
such species.⟩ Between quantum calculations E′ is represented by its quadratic model about the last computed point: the
gradient is recomputed after a move of 0.005 Å (rms), the Hessian after every one to eight gradients. At convergence the
Hessian is recomputed at the answer and the fit is converged again.

Three starts are used, the theory minimum and two copies with 0.03 Å random displacements that keep the point group. Among
the starts whose residuals agree with the best (within the larger of a factor of two and 0.05 MHz), the one with the lowest
E′ is reported. This is a rule for choosing among nearly equivalent answers, not a search for the lowest Φ; ⟨the spread
between the starts is at most … mÅ⟩.

The reported standard deviations are those of the Gaussian approximation to the posterior at the answer: the inverse of the
second derivative of Φ over the symmetry-allowed internal directions. They are not rescaled by the residuals.

### 3.6 Test set

The 28 molecules fall into three sets (S2 lists every reference, its source and every constant fitted).

- *Held out, 19 molecules.* None contributes to the offsets. Eleven are rings: aziridine, cyclopropanone, furan, thiophene,
  oxazole, thiazole, 1,2,4-triazole, maleic anhydride, benzene, pyridine and pyrimidine. Eight are small or open-chain molecules:
  formaldehyde, thioformaldehyde, ketene, formic acid, acrolein, sulfur dioxide, hydrazoic acid and dimethyl ether. All are planar
  except aziridine, cyclopropanone and dimethyl ether, and dimethyl ether is the only one with large-amplitude motion (two methyl
  rotors).
- *Also in the offsets pool, 4 molecules:* water, ozone, vinyl fluoride and chlorofluoromethane. Reported apart.
- *No equilibrium reference, 5 molecules:* acetyl fluoride, fluoroacetylene, fluoroethane, formyl fluoride and isocyanic
  acid. The references we use for them are substitution or effective structures, so differences from them are not errors of
  an equilibrium structure. (Equilibrium structures have been published for some of them; we have not adopted them.) Reported
  apart, never averaged with the others.

The last two groups are the nine molecules on which σₓ was set. The numbers 20 and 7 mÅ have not changed since. The meaning of σₓ in
Eq. (5) was changed once, on evidence that included six held-out molecules. A narrower width, set molecule by molecule, was tried later
at B3LYP under another data weighting and dropped: the mean error of all 19 molecules then scored rose from 1.05 to 1.15 mÅ, with ten of
the present held-out molecules worse (1.08 to 1.29) and four of five others better. σₓ is therefore not independent of the test set.

"Held out" means held out of the offsets. It does not mean unseen. Table 3 gives the dates from the project's version
history. Several choices were made with scores of held-out molecules in view: the definition of the classes, the addition of the C–S
references, the correlated weights and the default kind of target. All 19 were used for one decision, the refit of the offsets (Sec. 5.3). We
therefore call no molecule untouched. No parameter was fitted to any of them.

*Table 3. When the held-out molecules entered the benchmark, and what was decided when. Numbers are mean rms bond errors of held-out
molecules in the version of that day.*

| date (2026) | molecules added | decisions of the same period |
|---|---|---|
| 26–27 Nov | formaldehyde, ketene, pyrimidine, sulfur dioxide, thioformaldehyde, thiophene | present meaning of σₓ |
| 1–4 Dec | formic acid, thiazole, aziridine, acrolein, maleic anhydride, pyridine, benzene | classes kept as pairs of elements, not split by bond order (12 molecules; splitting: HF 3.54 to 3.14 mÅ, B3LYP 1.87 to 1.93) |
| 17–18 Dec | – | six C–S references added after the offsets had hurt the sulfur rings (three molecules, B3LYP 3.27 to 2.65 mÅ); class offsets and correlated weights become defaults; MP2 targets found better than class offsets (HF, 13 molecules, 3.20 to 2.21 mÅ; B3LYP, five, 1.29 to 0.95) but not made the default; another use of the 0.1% floor tried and dropped |
| 24–25 Dec | cyclopropanone, furan, 1,2,4-triazole, oxazole, hydrazoic acid | a narrower prior tried and dropped; MP2 targets found no better under another data weighting (B3LYP, ten, 0.69 to 0.78 mÅ); class offsets stay the default |
| 29 Dec | dimethyl ether | offsets refitted on equilibrium references; final version |

The references are semi-experimental structures from the literature, most of them determined from the same published
constants that we fit. The comparison therefore does not test the measurements. With the full data it tests whether an
inexpensive force field, a bias-corrected prior and generic weights recover what a dedicated high-level analysis obtained
from those constants. With reduced data it tests how much of that structure survives when most of the constants are withheld.

### 3.7 Methods compared

Table 4 lists every method. All fits use the constants of Eq. (6).

*Table 4. The methods compared. ME, mixed estimation. Targets, the corrected bond lengths of Sec. 3.4 (class offsets or MP2, run
separately). Shifted minimum, the minimum of E′. σₓ is 20 mÅ at HF and 7 mÅ at B3LYP. Own weights: each constant has its own standard
deviation, without the 0.1% floor and without correlation between isotopologues.*

| name | bonds centred on | angles centred on | widths | data weights | role |
|---|---|---|---|---|---|
| hybrid fit | targets | the shifted minimum | from H, Eq. (5) | Eq. (7) | the method |
| ME, same weights | targets | theory minimum | σₓ; 1.5° (HF), 0.525° (B3LYP) | Eq. (7) | **main comparison** |
| ME, own weights | targets | theory minimum | as above | own | usual weighting |
| ME, theory | theory minimum | theory minimum | as above | own | no bias correction |
| targets alone | targets | – | – | no data | what the data add |
| fixed quadratic | as the hybrid | as the hybrid | as the hybrid | Eq. (7) | the surface beyond its expansion |
| *added after review* | | | | | |
| ME, same weights, symmetry held | targets | theory minimum | as in the main comparison | Eq. (7) | must agree with it |
| matched diagonal | targets | the shifted minimum | the hybrid's own, uncorrelated | Eq. (7) | correlations |
| width per distinct bond | as the hybrid | as the hybrid | σₓ for each distinct bond | Eq. (7) | the √p of Sec. 2.4 |
| frequency calculation only | as the hybrid | linear response | from H at the theory minimum | Eq. (7) | is one Hessian enough? |
| no prior | – | – | – | Eq. (7) | what the prior adds |
| MP2 predicates, tight | MP2/cc-pVTZ | MP2/cc-pVTZ | 3 mÅ; 0.3° | Eq. (7) | tight hand-set widths |

*The main comparison* sets the hybrid against mixed estimation with the same constants, weights and bond targets. The angle
widths of the latter are close to the levels' measured angle errors (1.48° at HF and 0.49° at B3LYP, Sec. 4.4), so it is not handicapped by
a poor choice. ⟨The effect of halving and doubling them is given in S1.⟩ It answers question 1, which prior gives better structures as it
stands, and nothing finer. The two priors differ in three respects besides correlation: the hybrid is narrower on sets of equivalent bonds
(Sec. 2.4), it leaves the angles more freedom (rms standard deviation 2.71° against 1.5° at HF, 0.95° against 0.525° at B3LYP), and its
angles are centred on the shifted minimum. A better score for the hybrid would therefore not show that its correlations are right.

*The matched diagonal prior* removes those three. It puts a predicate on every distinct bond and on every distinct valence angle that the
symmetry leaves free, centred on the shifted minimum. Its widths are in proportion to those the surface itself gives, scaled so that the
prior as a whole has the surface's rms bond and rms angle standard deviations over the symmetry-allowed displacements; single widths can still
differ, most in small rings, and both sets are listed in S1. What is left between it and the hybrid is the correlation between coordinates.

*The fixed quadratic* is the hybrid fit with E′ replaced by its second-order expansion about the shifted minimum, computed there once. For a
Morse-like bond the difference should be about 1.5aΔ², with a ≈ 2 Å⁻¹ and Δ the distance from target to answer: a few hundredths of a
milliångström for 3 mÅ, 0.2 mÅ for 8 mÅ. Only bonds without an offset at HF should show more. The *frequency calculation only* goes further. It
takes one Hessian at the uncorrected theory minimum and moves its centre to the targets by linear response, so nothing but an ordinary
frequency calculation is needed. If it matches the hybrid, the method is mixed estimation with that calculation as covariance.

*MP2 predicates, tight*, centres every bond and angle on the MP2/cc-pVTZ minimum with widths of 3 mÅ and 0.3°. It shows what tight hand-set
widths do. It is not published practice, which corrects such values, takes them from higher levels and uses better force fields and tighter
data weights. The *no prior* fit is made where the constants fix every bond to better than 0.1 Å.

*Symmetry in the baselines.* As run, the mixed-estimation fits tie equivalent bonds and angles together but are otherwise free,
and a planar molecule can pucker, because angle predicates of one degree resist that only weakly and because leaving the plane can absorb a
negative inertial defect left by imperfect corrections. In formaldehyde at HF the atoms move by 28 mÅ out of the plane. We found this after the main
comparison had been fixed, and repeated the same fits held in the point group. On that molecule the held fit has the larger error (0.39
against 0.17 mÅ). We do not know the direction for the others, so both versions are reported side by side and question 1 gets a direction only if they agree.

As a marker of cost we also give frozen-core CCSD(T)/cc-pVTZ minima for nine small molecules ⟨names⟩. Their bonds are themselves a few milliångström
too long, and about 20 mÅ for S–O, so they say nothing about the accuracy CCSD(T) can reach.

### 3.8 Reduced data

Each held-out molecule except benzene is also fitted to two smaller sets. (For C₆H₆ the source prints one constant, and the program needs
three.) The *single substitution* set is the parent with every species that carries exactly one substituted heavy atom and no deuterium (3
to 7 species). The *parent* set is the parent alone. The corrections, targets, widths and baselines are unchanged. For sulfur dioxide the
first set is the full set. Both sets were fixed before any of these runs, but not blindly: test runs of formaldehyde at HF had shown larger
errors for the hybrid than for mixed estimation (1.6 against 0.3 mÅ with single substitution, 2.0 against 0.3 mÅ with the parent alone).

With the independent 0.1% floor the single-substitution set carries little more information than the parent repeated (Sec. 3.3). A null
result there says nothing about isotopic data in general, so question 3 is answered with the shared-error weights beside Eq. (7).

*Good corrections, few isotopologues.* The case where a prior matters most in practice is an analyst with high-level corrections and
natural-abundance species. For the ⟨n⟩ held-out molecules whose sources print computed corrections of a high level for each species ⟨names⟩, we
repeat the full, single-substitution and parent fits with those corrections and weights to match: the stated uncertainty, a common 0.01%
and an independent 0.001%. The reference structures were fitted with the same corrections, so with the full data this checks the
arithmetic more than the method; the reduced sets are the test.

### 3.9 Scores and statistics

The bond error of a molecule is the rms difference from the reference over its distinct bonds, and the angle error the same over
the angles listed with the reference. A group's error is the mean over its molecules. All averages with the full data are over the same
molecules for both kinds of target, those for which the hybrid, the main mixed-estimation fits and the targets themselves are valid: at
most 18. Sulfur dioxide is left out because its only bond has no class offset; its results with MP2 targets are in S1. The reduced-data averages also
leave out benzene (at most 17). The fit without a prior exists only where the constants determine the structure, and is compared with the hybrid on those
molecules alone.

*Rules fixed before the results.* Differences are hybrid minus the other method, so a negative value favours the hybrid. Six comparisons are
primary, all against mixed estimation with the same weights: the full and the single-substitution data with class offsets and the full data with MP2
targets, each at both levels. For each we give the mean paired difference in bond error with an interval taken at each end as the wider of the paired t
interval and a bootstrap over molecules. The verdict rests on the interval corrected for six comparisons (99.2%); the 95% interval is shown
beside it. One method is more accurate if the corrected interval excludes zero. The two are equivalent if it includes zero and lies within 10% of
the baseline's mean error. Otherwise the comparison is undecided. A verdict stands only if the baseline held in symmetry gives the same one. Each
primary comparison is repeated without the most influential molecule and without the six molecules whose references are in dispute (Sec. 5.3).
Every other comparison is given as a difference with its 95% interval and no verdict.

*When they were fixed.* A first version of these rules was written before the final runs. At that time we had seen results of the final or a near-final
version for formaldehyde and dimethyl ether, and tables of other held-out molecules from earlier versions, including earlier versions of this comparison, whose
direction we knew. Two internal reviews then led to the analyses so marked in Table 4 and to stricter rules (the correction for six, the 10% margin in place
of 0.5 mÅ, the agreement of both baselines). They were recorded when only scores of the hybrid itself for ⟨acrolein and oxazole at HF⟩ had been read from the final
runs, and no comparison.

*What the comparisons can show.* An average over 18 molecules can miss a real difference. Before reading any score we simulated the comparisons
with the actual constants, weights and Hessians. True structures were drawn around the prior's centre with errors of the size in Table 1, either from
the surface's covariance or from the matched diagonal one. ⟨Expected difference, chance of each verdict: hybrid against the matched diagonal prior; hybrid against
mixed estimation.⟩ ⟨If confirmed: even if the inverse Hessian were exactly right, the hybrid would beat the matched diagonal prior by only a few hundredths of a
milliångström, and it would beat mixed estimation about as often if it were wrong. Average bond errors therefore cannot answer question 2.⟩

*Testing the covariance itself.* Nothing guarantees that the errors of an electronic-structure method are distributed like thermal
displacements on its own surface, which is the central assumption of the method. The energy cost of a geometry error, ½ΔᵀHΔ, has been studied mode by mode
[Vuckovic2020], but not, to our knowledge, as a prior. We test the assumption without rotational data on the 23 reference molecules from Ref. [Piccardo2015], none of them held out. Each molecule's
surface is shifted to targets from offsets of the *other* molecules, as in the fits, and we take the difference between the reference and the
shifted minimum in every distinct bond and angle. We compare its likelihood under the prior covariance (λH)⁻¹, with λ from Eq. (5) for each molecule,
with that under the matched diagonal prior, with one free scale each for all molecules. The surface's covariance is preferred if its likelihood is higher and
a simulation under the diagonal model reaches the observed gain in fewer than 5% of cases, the diagonal one if the reverse holds; otherwise the
test is undecided. Being preferred to one rival does not make a covariance right, so each is also checked by itself: at its best scale, are the whitened
errors as even as normal ones would be? Two more priors are given for comparison: the separate predicates of the main comparison, and errors that act
like random forces along the bonds (covariance H⁻¹(Σ_b ∇r_b∇r_bᵀ)H⁻¹), which is what the offset-force picture suggests. ⟨Chance of the right verdict with 23
molecules.⟩ The result is repeated without the most influential molecule.

*Uncertainties* are judged by z = (fitted − reference)/(reported standard deviation) for each bond. The reference's own uncertainty
is not included in z. For a perfectly calibrated posterior on these molecules the rms z of the group would fall between ⟨0.8 and 1.2⟩ in 95% of cases; below that band the
stated widths are too wide, above it too narrow. Because the prior is wider than the errors of its centre (Table 1), we expect about ⟨0.4 to 0.5⟩.

Times are CPU times on one thread of one machine (⟨CPU; up to four jobs ran side by side⟩), from the molecular formula to the answer: the theory minimum, the
corrections, the shift, any MP2 search and all three starts. Mixed estimation needs the same corrections and targets, so its own least-squares
time, a fraction of a second, is not a fair measure of its cost, and we give both. CCSD(T) times are compared on the same nine molecules.

## 4. Results

⟨Every number in this section comes from the runs of commit 6531649.⟩

### 4.1 Accuracy with the full data

⟨Table 5: mean bond and angle error by group and level for every method of Table 4 and both kinds of target. Figure 2: bond error
of each held-out molecule.⟩

⟨Main comparison in the words fixed in Sec. 3.9, with class offsets first; the same with the symmetry of the baseline held; without the
most influential molecule and without the six disputed references. Which molecules the hybrid loses on, by name.⟩

### 4.2 Correlation, width and the real surface

⟨Hybrid against the matched diagonal prior, beside the simulated chance of seeing a difference; against one width per distinct bond.
Table 6: real surface against fixed quadratic and against the frequency calculation only, per level and group, with the largest change
for any molecule.⟩

### 4.3 Reduced data

⟨Table 7 and Figure 3: mean bond error against data set for the hybrid, mixed estimation and the targets alone, with bonds to
hydrogen shown apart; the same with shared-error weights. Table 8: the molecules with published high-level corrections.⟩

### 4.4 Do the errors follow the inverse Hessian?

⟨To be rerun with the released script on the 23 reference molecules; the values below come from Hessians stored during development, for 18
molecules at HF and 19 at B3LYP.⟩ With λ from Eq. (5), the prior's standard deviations for individual bonds run from 13 to 27 mÅ at HF and
from 4 to 9 mÅ at B3LYP. Its standard deviations for valence angles have an rms of 2.71° and 0.95°. The ratio of angle to bond width is
0.14° per mÅ at both levels.

On the 23 reference molecules, the rms bond error after class offsets (each molecule corrected with offsets from the others) is
8.7 mÅ at HF and 2.9 mÅ at B3LYP, and the rms angle error of the theory minimum is 1.48° and 0.49°. The ratio is 0.17° per mÅ at both
levels by rms, and 0.12° and 0.18° by medians. At HF two outliers supply much of either rms: ammonia, which that level makes too flat by
9°, and the O–O bond of dioxirane, without which the bond error is 7.3 mÅ. On average, then, the surface divides its doubt between bonds and angles to within a factor of about 1.5 of the
way the real errors do. An average says nothing about individual correlations. ⟨The likelihood test: gain, simulation, verdict and chance of
the right verdict, per level; whether each candidate describes the errors by itself; the same without the most influential molecule.⟩

### 4.5 What the constants decide

⟨Share of the structure fixed by the constants, tr[(F + λH)⁻¹F]/k, where F = JᵀC⁻¹J is the information in the constants (J is the derivative
of B with respect to the k symmetry-allowed displacements), and the standard deviation of a bond from the constants alone, for the full
and reduced sets. Table 9: mean bond error of the hybrid, mixed estimation, the matched diagonal prior and the fit without a prior with Eq.
(7), with the floor of Eq. (7) at 0.03 and 0.01%, and with shared-error weights. The weights of the main results are not chosen from this
table.⟩

### 4.6 Uncertainties

⟨Table 10 and Figure 4: rms z by group and level against the band and the expectation of Sec. 3.9, and the cumulative distribution of |z|
against the normal one.⟩

### 4.7 Offsets against MP2 targets

⟨Same tables, read across the two kinds of target. MP2/cc-pVTZ has its own bias: its C=O bonds are 5–7 mÅ too long, and its S–O bonds 29 mÅ.⟩

### 4.8 Cost

⟨Table 11 and Figure 5: median CPU time and bond error for theory, the hybrid with either target, and CCSD(T)/cc-pVTZ, on the same nine
molecules; the hybrid's time for all 19 apart.⟩

## 5. Discussion

### 5.1 What the prior contributes

⟨To be written from Secs. 4.1–4.5.⟩ With the weights of Eq. (7) the prior takes part in every fit here (Sec. 3.3). The comparisons do not
show how either prior would behave in an analysis that trusts high-level corrections to a few parts in 10⁵. There the constants of a *full*
set of isotopologues fix the structure and the prior hardly matters; with few isotopologues it still does, and Table 8 is the only evidence
we have on that case.

### 5.2 When to use it

⟨To be written from Secs. 4.3 and 4.8.⟩

### 5.3 Limits

*The corrections are the weakest physical input.* They come from HF or B3LYP cubic force fields with a small basis. The 15%
uncertainty assigned to them is an assumption, not a measurement.

*The electronic contribution is left out of the main fits.* It scales with the electron-to-proton mass ratio times the diagonal elements of
the g tensor, and most of the held-out references include it, so leaving it out counts against every method here. ⟨Repeated with g tensors
computed at B3LYP/6-31G(d) for every held-out molecule, the mean bond errors change by … and the main comparison by ….⟩ In a development
version, with measured g tensors for five molecules, the bond error of the hybrid fell by 0.18 mÅ for formaldehyde, 0.51 mÅ for
thioformaldehyde and 0.03 mÅ for sulfur dioxide, and rose by 0.18 mÅ for ozone (0.476 to 0.653) and 0.01 mÅ for water (0.207 to 0.221).

*The offsets are coarse.* A class ignores bond order, so C=O and C–O share one offset (Table 2), and some classes rest on few bonds: C–N on
three, O–O on two or three. Bonds of a class without references keep the level's full error unless the data correct it; hydrazoic
acid, 1,2,4-triazole and sulfur dioxide have such bonds.

*The test set shaped the program.* Besides the history in Table 3, one decision used all 19 molecules. The offsets were refitted
once, against equilibrium structures only, after an earlier version had used some substitution and effective structures. The rule, set
beforehand, was to adopt the new table if the mean error of the held-out molecules' bond targets, before any fit, did not rise at
either level. It fell from 17.35 to 14.42 mÅ at HF and from 4.94 to 4.41 mÅ at B3LYP (without sulfur dioxide, from 11.43 to 8.34 and
from 3.39 to 2.83). The choice of class offsets over MP2 targets as the program's default was also made with held-out scores in view.
The MP2-target results do not depend on the offsets, but they share σₓ and the floor.

*Some references are less certain than printed.* For six held-out molecules the source prints two structures, obtained with corrections from two
methods, that differ by more than 0.5 mÅ in some bond: aziridine (1.27 mÅ), formic acid (1.10), dimethyl ether (1.00), maleic anhydride (0.80),
thioformaldehyde (0.66) and acrolein (0.60). The primary comparisons are repeated without them. Ref. [Piccardo2015] does not state the confidence level of its uncertainties. Two C–S
references (1,2,4-thiadiazole and isothiocyanic acid) meet the 0.5 mÅ limit only when their published intervals, 0.6 and 0.7 mÅ, are
read as 95% half-widths. For furan and oxazole, recent work revised the structure after treating the rotation of the principal axes
[Esselman2026; Mehalko2026].

*The set is small and mostly rigid.* It holds closed-shell molecules of up to twelve atoms, with first- and second-row elements. At
most 18 molecules enter the averages and 17 those of the reduced sets; Sec. 3.9 says what such averages can and cannot show. The
methyl torsions of dimethyl ether are treated like any other vibration. Nothing here speaks to open-shell, metal-containing or floppy
molecules, or to molecules with several conformers.

*Two levels of theory.* We expect better levels to need smaller corrections and to allow narrower priors, but we have not shown it. A
double-hybrid functional with a triple-zeta basis costs about as much as the MP2 step used here and gives better geometries and force
fields; whether an energy prior still helps there is open.

## 6. Conclusions

⟨To be written from the results.⟩

## Data and code availability

The program, the benchmark scripts, the configurations and every raw result file (one per molecule, level and method, with its commit,
package versions and timings) are at ⟨repository and archive DOI⟩. Each fit also stores its constants, weights, gradient and Hessian, so
that the least-squares comparisons can be repeated without a quantum-chemistry program. The fits come from commit 6531649 and
the analysis from commit ⟨…⟩. ⟨A clean installation of both from the pinned package versions reproduced two of the stored results to the last
digit; to be repeated at these commits.⟩

## Use of AI tools

Program development, the benchmark scripts, the literature search, the internal reviews mentioned in Sec. 3.9 and drafts of this text were
produced with the help of an AI assistant (Claude, Anthropic; ⟨model versions and period of use, to be completed by the author⟩). ⟨The author
directed the work, confirmed the comparison rules, exclusions and interpretation, checked the results and the references, and takes full
responsibility for the content. To be signed only when true; the journal's own policy decides the wording and place of this statement.⟩

## Conflicts of interest

⟨None.⟩

## Supporting information

- S1. Results for every molecule, method and level, with excluded molecules and the reason, and sulfur dioxide with MP2 targets; every bond
  target; the widths of the three priors for every bond and angle; sensitivity of the baseline to its angle widths.
- S2. Reference structures with sources and uncertainties; every rotational constant fitted; corrections against published ones,
  equilibrium inertial defects, and corrections computed at the shifted minimum for two molecules.
- S3. The bond-class offsets, every contributing bond, and the reference pool.
- S4. Electronic-structure settings and numerical limits, configurations, package versions and the commands that reproduce every table and figure.
- S5. The fixed-quadratic comparison and the reduced-data results for every molecule.
- S6. The rules of Sec. 3.9 as recorded, with their dates, and the simulations behind them.

## References

BibTeX keys refer to `references.bib`.
