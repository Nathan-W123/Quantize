# Molecular equilibrium structures from rotational constants with an inexpensive, bias-corrected quantum energy surface as the prior

*Working draft, revised after review round 1. The Google Doc in the author's Drive will carry the same text. Items in
⟨angle brackets⟩ wait for the runs of commit 6531649 or for a decision of the author; no result is written before its run
exists. The file and line behind every statement in the methods are in `methods_code_map.txt`.*

⟨First author⟩, ⟨affiliation⟩

## Abstract

⟨Answer to question 1 in one sentence, with class offsets, at both levels.⟩ When isotopologues are too few to fix a
molecular structure, computed bond lengths and angles are usually added to the least-squares fit as extra observations
with hand-set uncertainties (mixed estimation). We test an alternative: the energy surface of one inexpensive level of
theory enters the fit directly, so that its Hessian supplies a covariance over all coordinates, scaled by one width per
level that is also set by hand. A linear term in each bond length first moves the minimum of the surface to corrected
bond lengths, from element-pair offsets measured on reference molecules or from the molecule's own MP2/cc-pVTZ minimum.
The vibrational corrections come from the same inexpensive level, HF/6-31G or B3LYP/6-31G(d), and not from the correlated
force fields used in accurate semi-experimental work. Nineteen molecules with published equilibrium structures are kept
out of the offsets; most of them were seen while the program was developed. With class offsets, the mean over molecules
of the rms bond error is ⟨x⟩ and ⟨x⟩ mÅ, against ⟨z⟩ and ⟨z⟩ mÅ for mixed estimation on the same constants, weights and
bond targets (difference ⟨interval⟩). With only the parent and its singly substituted heavy-atom species it is ⟨x⟩ and
⟨x⟩ against ⟨z⟩ and ⟨z⟩. ⟨One sentence on what the correlations of the prior add, from the matched diagonal prior.⟩

## 1. Introduction

Rotational spectroscopy measures the moments of inertia of a molecule to seven or more digits. Two other things limit the
structure they give. The measured constants belong to the vibrational ground state and must be corrected to equilibrium.
And a molecule has more structural parameters than one species has constants, so several isotopologues are needed. The
semi-experimental method [Demaison2011; DemaisonVogt2020; Piccardo2015; Penocchio2015] answers the first point with
computed vibration–rotation corrections and the second with isotopic substitution. With corrections from a correlated
cubic force field and a full set of isotopologues it reaches a few tenths of a milliångström, and in the best cases less
[Zdanovskaia2025].

Often the isotopologues do not suffice. Atoms near a principal axis or plane barely affect the moments, and enriched
samples may not exist. The missing information then has to come from theory. In mixed estimation [TheilGoldberger1961;
Demaison2011; VogtSugars2016; Vogt2018; Mendolicchio2017], computed bond lengths and angles are added to the least-squares
system as extra observations, or predicates, each with an assigned uncertainty. Gas electron diffraction has long done the
same through restraints: SARACEN uses flexible restraints on computed parameters [Blake1996; Brain1996; Mitzel2003], and
the UNEX program adds a regularisation term toward computed values [Vishnevskiy2012]. The Moscow group's regularising
algorithm keeps both the geometry and the force field close to their ab initio values, with one regularisation parameter
in front of the sum of squared deviations [Kochikov1998; Kochikov1999; Kochikov2000; Kochikov2001; Kuramshina2017].

In all of these, theory enters as a list of values, and the analyst decides how far to trust each one, or trusts them all
by a common multiplier. The calculation itself knows more. Its Hessian says that a bond is stiff and a ring angle is not,
and that moving one coordinate relaxes others. Crystallography uses this in quantum refinement, where the energy of a
quantum calculation replaces empirical restraints in the target function [Ryde2002; Ryde2003; Zheng2017; Zubatyuk2025].

A quantum energy also brings its level's systematic error into the fit, and at an inexpensive level that error is far
larger than the precision of rotational data: HF/6-31G makes C–F bonds 26–35 mÅ too long in the reference molecules used
here. Such errors are regular. They depend mostly on which two atoms are bonded, and there are known ways to use this.
Pulay's group corrected low-level geometries with "offset forces" along the bonds [Fogarasi1992], and Sigfridsson and Ryde
carried such forces into a joint fit to crystallographic data and a quantum energy [Sigfridsson2002; Ryde2003]. Bond
lengths corrected by element pair improve computed geometries [Piccardo2015; Penocchio2015] and already serve as
predicates in rotational structure fits [Ceselin2021; DemaisonLievin2024].

Every ingredient of this paper is therefore known: a quantum energy in the target function, a linear term that shifts its
minimum, and bias-corrected bond lengths as prior centres. What we have not found in the literature is their combination in
a fit to rotational constants, where the prior covariance is the inverse Hessian of one inexpensive calculation scaled by a
single width per level, and above all a controlled test of whether that covariance helps. That test is the subject of the
paper. We call the method the *hybrid fit*.

The questions are narrow:

1. Does the surface make a better prior than separate predicates with the same bond targets, given identical data?
2. If so, is it because of the correlations in the Hessian, or because of the widths it implies?
3. Does the surface itself matter, or only its quadratic expansion?
4. What happens when only a few isotopologues, or only the parent, are available?
5. What does correcting the bias from the molecule's own MP2 minimum give, compared with offsets from other molecules?
6. Do the stated uncertainties match the errors?

The purpose is not to compete with semi-experimental structures built on high-level force fields, which serve here as the
reference. It is to see how much structure an inexpensive calculation can add to the constants at hand.

*Figure 1 (`fig_method`). A drawing of the method for a made-up molecule with one bond and one angle; it shows no result. (a) A linear
term moves the minimum of the surface E to a target bond length. (b) The rotational constants allow a band of structures. Mixed
estimation picks the point in it that is likeliest under separate widths for the bond and the angle; the hybrid fit uses the widths and
the correlation of the surface's Hessian. Ellipses are drawn at one and two standard deviations.*

## 2. Theory

### 2.1 The objective

Let x be the nuclear coordinates and B(x) the rigid-rotor constants of every isotopologue. The fit minimises

  Φ(x) = ½ d(x)ᵀ Σ⁻¹ d(x) + λ E′(x),  d(x) = Bₑ − B(x).  (1)

Bₑ are the measured constants corrected to equilibrium, Σ is their covariance (Sec. 3.3), E′ is the shifted energy surface
(Sec. 2.3) and λ, in inverse energy, sets how much the surface counts. In Bayesian terms Eq. (1) is the negative logarithm
of a posterior whose likelihood is Gaussian in the constants and whose prior is proportional to exp(−λE′) near one minimum
of the surface. The prior has the form of a classical Boltzmann distribution with 1/λ in the place of k_BT; at the widths
used here 1/λ corresponds to roughly 20 K at B3LYP and 200 K at HF ⟨to be recomputed⟩.

### 2.2 Relation to mixed estimation

Near the minimum x₀ of E′ the surface is quadratic, and the prior term becomes

  λ E′(x) ≈ const + ½ (x − x₀)ᵀ λH (x − x₀),  (2)

a Gaussian prior with covariance (λH)⁺, where H is the Hessian. Mixed estimation adds instead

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
only along those that keep it. For a set of m equivalent, weakly coupled bonds the prior on their common length is
therefore about √m narrower than σₓ. At HF, where σₓ is 20 mÅ, it is 14 mÅ for the O–H bonds of water and 16 mÅ for the C–H
bonds of formaldehyde. A predicate in mixed estimation has no such factor. This is one of two ways in which the main
comparison mixes the shape of the prior with its width; Sec. 3.7 describes the control for it.

We use σₓ = 0.020 Å for HF/6-31G and 0.007 Å for B3LYP/6-31G(d). These round values were set early in development as
estimates of each level's uncorrected bond error, on nine molecules (Sec. 3.6). The numbers have not changed since, but
their history is not free of the test set. The meaning of σₓ in Eq. (5) was changed once, on evidence that included six
held-out molecules. A narrower width, set molecule by molecule, was tried later and dropped: it made ten held-out molecules
less accurate (1.08 to 1.29 mÅ on average) and four of five others more accurate. Table 1 sets the widths against measured errors of the bond targets.

*Table 1. RMS errors of the bond targets (mÅ) against the prior width.*

| | HF/6-31G | B3LYP/6-31G(d) |
|---|---:|---:|
| prior width σₓ | 20 | 7 |
| reference pool, before offsets | 27.5 | 10.3 |
| reference pool, after offsets, same molecules | 8.0 | 3.2 |
| reference pool, each molecule left out in turn | 10.4 | 3.8 |
| held-out molecules after offsets (mean of 19 rms errors) | 14.4 | 4.4 |
| the same without sulfur dioxide, whose bond has no offset | 8.3 | 2.8 |

The prior is wider than the errors, by a factor between 1.4 and 3 depending on which row one takes. We kept it because
narrowing it would mean fitting a second quantity to the same molecules, and we show the consequence in the reported
uncertainties (Sec. 4.6).

## 3. Methods

### 3.1 Electronic structure

The fit levels are RHF/6-31G and B3LYP/6-31G(d), with analytic gradients and Hessians from PySCF [Sun2020PySCF]. They were
chosen as inexpensive levels with large, regular errors, not as recommended levels for structures. Each fit starts from
the level's own minimum.

### 3.2 Equilibrium constants

Only constants determined in the original studies are used. The equilibrium constants are

  Bₑ = B₀ + ½ Σᵥ aᵥ + ΔB_BO.  (6)

The vibration–rotation constants aᵥ come from second-order vibrational perturbation theory at the fit level: the harmonic
and Coriolis parts from the Hessian, and the anharmonic part from cubic force constants obtained by central differences of
analytic Hessians along the 3N−6 normal coordinates. They are computed once, at the fit level's own unshifted minimum. When
substitution exchanges the order of two principal axes, their corrections are exchanged with them; the corrections are
otherwise held fixed during the fit. Modes below 50 cm⁻¹ would be left out, and no separate treatment of large-amplitude
motion is applied. The same inexpensive level therefore supplies both the prior and the corrections. Using it for the
corrections is the largest departure from standard semi-experimental practice. Supporting table ⟨S2⟩ compares them with
published corrections where those exist, and lists the equilibrium inertial defect of every planar species, which would
vanish if the corrections were exact.

ΔB_BO is a small Born–Oppenheimer breakdown term with order-of-magnitude Watson parameters [Watson1980], each given an
uncertainty equal to its value or larger. It scales bond lengths by at most about 25 parts per million, 0.04 mÅ. The electronic contribution to the moments, which depends on the molecular g tensor, is larger and is not
included (Sec. 5.3).

### 3.3 Data weights

The covariance of the corrected constants is

  Σ = diag(σ_m²) + S R S.  (7)

The diagonal matrix S holds the uncertainty of each vibrational correction: half of the largest of 15% of the summed
magnitudes of the three parts of Σaᵥ, the finite-difference error, and 1 MHz. R correlates the same constant (A, B or C)
across isotopologues with coefficient 0.99, because one force field makes nearly the same error for each of them. A, B and C
are not correlated with one another. (R goes by the label of the constant. In near-oblate molecules such as furan and
oxazole, where substitution turns the axes [Esselman2026; Mehalko2026], a label can mean a different body axis in different
species, and the 0.99 is then assigned to the wrong pair.) The independent part σ_m combines the measurement and breakdown
uncertainties, with a floor of 0.1% of the constant.

That floor decides how much the data can say. It is far above the measurement precision, and because it is independent for
every constant it blurs the small differences between isotopologues, which is where isotopic substitution carries its
information. With it, the constants alone fix a bond of the held-out molecules to a median of only 15 mÅ (linearised
estimate over 87 bonds; two thirds are left uncertain by more than 7 mÅ); with a floor of 0.001% the median would be
0.15 mÅ. The floor stands for what Eq. (6) leaves out. Much of that is common to all isotopologues of a molecule, so an
independent floor is a cautious and not an exact description of it. During development another way of applying it, as a bound on the
total uncertainty, more than halved the HF error of the 13 molecules then held out, but it gave overconfident uncertainties on
molecules outside that set and was dropped. We did not reopen that choice for this paper. It applies equally to every method compared under "the
same data weights", and Sec. 4.5 shows what lowering it does.

### 3.4 Bond targets

*Class offsets.* A class is a pair of elements, so C–C and C=C share one offset: the mean theory-minus-reference error of
the bonds of that class in a pool of reference molecules. The corrected lengths are not simply theory minus offset. They come
from a least-squares geometry that weighs the corrected bond lengths against the angles of the theory minimum (0.02 Å to the
degree), so that in a small or strained ring, where bonds and angles cannot all be had, a target can miss its corrected
length. ⟨By up to … mÅ in …; every target is listed in S1.⟩ The pool has 36 reference molecules at B3LYP and 34 at HF, where
two others have a different minimum, with 97 and 94 bonds. Four of these molecules are also scored below, as a separate
group; the other 32 serve only as references, 23 of them from Ref. [Piccardo2015]. All are equilibrium or semi-experimental
equilibrium structures, and a bond counts only if its stated uncertainty is at most 0.5 mÅ. Classes without a reference (N–N,
N–O, S–O) get no offset. A molecule in which no bond has an offset, sulfur dioxide here, has no shifted surface and takes no
part in the class-offset comparisons. The offsets, their spread and every contributing bond are in S3.

*MP2 targets.* The targets are the bond lengths of the molecule's own frozen-core MP2/cc-pVTZ minimum, found by a
quasi-Newton search from the fit-level minimum. These targets need no reference molecules, although σₓ still rests on some.

For either kind, the τ_b are found by Newton iteration on the real surface until every bond is within 0.1 mÅ of its target,
with equal τ for symmetry-equivalent bonds. If that fails, or the MP2 search does, the molecule is excluded from every table
at that level and listed.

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

The last two groups are the nine molecules on which σₓ was set.

"Held out" means held out of the offsets. It does not mean unseen. Table 2 gives the dates from the project's version
history. Thirteen of the 19 were being scored when the class offsets and the correlated weights of Eq. (7) became the
program's defaults, and those choices were kept after checks that included them. Four more were added a week later and two in the days after that, but all 19 were then used for one decision, the refit of the
offsets (Sec. 5.3).
We therefore call no molecule untouched. No parameter was fitted to any of them.

*Table 2. When the held-out molecules entered the benchmark, and what was decided when.*

| date (2026) | molecules added | decisions of the same period |
|---|---|---|
| 26 Nov | formaldehyde, ketene, pyrimidine, sulfur dioxide, thioformaldehyde, thiophene | 27 Nov: present meaning of σₓ |
| 1–4 Dec | formic acid, thiazole, aziridine, acrolein, maleic anhydride, pyridine, benzene | 17–18 Dec: class offsets and correlated weights become defaults; another use of the 0.1% floor tried and dropped |
| 24–25 Dec | cyclopropanone, furan, 1,2,4-triazole, oxazole, hydrazoic acid | 24 Dec: a narrower prior tried and dropped; 25 Dec: class offsets kept over MP2 targets as the default |
| 29 Dec | dimethyl ether | 29 Dec: offsets refitted on equilibrium references; final version |

The references are semi-experimental structures from the literature, most of them determined from the same published
constants that we fit. The comparison therefore does not test the measurements. With the full data it tests whether an
inexpensive force field, a bias-corrected prior and generic weights recover what a dedicated high-level analysis obtained
from those constants. With reduced data it tests how much of that structure survives when most of the constants are withheld.

### 3.7 Methods compared

Table 3 lists every method. All fits use the constants of Eq. (6).

*Table 3. The methods compared. "Named" coordinates are the distinct bonds and the valence angles listed with the reference
structure.*

| name | bonds centred on | angles centred on | widths | data weights | role |
|---|---|---|---|---|---|
| hybrid fit | targets | the shifted minimum | from H, Eq. (5) | Eq. (7) | the method |
| ME, same weights | targets | theory minimum | σₓ; 1.5° (HF), 0.525° (B3LYP) | Eq. (7) | **main comparison** |
| ME, own weights | targets | theory minimum | as above | each constant alone | usual weighting |
| ME, theory | theory minimum | theory minimum | as above | each constant alone | no bias correction |
| targets alone | targets | – | – | no data | what the data add |
| fixed quadratic | as the hybrid | as the hybrid | as the hybrid | Eq. (7) | question 3 |
| *added after review* | | | | | |
| matched diagonal | targets | the shifted minimum | the hybrid's own, uncorrelated | Eq. (7) | question 2 |
| no prior | – | – | – | Eq. (7) | what the prior adds |
| ME, usual practice | MP2/cc-pVTZ | MP2/cc-pVTZ | 3 mÅ; 0.3° | Eq. (7) | ME as published |
| the ME fits, symmetry held | as above | as above | as above | as above | see text |

*The main comparison* sets the hybrid against mixed estimation with the same constants, weights and bond targets. The angle
widths of the latter are close to the levels' measured angle errors (1.48° and 0.49°, Sec. 4.4), so it is not handicapped by a
poor choice. ⟨The effect of halving and doubling them is given in S1.⟩ It answers question 1, but the two priors differ in
three respects besides correlation: the hybrid is narrower on sets of equivalent bonds (Sec. 2.4), it leaves the angles more
freedom, and its angles are centred on the shifted minimum.

*The matched diagonal prior* removes those three. It puts a predicate on every distinct bond and valence angle, centred on the
shifted minimum, with widths in proportion to those the surface itself gives, and scaled so that the prior as a whole has the
surface's rms bond and rms angle standard deviations over the symmetry-allowed displacements. What is left between it and the
hybrid is the correlation between coordinates. The *no prior* fit is made where the constants fix every bond to better than
0.1 Å.

*Symmetry in the baselines.* As run, the mixed-estimation fits tie equivalent bonds and angles together but are otherwise free,
and a planar molecule can pucker, because angle predicates of one degree resist that only weakly. In formaldehyde at HF the
atoms move by 28 mÅ out of the plane. We found this after the main comparison had been fixed, and repeated the same fits held in
the point group. On that molecule holding the symmetry makes mixed estimation *less* accurate (0.39 against 0.17 mÅ; the hybrid
gives ⟨0.40⟩). The change would favour the method we propose, so the main comparison keeps the fits as run, and the others are
reported beside them.

As a marker of cost, not of accuracy, we also give a frozen-core CCSD(T)/cc-pVTZ minimum for nine small molecules ⟨names⟩.
With a triple-zeta basis and a frozen core its bonds are themselves a few milliångström too long.

### 3.8 Reduced data

Each held-out molecule except benzene, which has no parent constants, is also fitted to two smaller sets. The *single
substitution* set is the parent with every species that carries exactly one substituted heavy atom and no deuterium (3 to 7
species). The *parent* set is the parent alone. The corrections, targets, widths and baselines are unchanged. For sulfur dioxide
the first set is the full set. Both sets were fixed before any of these runs.

### 3.9 Scores and statistics

The bond error of a molecule is the rms difference from the reference over its distinct bonds, and the angle error the same over
the angles listed with the reference. A group's error is the mean over its molecules. A molecule counts only if every method
gave a valid result at that level.

The rule for the comparisons was written down before the final runs. At that time we had seen results of the final or a
near-final version for formaldehyde and dimethyl ether, and tables of other held-out molecules from earlier versions. The rule
is this. The main comparison is the hybrid against mixed estimation with the same weights over the held-out molecules, with
class offsets as the main arm and MP2 targets as the second. For each level we give the mean paired difference in bond error with
a 95% interval, taken at each end as the wider of the paired t interval and a bootstrap over molecules, the geometric mean ratio,
and the number of molecules on each side. We call one method more accurate only if the whole interval lies on one side of zero.
The result is repeated without the most influential molecule. The same rule applies to the reduced data, the fixed quadratic and
the other mixed-estimation fits.

After the first internal review, and before any result of the final version was read, we added the analyses so marked in Table 3
and three rules. The single-substitution set joins the full set as a primary comparison (class offsets, both levels), which with
the MP2 arm makes six primary intervals; each verdict is also given at the Bonferroni level for six. If a 95% interval lies within
±0.5 mÅ, the uncertainty limit we ask of a reference bond, we call the methods equivalent to 0.5 mÅ. Any other interval that
includes zero is called undecided, and its half-width is quoted as the difference this set can resolve.

Uncertainties are judged by z = (fitted − reference)/(reported standard deviation) for each bond. The reference's own uncertainty
is not included in z.

*Testing the covariance itself.* Nothing guarantees that the errors of an electronic-structure method are distributed like thermal
displacements on its own surface, which is the central assumption of the method. We test it without rotational data on the 23
reference molecules from Ref. [Piccardo2015], none of them held out. For each we take the displacement from the shifted minimum
(offsets from the other molecules) to the reference, over the symmetry-allowed coordinates, and compare its likelihood under the
covariance cH⁻¹ with that under the matched diagonal prior, with one free scale c each for all molecules. The surface counts as
supported if its likelihood is higher and a simulation under the diagonal model reaches the observed gain in fewer than 5% of
cases, as contradicted if the reverse holds, and otherwise as undecided.

Times are CPU times on one thread of one machine (⟨CPU⟩). The hybrid's time covers everything except the initial theory minimum:
the corrections, the shift, any MP2 search and all three starts. Mixed estimation needs the same corrections and targets, so its
own least-squares time, a fraction of a second, is not a fair measure of its cost, and we give both.

## 4. Results

⟨Every number in this section comes from the runs of commit 6531649.⟩

### 4.1 Accuracy with the full data

⟨Table 4: mean bond and angle error by group and level for every method of Table 3 and both kinds of target. Figure 2: bond error
of each held-out molecule.⟩

⟨Main comparison in the words fixed in Sec. 3.9, with class offsets first; the same with the symmetry of the baseline held. Which
molecules the hybrid loses on, by name.⟩

### 4.2 Correlation, width and the real surface

⟨Question 2: hybrid against the matched diagonal prior. Question 3, Table 5: real surface against fixed quadratic, per level and
group, with the largest change for any molecule.⟩

### 4.3 Reduced data

⟨Table 6 and Figure 3: mean bond error against data set for the hybrid, mixed estimation and the targets alone, with bonds to
hydrogen shown apart.⟩

### 4.4 Is the inverse Hessian the right covariance?

⟨To be rerun with the released script on the reference pool; the values below come from Hessians stored during development, for 19
molecules at B3LYP and 18 at HF.⟩ With λ from Eq. (5), the prior's standard deviations for individual bonds run from 4 to 9 mÅ at
B3LYP and from 13 to 27 mÅ at HF. Its standard deviations for valence angles have an rms of 0.95° and 2.71°. The ratio of angle to
bond width is 0.14° per mÅ at both levels.

On the 23 reference molecules, the rms bond error after class offsets (each molecule corrected with offsets from the others) is
2.8 mÅ at B3LYP and 7.2 mÅ at HF, and the rms angle error of the theory minimum is 0.49° and 1.48°. The ratios are 0.18° and 0.20°
per mÅ by rms, and 0.18° and 0.11° by medians; at HF, ammonia alone, which that level makes too flat by 9°, supplies much of the rms.
On average, then, the surface divides its doubt between bonds and angles to within a factor of about 1.5 of the way the real errors
do. An average says nothing about individual correlations. ⟨The likelihood test: gain, simulation, verdict, per level.⟩

### 4.5 What the constants decide

⟨Share of the structure fixed by the constants, tr[(F + λH)⁻¹F]/k, and the standard deviation of a bond from the constants alone, for
the full and reduced sets. Table 7: mean bond error of the hybrid, mixed estimation, the matched diagonal prior and the fit without a
prior with the floor at 0.1, 0.03 and 0.01%. The floor of the main results is not chosen from this table.⟩

### 4.6 Uncertainties

⟨Table 8 and Figure 4: rms z by group and level, and the cumulative distribution of |z| against the normal one.⟩

### 4.7 Offsets against MP2 targets

⟨Same tables, read across the two kinds of target. MP2/cc-pVTZ has its own bias: its C=O bonds are 5–7 mÅ too long.⟩

### 4.8 Cost

⟨Table 9 and Figure 5: median CPU time and bond error for theory, the hybrid with either target, and CCSD(T)/cc-pVTZ.⟩

## 5. Discussion

### 5.1 What the prior contributes

⟨To be written from Secs. 4.1–4.5.⟩ Because of the 0.1% floor the prior takes part in every fit here, not only in directions the
isotopologues leave open. The comparisons show how two priors behave with data of that weight. They do not show how either would
behave in an analysis that trusts high-level corrections to a few parts in 10⁵, where the constants of a full set of isotopologues
fix the structure and the choice of prior hardly matters.

### 5.2 When to use it

⟨To be written from Secs. 4.3 and 4.8.⟩

### 5.3 Limits

*The corrections are the weakest physical input.* They come from HF or B3LYP cubic force fields with a small basis. The 15%
uncertainty assigned to them is an assumption, not a measurement.

*The electronic contribution is left out.* It scales with the electron-to-proton mass ratio times the diagonal elements of the g
tensor, and most of the held-out references include it, so leaving it out counts against us. We added it from measured g tensors for
five molecules in fits with a development version. The bond error fell by 0.18 mÅ for formaldehyde, 0.51 mÅ for thioformaldehyde and
0.03 mÅ for sulfur dioxide, and rose by 0.18 mÅ for ozone (0.476 to 0.653) and 0.01 mÅ for water (0.207 to 0.221). It is therefore a
matter of a few tenths of a milliångström, in either direction, at this level of theory.

*The offsets are coarse.* A class ignores bond order, so C=O and C–O share one offset, and some classes rest on few bonds: C–N on
three, O–O on two or three. Bonds of a class without references keep the level's full error unless the data correct it; hydrazoic
acid, 1,2,4-triazole and sulfur dioxide have such bonds.

*The test set shaped the program.* Besides the history in Sec. 3.6, one decision used all 19 molecules. The offsets were refitted
once, against equilibrium structures only, after an earlier version had used some substitution and effective structures. The rule, set
beforehand, was to adopt the new table if the mean error of the held-out molecules' bond targets, before any fit, did not rise at
either level. It fell from 17.35 to 14.42 mÅ at HF and from 4.94 to 4.41 mÅ at B3LYP (without sulfur dioxide, from 11.43 to 8.34 and
from 3.39 to 2.83). The choice of class offsets over MP2 targets as the program's default was also made with held-out scores in view.
The MP2-target results do not depend on the offsets, but they share σₓ and the floor.

*Some references are less certain than printed.* Ref. [Piccardo2015] does not state the confidence level of its uncertainties. Two C–S
references (1,2,4-thiadiazole and isothiocyanic acid) meet the 0.5 mÅ limit only when their published intervals, 0.6 and 0.7 mÅ, are
read as 95% half-widths. For furan and oxazole, recent work revised the structure after treating the rotation of the principal axes
[Esselman2026; Mehalko2026].

*The set is small and mostly rigid.* It holds closed-shell molecules of up to twelve atoms, with first- and second-row elements. At
most 18 molecules enter the class-offset comparisons and 17 the reduced sets, so differences of ⟨…⟩ mÅ or less cannot be resolved. The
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
that the least-squares comparisons can be repeated without a quantum-chemistry program. All results come from commit 6531649. A clean
installation from the pinned package versions reproduced two of the stored results to the last digit.

## Use of AI tools

Program development, the benchmark scripts, the literature search, the internal reviews mentioned in Sec. 3.9 and drafts of this text were
produced with the help of an AI assistant (Claude, Anthropic; ⟨model versions and period of use, to be completed by the author⟩). ⟨The author
directed the work, confirmed the comparison rules, exclusions and interpretation, checked the results and the references, and takes full
responsibility for the content. To be signed only when true; the journal's own policy decides the wording and place of this statement.⟩

## Conflicts of interest

⟨None.⟩

## Supporting information

- S1. Results for every molecule, method and level, with excluded molecules and the reason; every bond target; the two priors' widths for
  every bond and angle; sensitivity of the baseline to its angle widths.
- S2. Reference structures with sources and uncertainties; every rotational constant fitted; corrections against published ones and
  equilibrium inertial defects.
- S3. The bond-class offsets, every contributing bond, and the reference pool.
- S4. Configurations, package versions and the commands that reproduce every table and figure.
- S5. The fixed-quadratic comparison and the reduced-data results for every molecule.

## References

BibTeX keys refer to `references.bib`.
