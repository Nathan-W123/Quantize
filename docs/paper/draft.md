# Do the force constants of an inexpensive calculation improve equilibrium structures fitted to rotational constants?

*Working draft, revised after review round 4. The Google Doc in the author's Drive will carry the same text. Items in
⟨angle brackets⟩ wait for the runs of commit 6531649 or for a decision of the author; no result is written before its run
exists. The file and line behind every statement in the methods are in `methods_code_map.txt`.*

⟨First author⟩, ⟨affiliation⟩

## Abstract

Equilibrium structures are fitted to the rotational constants of several isotopologues, corrected for vibration. When isotopologues are too few, computed
bond lengths and angles are added as extra observations with uncertainties set by hand (mixed estimation). The force constants of a frequency calculation could
supply those uncertainties, and also the correlations that are normally left out. We test whether they help. In the *hybrid fit* the energy surface of one
HF/6-31G or B3LYP/6-31G(d) calculation is added to the misfit, after its minimum has been moved to better bond lengths; one overall uncertainty per level is still set by hand.
(1) With full data for 18 molecules its mean bond error is ⟨x⟩ and ⟨x⟩ mÅ, against ⟨z⟩ and ⟨z⟩ mÅ for separate observations with the same constants, weights and
bond lengths ⟨verdict, or: we can exclude only differences above … mÅ, where simulation predicts at most …⟩. When the two also share centres and nearly share widths, so that mainly the
correlations differ, the errors differ by ⟨…⟩ mÅ. (2) In 23 other molecules the real errors of the two levels ⟨do / do not / cannot be shown to⟩ follow the inverse Hessian. (3) With singly
substituted species only ⟨…⟩; with the parent alone ⟨…⟩; with published coupled-cluster corrections ⟨…⟩. (4) The hybrid's stated uncertainties are ⟨…⟩. The main fits
trust no constant to better than 0.1%, so the surface influences every structure, and the molecules' scores were known during development. ⟨Conclusion in one sentence.⟩

## 1. Introduction

Rotational spectroscopy measures the moments of inertia of a molecule to seven or more digits. Two other things limit the
structure they give. The measured constants belong to the vibrational ground state and must be corrected to equilibrium.
And a molecule has more structural parameters than one species has constants, so several isotopologues are needed. The
semi-experimental method [Demaison2011; DemaisonVogt2020; Piccardo2015; Penocchio2015] answers the first point with
computed vibration–rotation corrections and the second with isotopic substitution. With good corrections and a full set of
isotopologues it reaches a precision of a few tenths of a milliångström [Zdanovskaia2025].

Often the isotopologues do not suffice. Atoms near a principal axis or plane barely affect the moments, and enriched samples may not
exist. The missing information then comes from theory. Some parameters are held at computed or transferred values [Piccardo2015], or
computed bond lengths and angles are added to the least-squares system as extra observations, called predicates, each with an assigned
uncertainty. The latter is mixed estimation [TheilGoldberger1961; Bartell1975; Demaison2011; VogtSugars2016; Vogt2018; Mendolicchio2017]. Gas
electron diffraction does the same with flexible restraints [Blake1996; Brain1996; Mitzel2003; Vishnevskiy2012] or with a regularising term that keeps the
geometry and the force field close to their ab initio values [Kuramshina2017, reviewing Kochikov1998; Kochikov1999; Kochikov2000;
Kochikov2001]. Regularisation has also been proposed for fits to rotational constants alone [Krasnoshchekov2006].

We call *prior* what is assumed about the structure before the constants are used: a most likely structure (its centre), how far each
bond and angle may depart from it (its widths), and how those departures go together (its correlations). Predicates with uncertainties
are one such prior. The analyst sets the widths and nearly always leaves out the correlations. A frequency calculation offers
both. Its Hessian, the matrix of force constants, says that a bond is stiff and a ring angle is not, and that moving one coordinate relaxes others.
Whether the *errors* of a calculation follow the same pattern is another matter, and nothing guarantees it (Sec. 2.2).

Computed energies have entered structure fits before: a molecular-mechanics energy for the outer atoms in electron diffraction
[Hinchley2004; Kafka2007], empirical and later quantum energies in crystallography [JackLevitt1978; Ryde2002; Ryde2003; Zheng2017;
Zubatyuk2025], and a Boltzmann factor of the energy as the prior in structure determination from NMR data [Rieping2005; Habeck2006].
Restraint parameters have been derived from a computed Hessian [Nilsson2003].

A quantum energy also brings its level's systematic error into the fit, and at an inexpensive level that error is large: HF/6-31G makes
C–F bonds 26–35 mÅ too long in our reference molecules. Much of it is regular, and empirical bond corrections are old [Schafer1982].
"Offset forces" along the bonds were introduced to improve low-level geometries [Fogarasi1992] and carried into joint fits to crystallographic data
and a quantum energy [Sigfridsson2002; Ryde2003]. Bond lengths improved by pair of elements [Penocchio2015] have been proposed as predicates
[Ceselin2021], as has an offset taken from the same bond in another molecule [DemaisonLievin2024].

Every ingredient of this paper is therefore known. What we have not found is a fit to rotational constants whose prior covariance is the
inverse Hessian of a quantum calculation, or a controlled test, in such fits, of whether that covariance helps. ⟨Of the closest earlier work we have
read the originals of 1998–2001 and the 2006 paper only as abstracts; the functional is quoted from the 2017 review. To be read in full before submission.⟩
We ask four questions:

1. With identical data and bond lengths, (a) does the hybrid fit give better structures than separate predicates, and (b) how much of any difference remains when the
   separate predicates also have the hybrid's centres and nearly its widths, so that mainly the correlations differ?
2. Are the real errors of an inexpensive level correlated in the way its inverse Hessian says?
3. What happens when only a few isotopologues, or only the parent, are available, with our corrections and with published coupled-cluster ones?
4. Do the uncertainties stated by the hybrid fit match its errors?

Part (a) of question 1 compares two complete recipes that differ in more than correlation, so a better score would not prove the Hessian right. Part (b) is the controlled test; it was
added after review and is reported with an interval but no verdict. Question 2 asks about the Hessian directly, without rotational data. With 18 molecules an open answer is
the most likely one, and Sec. 3.9 says in advance what it would and would not mean. The hybrid fit replaces the widths and correlations
of single predicates by one frequency calculation, but not the overall width, nor the choice of where the bonds are centred. The purpose
is not to compete with semi-experimental structures built on high-level force fields, which serve here as the reference.

## 2. Theory

### 2.1 The objective

Let x be the nuclear coordinates and B(x) the rigid-rotor constants of every isotopologue. The fit minimises

  Φ(x) = ½ d(x)ᵀ Σ⁻¹ d(x) + λ E′(x),  d(x) = Bₑ − B(x).  (1)

Bₑ are the measured constants corrected to equilibrium, Σ is their covariance (Sec. 3.3), E′ is the shifted energy surface (Sec. 2.3) and
λ, in inverse energy, sets how much the surface counts. In Bayesian terms [Rieping2005; Habeck2006] the first term is the likelihood, how probable the measured constants are for a given
structure, and exp(−λE′) near one minimum of the surface is the prior. Together they give the posterior, how probable a structure is once both are known, and the x that minimises Φ is the most
probable structure. The prior has the form of a classical Boltzmann distribution with 1/λ in the place of k_BT. At the widths used here 1/λ corresponds to
roughly 20 K at B3LYP and 200 K at HF ⟨to be recomputed⟩; this is a measure of firmness, not the temperature of the sample.

### 2.2 Relation to mixed estimation

Near the minimum x₀ of E′ the surface is quadratic, and the prior term becomes

  λ E′(x) ≈ const + ½ (x − x₀)ᵀ λH (x − x₀),  (2)

a Gaussian prior with covariance (λH)⁺. Here H is the matrix of second derivatives of E′ at x₀, and ⁺ the inverse taken over the internal
motions only. Mixed estimation adds instead

  ½ Σⱼ [(qⱼ(x) − qⱼ⁰)/wⱼ]²,  (3)

with chosen coordinates qⱼ, computed values qⱼ⁰ and assigned widths wⱼ. Its general form allows any covariance for the predicates
[TheilGoldberger1961], so Eq. (2) *is* a mixed estimation, whose predicates cover every coordinate and whose covariance is the inverse
Hessian. From here on we call the usual form, Eq. (3) with a diagonal covariance set by the analyst, *separate predicates* (Figure 1b). What is tested is the choice of covariance and, for large
moves, the anharmonic part of E′.

Is the inverse Hessian a good choice? To first order, the geometry error of a level of theory is H⁺f, where f is the error of its forces at the
true structure. If the force errors have covariance F, the geometry errors have covariance H⁺FH⁺. This equals a multiple of H⁺ only if F
is proportional to H, that is, if the variance of the force errors grows with the stiffness of the direction, in just that proportion. We know no reason why it should. A more natural guess is that a level makes
independent force errors in each bond and angle. The geometry errors are then also correlated, through the same Hessian, but differently, so finding that errors are correlated is not enough to support Eq. (2). It is a hypothesis with two halves,
widths and correlations. Section 4.2 judges the widths from the known errors, and Sec. 3.10 tests the correlations against both alternatives.

### 2.3 The shifted surface

The minimum of an inexpensive surface is in the wrong place by a roughly known amount. Following the offset-force idea
[Fogarasi1992], we move it with a term linear in each covalent bond length r_b (Figure 1a):

  E′(x) = E(x) − Σ_b τ_b r_b(x).  (4)

The constants τ_b are solved for each molecule so that the minimum of E′ has given target bond lengths (Sec. 3.4). Being
linear in the bond lengths, the term adds no stretching or bending force constant of its own: in internal coordinates that
include the bonds, the Hessian of E′ is that of E at the shifted geometry [AllenCsaszar1993]. Bond angles and torsions are
not targeted. They take the values the surface gives them once the bonds have their targets.

*Figure 1 (`fig_method`). How theory enters the two kinds of fit, for an invented molecule with one bond and one angle. (a) Subtracting τr
from the computed energy E, with τ a constant, moves the minimum to the target bond length (τ is negative here; both curves have their
minimum at zero). (b) Cross: the structure expected before the constants are used. Grey band: structures that agree with the constants.
Ellipses: one (dark) and two (pale) standard deviations of the prior, without correlation (orange) and with it (blue; drawn with a correlation of −0.4. In our molecules the largest between a bond and an
angle is ⟨0.39⟩ and between two bonds ⟨0.20⟩, most are far smaller, S1). Markers: the resulting fits. Widths and centres are drawn equal to show correlation alone; in comparison 1(a) they differ too.*

### 2.4 The width

One hand-set width per level of theory, σₓ, fixes λ for each molecule. We choose λ so that the prior's own variances of the covalent bonds average σₓ²:

  λ = (1/(n σₓ²)) Σ_b ∇r_bᵀ H⁺ ∇r_b,  (5)

where n is the number of bonds and H the Hessian of E′ at the last point where it was computed; λ is updated with it.
Everything else about the prior follows from H: a stiff bond gets a narrower width than a soft one, an angle gets a width
without anyone choosing it, and coordinates that relax together are correlated.

Equation (5) averages over all displacements, including those that break the symmetry of the molecule, while the fit moves
only along those that keep it. For a set of p equivalent, weakly coupled bonds the prior on their common length is
therefore about √p narrower than σₓ. At HF, where σₓ is 20 mÅ, it is 14 mÅ for the O–H bonds of water and 16 mÅ for the C–H
bonds of formaldehyde.

We use σₓ = 20 mÅ for HF/6-31G and 7 mÅ for B3LYP/6-31G(d), estimates of each level's bond error before any offset, made early in development.
Section 3.4 compares them with measured errors, and S6 gives their history. With MP2 targets the same widths are inherited, although those centres do not depend on the fit level and are probably good to about 5 mÅ.
At HF the prior is then about four times too wide, so that comparison says little about MP2 bond lengths as anyone would use them.

### 2.5 The fits in brief

Table 1 lists the fits that carry the argument, and Table 4 (Sec. 3.9) shows which question each answers and with which data; Sec. 3.7 gives the details and S5 five further fits.

*Table 1. The main fits. Targets, the improved bond lengths of Sec. 3.4 (class offsets or MP2, run separately). The
shifted minimum is that of E′.*

| name | bonds centred on | angles centred on | widths | what it shows |
|---|---|---|---|---|
| hybrid fit | targets | the shifted minimum | from H, Eq. (5) | the method |
| separate predicates (the *baseline*) | targets | theory minimum; with MP2 targets also the MP2 minimum | σₓ; 1.5° (HF), 0.525° (B3LYP) | **question 1(a)** |
| matched diagonal prior | targets | the shifted minimum | nearly the hybrid's, uncorrelated | **question 1(b)**: mainly the correlations |
| targets alone | targets | – | – | what the data add (no fit) |
| no prior | – | – | – | what the prior adds; only for the ⟨n⟩ molecules whose constants fix every bond to 0.1 Å |

## 3. Methods

### 3.1 Electronic structure

The fit levels are RHF/6-31G and B3LYP/6-31G(d), with analytic gradients and Hessians from PySCF [Sun2020PySCF]. They were
chosen as inexpensive levels with large errors, not as recommended levels for structures. Each fit starts from the level's own minimum.
B3LYP is the variant with the VWN-RPA correlation functional (libxc 402), d functions are spherical, integrals are exact (no density
fitting), and the integration grid is PySCF's level 3. S4 lists the convergence limits, the finite-difference steps and the rule that
decides which atoms are bonded.

### 3.2 Equilibrium constants

Only constants determined in the original studies are used. The equilibrium constants are

  Bₑ = B₀ + ½ Σᵥ αᵥ + ΔB_BO.  (6)

The vibration–rotation constants αᵥ come from second-order vibrational perturbation theory at the fit level: the harmonic
and Coriolis parts from the Hessian, and the anharmonic part from cubic force constants obtained by central differences of
analytic Hessians along the 3N−6 normal coordinates. They are computed once, at the level's own unshifted minimum, so that the same
corrections serve every method and both kinds of target. ⟨The change when they are computed at the shifted minimum instead, for one
molecule with a C–S and one with a C=O bond, is given in S2.⟩ When substitution exchanges the order of two principal axes, their
corrections are exchanged with them; otherwise they are held fixed during the fit. Modes below 50 cm⁻¹ would be left out, and
large-amplitude motion gets no separate treatment. B3LYP corrections are established in semi-experimental work, with larger
basis sets than this one [Piccardo2015]; Hartree–Fock cubic constants have a longer history [Pulay1978] but are not used for accurate
structures today. S2 compares both with published corrections.

ΔB_BO is a placeholder for the breakdown of the Born–Oppenheimer approximation [Watson1980], with an uncertainty at least as large as its
value. It changes bond lengths by at most 0.04 mÅ.

*The electronic term.* The electrons do not follow the nuclei perfectly, so a measured constant must also be corrected by −(m_e/m_p) g B, where g is
the corresponding diagonal element of the molecular g tensor. For most of our molecules this is below 0.04%. For the A constants of three it is larger: 0.30% for thioformaldehyde, 0.22% for ozone and 0.16% for
formaldehyde, above the 0.1% to which we trust any constant (Sec. 3.3). These values use g tensors computed at B3LYP/6-31G(d) ⟨for every test molecule; dimethyl ether to be added⟩; measured ones change A by at most 0.01% for
formaldehyde, thioformaldehyde and sulfur dioxide, and give 0.16% for ozone. ⟨Pending the author's decision:⟩ the main fits were set up without the term, although at least 18 of the 19 reference structures include it (S2). We therefore repeat every comparison
that can carry a verdict with the term included, and give that version equal standing. The omission does not act on all methods alike: it leaves the equilibrium inertial defect
I_c − I_a − I_b of a planar molecule negative, and a fit that is free to leave the plane takes up that defect by puckering (Sec. 3.7).

*Smaller things left out.* The constants are used in the reduction their source gives, and centrifugal contributions to them are not corrected; for H₂CS that is 0.005% of C.

### 3.3 Data weights

The covariance of the equilibrium constants is

  Σ = diag(σ_ind²) + D R D.  (7)

Each vibrational correction is given a standard deviation of 15% of the summed magnitudes of its harmonic, Coriolis and anharmonic parts,
but not less than 0.5 MHz or the numerical error of the finite differences. These standard deviations form the diagonal matrix D. R
correlates the same constant (A, B or C) across isotopologues with coefficient 0.99, because one force field makes nearly the same error
for each of them. The independent part σ_ind combines the measurement and breakdown uncertainties, with a floor of 0.1% of the constant.

The floor decides how much the data can say. With it, the constants alone leave a bond uncertain by 15 mÅ (median over the 87
bonds of the test molecules; more than 7 mÅ for 67 of them), against the 7 mÅ (B3LYP) and 20 mÅ (HF) allowed by the prior. The prior
therefore takes part in every fit, also with full isotopic data.

The floor stands for errors of the corrections but treats them as independent, which they are not: an error of the force field shifts the constants of all isotopologues by nearly the same fraction. Independent errors of that size blur the small differences
between isotopologues, which carry the structural information, since one heavy atom changes a constant by about 1%. We kept Eq. (7) for the main results because it was in use when
the comparison was fixed, and add *shared-error weights*: an error of 0.1% common to all species along each principal axis of the parent, and an
independent error of 0.01%, or 0.03% for a species with deuterium. The values come from published B3LYP and CCSD(T) corrections of H₂CS alone [Muller2019] and are not adjusted to anything since. Compared with published CCSD(T) corrections of 12 test molecules, ours
⟨so far four molecules, at HF⟩ have a common part of 0.03–0.07%, except 0.6% for the A constant of hydrazoic acid, and leave 0.001–0.03% for species without deuterium. The assumed 0.01% is thus of the right size at HF; results with 0.001% are given too (S2).

What an interval can say about full data depends on this choice, so every verdict reached with Eq. (7) must also hold with the shared-error weights (Sec. 3.9). Eq. (7) has a further weakness that they avoid: R goes by the label of a constant, although substitution can turn the principal axes, as is known for heterocycles
[Demaison2011Heterocycles; Esselman2026; Mehalko2026]. In seven of our rings some species has its *a* axis turned by more than 20°; among the singly substituted
species without deuterium this happens only in furan. Weights tried and dropped during development, some with smaller errors on test molecules, are in S6.

### 3.4 Bond targets

*Class offsets.* A class is a pair of elements, so C–C and C=C share one offset: the mean theory-minus-reference error of the bonds of
that class in a pool of reference molecules, 36 at B3LYP and 34 at HF. All are equilibrium or semi-experimental equilibrium structures, 24
of them from Ref. [Piccardo2015], and a bond counts only if its stated uncertainty is at most 0.5 mÅ. The theory lengths less their
offsets are reconciled with the theory angles by a least-squares step, which matters only in small rings. Classes without a reference
(N–N, N–O, S–O) get no offset. S3 lists the offsets and every contributing bond, S1 every target.

*MP2 targets.* The targets are the bond lengths of the molecule's own frozen-core MP2/cc-pVTZ minimum. They need no reference
molecules, although σₓ still rests on some.

For either kind, the τ_b are found by Newton iteration on the real surface until every bond is within 0.1 mÅ of its target,
with equal τ for symmetry-equivalent bonds. If that fails, or the MP2 search does, the molecule is excluded from every table
at that level and listed.

*How good the targets are.* Table 2 sets the errors of the targets against the width of the prior centred on them. After the offsets
the errors are 1.4 to 2.5 times smaller than σₓ. Table 3 shows that this average hides large differences. The offsets work for bonds to hydrogen, fluorine
and chlorine. For bonds among C, N and O they help at B3LYP but barely at HF, because the HF error varies strongly within a class: C–C errors run from −22 to
+12 mÅ and C–O errors from +3 to +32 mÅ. The four C=O bonds of the pool, 5–7 mÅ too long at HF before the offset, are 7–9 mÅ too short after it; at B3LYP the offset brings them from 4–6 mÅ too long to within 2 mÅ. In thiophene and thiazole at HF, after the offsets, the short C–C and C–N bonds
of the ring are still 19–21 mÅ too short and the long ones 25–27 mÅ too long, which one offset per class cannot follow. For C–S the error left is as large as σₓ at both levels. That is partly because C=S and C–S share an offset, and mostly thiirane, whose C–S bonds end 30 mÅ too long at HF and 23 mÅ too long at B3LYP. For O–O the offset makes matters worse.

*MP2 targets* have errors of their own, ⟨given in Table 2 and, by kind of bond, in S1⟩. MP2/cc-pVTZ makes the C=O bonds of our references 5–7 mÅ too long, ⟨the N–N bonds …,⟩ and the S–O bonds of sulfur dioxide 29 mÅ too long, partly because cc-pVTZ lacks the tight d functions sulfur needs
[Martin1998; Martin1999SO3].

*Table 2. Errors of bond lengths before any fit, against the prior width (mÅ). Pool rows are rms values over 94 (HF) or 97 (B3LYP) bonds;
rows for the test molecules are means over molecules of each molecule's rms, before the reconciliation with the angles. The row for all 19 test molecules is the
quantity by which the final offsets were accepted, so it is not an independent check.*

| | HF/6-31G | B3LYP/6-31G(d) |
|---|---:|---:|
| prior width σₓ | 20 | 7 |
| reference pool, no offsets | 27.5 | 10.3 |
| reference pool, after offsets, same molecules | 8.0 | 3.2 |
| reference pool, after offsets, each molecule left out in turn | 10.4 | 3.8 |
| 19 test molecules, after offsets | 14.4 | 4.4 |
| the same without sulfur dioxide, whose bond has no offset | 8.3 | 2.8 |
| 19 test molecules, MP2 targets | ⟨…⟩ | ⟨same⟩ |

*Table 3. RMS errors by kind of bond in the reference pool (mÅ), before and after offsets from the other molecules, and the rms width the prior of Eq. (5) gives the same bonds. A bond without
another molecule in its class is left out.*

| bonds | HF: n | before | after | prior | B3LYP: n | before | after | prior |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| to hydrogen | 49 | 11.4 | 3.8 | ⟨20–24⟩ | 50 | 7.3 | 1.9 | ⟨…⟩ |
| C–C, C–N, C–O | 29 | 12.5 | 10.6 | ⟨13–23⟩ | 29 | 5.9 | 3.6 | ⟨…⟩ |
| C–F, C–Cl | 9 | 54.5 | 7.1 | ⟨…⟩ | 9 | 19.6 | 5.8 | ⟨…⟩ |
| C–S | 5 | 80.9 | 20.9 | ⟨…⟩ | 6 | 22.4 | 7.9 | ⟨…⟩ |
| O–O | 2 | 21.2 | 42.3 | ⟨…⟩ | 3 | 6.8 | 8.0 | ⟨…⟩ |

### 3.5 Minimisation and uncertainties

Equation (1) is minimised by damped Gauss–Newton steps with the gradient and Hessian of E′ added to the normal equations, moving only along
displacements that keep the point group. The Hessian is recomputed at the answer and the fit is converged again. Three starts are used, the theory minimum and
two copies displaced at random by 0.03 Å within the point group; S4 gives the rule that chooses among them, the step control and the convergence limits. ⟨Pending
the author's decision: in the runs reported here each step is solved inside the symmetric space from the start. The program's default
projects a step solved in the full space, which stops up to 0.7 mÅ short of the optimum when an isotopologue breaks the symmetry; 12 of the 19 test
molecules have such species.⟩

The reported standard deviations are those of the Gaussian approximation to the posterior at the answer: the inverse of the
second derivative of Φ over the symmetry-allowed internal directions. They are not rescaled by the residuals.

### 3.6 Test molecules

The 28 molecules fall into three sets (S2 lists every reference, its source and every constant fitted).

- *Test molecules, 19.* None contributes to the offsets. Eleven are rings: aziridine, cyclopropanone, furan, thiophene,
  oxazole, thiazole, 1,2,4-triazole, maleic anhydride, benzene, pyridine and pyrimidine. Eight are small or open-chain molecules:
  formaldehyde, thioformaldehyde, ketene, formic acid, acrolein, sulfur dioxide, hydrazoic acid and dimethyl ether. All are planar
  except aziridine, cyclopropanone and dimethyl ether, and dimethyl ether is the only one with large-amplitude motion.
- *Also in the offsets pool, 4:* water, ozone, vinyl fluoride and chlorofluoromethane. Reported apart.
- *No equilibrium reference, 5:* acetyl fluoride, fluoroacetylene, fluoroethane, formyl fluoride and isocyanic acid. The references we use
  for them describe vibrationally averaged structures (substitution or effective structures), so differences from them are not errors of an equilibrium structure. Reported
  apart, never averaged with the others.

*The test molecules are not unseen.* No parameter was fitted to them, but their scores were in view when the bond classes, the data weights, the default targets and
the meaning of σₓ were settled, all 19 were used to accept the final offsets, and earlier versions of the main comparison had been read on many of
them when the rules of Sec. 3.9 were written. S6 gives every earlier result, choice and date. ⟨A small set of molecules never run in any version, scored once, is reported in Sec. 4.1: pending the author's decision.⟩

The references are semi-experimental structures from the literature, most of them determined from the same published constants that we
fit. With the full data the comparison tests whether an inexpensive force field, a prior and generic weights recover what a dedicated high-level analysis obtained from
those constants; with reduced data, how much of it survives when most constants are withheld. ⟨S2 marks the references whose own
analysis used predicates, that is, the method we compare with; the comparisons are repeated without them.⟩

### 3.7 Methods compared

All fits use the constants of Eq. (6).

*Question 1(a)* sets the hybrid against separate predicates (the baseline) with the same constants, data weights and bond targets. The predicates
are the bonds and those angles listed with the reference structure, not every angle. The angle widths are 75° per ångström of σₓ, that is 1.5° and 0.525°, close to the
levels' measured angle errors (1.48° and 0.49°, Sec. 4.2). ⟨The effect of halving and doubling them is given in S1.⟩ The angles are centred on the theory minimum. With MP2 targets the analyst has MP2's angles as well, so there we run the
baseline with either set. The two priors differ in five respects besides correlation. The hybrid (i) is narrower on sets of equivalent bonds (Sec. 2.4); (ii) gives stiff bonds narrower widths than soft ones, where the baseline gives all the same; (iii)
leaves the angles more freedom ⟨rms standard deviation over the symmetric displacements …° against …° at HF, …° against …° at B3LYP⟩; (iv)
centres the angles on the shifted minimum; and (v) resists out-of-plane and torsional motion.

*Question 1(b)* uses the *matched diagonal prior*, which removes these as far as separate predicates can. It puts a predicate on every symmetry-distinct bond and valence angle that the symmetry
leaves free, centred on the shifted minimum. Each width starts from the standard deviation the surface gives that coordinate. Predicates on coordinates that depend on one another, as in rings, tighten each other, so all bond widths and all angle widths are then
rescaled by one factor each until the rms standard deviations equal the surface's. Single ones can still differ (S1). This prior has no correlation beyond what geometry forces, so what is left between it and the hybrid is mainly the correlation.

*Symmetry in the baseline.* As run, the baseline ties equivalent bonds and angles together but may leave the plane of a planar
molecule, and it does: angle predicates of one degree resist puckering only weakly, and puckering absorbs a negative inertial defect. In
formaldehyde at HF the atoms move out of the plane by ⟨28⟩ mÅ, and by ⟨12⟩ mÅ if the electronic term is included. No analyst would accept such a
structure. We found this after the comparison had been fixed, and therefore repeat the same fits held in the point group and give both versions equal standing.

*The surface as a quadratic.* Only the fits with Eq. (7) minimise Eq. (1) on the real surface. For all other data weights and corrections the surface is replaced by its quadratic expansion at the hybrid's answer, so that no new quantum calculation is needed. ⟨The largest change this makes to any bond, checked on the real surface for the
two molecules that move most, is … mÅ.⟩

*Fits in S5.* The fixed quadratic replaces E′ by its expansion about the shifted minimum. The frequency calculation only takes one Hessian at the
theory minimum and moves its centre to the targets by linear response, so that nothing but an ordinary frequency calculation is needed; if it matches the hybrid, the method
is simply mixed estimation with that calculation as covariance. The others are separate predicates centred on the bare theory
minimum, σₓ applied to each distinct bond, and tight predicates (3 mÅ, 0.3°) on the MP2 minimum, the way MP2 values would be used in practice, which stands in Table 6 beside the comparisons with MP2 targets. A further baseline weights each constant on its own,
without the 0.1% floor and without correlation between isotopologues. This is closest to common practice, where however the weights are often adjusted until the residuals agree with them.

### 3.8 Reduced data

Each test molecule except benzene (for C₆H₆ the source prints one constant, and the program needs three) is also fitted to two smaller sets.
The *single substitution* set is the parent with every species that carries exactly one substituted heavy atom and no deuterium, 3 to 7
species in all. The *parent* set is the parent alone. Both were fixed before these runs, but not blindly: a test on formaldehyde at HF had shown
larger errors for the hybrid than for separate predicates (S6).

Under Eq. (7) a singly substituted species is little more than a repeat of the parent, so a result there, in either direction, is a statement
about parent-only data. With shared-error weights the added species count. Question 3 is therefore answered by the shared-error comparison; the one with Eq. (7) is shown beside it.

*Good corrections.* The case where a prior matters most in practice is an analyst with high-level corrections and a few
natural-abundance species. For the 12 test molecules whose sources print CCSD(T) corrections for every species (listed in S2) we repeat all fits with those corrections, our electronic term,
and an error of 0.01% common to all species and 0.001% independent (0.005% with deuterium). Sulfur dioxide has no class offset and benzene no reduced sets, so 11 molecules enter with full and 10 with reduced data. Most of these reference structures were fitted with the same
corrections, so with the full data this checks the arithmetic more than the method; the reduced sets are the test. For each molecule we give χ² of the
constants alone, which tests the independent part of the weights but not the common one, and the largest misfit between the constants and the reference structure itself. That misfit is at most 0.03% for nine of the 12 but 0.17% for formaldehyde (D₂CO), 0.12% for hydrazoic acid and 0.07% for sulfur dioxide, all in A. These references cannot
judge a fit that trusts constants to 0.01%, so the averages are also given without them.

### 3.9 Scores and verdicts

The bond error of a molecule is the rms difference from the reference over its symmetry-distinct bonds, and the angle error the same over the angles
listed with the reference. A group's error is the mean over its molecules. All averages with the full data are over the same molecules for both kinds of target, at
most 18: sulfur dioxide is left out because its only bond has no class offset. The reduced-data averages also leave out benzene.

*Table 4. Which comparison answers which question. Class offsets unless stated; each line is run at both levels. Eight comparisons can carry a verdict.*

| question | data | corrections | data weights | the hybrid against | verdict | result |
|---|---|---|---|---|---|---|
| 1(a) | full, class offsets and MP2 targets | fit level | Eq. (7) | the baseline, as run and held in symmetry | yes, 4 | Table 6 |
| 1(b) | full | fit level | Eq. (7) | matched diagonal prior | no | Table 6 |
| 2 | none; 23 other molecules | – | – | two other error covariances, by likelihood | Sec. 3.10 | Table 7 |
| 3 | single substitution | fit level | shared-error, with the electronic term | the baseline, both versions | yes, 2 | Table 8 |
| 3 | single substitution | fit level | Eq. (7) | the baseline, both versions | yes, 2 | Table 8 |
| 3 | parent alone | fit level | both | the baseline, both versions | no | Table 8 |
| 3 | full, single substitution, parent | published CCSD(T) | 0.01% common, 0.001% independent | the baseline, both versions | no | Table 9 |
| 4 | full | fit level | Eq. (7) | its own errors, as z | Sec. 3.11 | Table 10 |

*Rules.* Differences are hybrid minus the other method, so a negative value favours the hybrid. For each of the eight we give the mean paired difference in bond error with an interval, taken at each end as the wider of the paired
t interval and a bootstrap over molecules, and adjusted for eight comparisons (99.4%).

- One method is called more accurate only if the adjusted interval excludes zero against every version of the baseline: as run, held in symmetry, and, with MP2 targets, with MP2's angles. With Eq. (7) the same must hold with the shared-error weights.
- Whatever the verdict, the largest difference inside the interval is given in mÅ and as a share of the baseline's error.
- Each comparison is repeated with the electronic term, without the most influential molecule, and without six molecules whose references are in dispute (Sec. 5.3). Fewer molecules alone can lose a verdict, so the mean difference stands beside each repeat. A verdict that reverses is withdrawn.
- The paired difference in angle error stands beside each. The verdicts are about bond lengths only.

All other differences are given with 95% intervals and no verdict. The rules were fixed before any comparison from the final runs was read, and made stricter after four rounds of review by an AI assistant; S6 has every version. ⟨No outside spectroscopist has reviewed the work.⟩

*What the intervals refer to.* An interval over molecules speaks about the mean over a hypothetical population of similar molecules, of which ours are taken to be a random sample. They were chosen because data and references exist, and their scores shaped the program, so the stated coverage is not guaranteed.

*What to expect, and what "undecided" will mean.* Before reading any score we simulated the comparisons with the actual constants, data weights and Hessians, drawing true structures around the hybrid's own centre with errors of the size left in the pool after offsets (10.4 and 3.8 mÅ; the test molecules' are
smaller). This favours the hybrid; the baseline as run is not simulated. ⟨To be repeated with all Hessians of the final runs; so far with model Hessians.⟩

- If the inverse Hessian were exactly the right covariance, the hybrid would be better than the baseline by 7–10% of the latter's error. If the matched diagonal prior were right instead, it would still be better, by ⟨about two thirds of that, from six molecules at HF⟩. Most of the expected advantage thus comes from the centres and widths, not from the correlations.
- The adjusted interval would extend 16–18% to either side, a verdict would be reached in about 5% of such studies, and the largest difference not excluded would be about 22%, twice the largest one predicted.
- In comparison 1(b) the expected difference is within 1% either way. When the constants are as noisy as Eq. (7) says, a correlated prior passes part of the noise from the angles to the bonds and is expected to give slightly *larger* bond errors even if its covariance is the true one; with exact constants the order reverses.

So an "undecided" is the expected answer to 1(a). It will not show that the two are equally good, nor that the Hessian is wrong. It will show that with data like these the choice of covariance matters little even in the best case. As a yardstick set in advance, we call a bound small if it is below 0.5 mÅ, the uncertainty we accept for a
reference bond; only then can an analyst who needs no better accuracy choose either recipe.

### 3.10 A direct test of the correlations

The method assumes that the errors of a level of theory are correlated like thermal displacements on its own surface. The energy cost of geometry errors has been studied mode by
mode [Vuckovic2020; Vuckovic2022], and there the off-diagonal terms were found to matter little [Vuckovic2020], but not, to our knowledge, as a prior. We test the assumption without rotational data on 23 reference molecules from Ref.
[Piccardo2015], none of which appears in any fit of this paper. For each, the surface is shifted to targets from offsets of the *other* molecules, and we take the difference between the
reference and the shifted minimum in every symmetry-distinct bond and angle.

Three covariances compete to describe these differences:

- the *surface*, H⁺, which the hybrid uses;
- *no correlation* beyond what geometry forces, the matched diagonal prior;
- *random forces*, H⁺FH⁺ with independent force errors in every bond and angle (Sec. 2.2). Its errors are correlated through the same Hessian, in our molecules about twice as strongly as in H⁺.

Table 3 shows that errors differ in size between kinds of bond in ways no prior here knows, and a test that ignores this rewards whichever happens to have better widths. We therefore give each the same freedom: one factor for each of five
kinds of coordinate (bonds to H; other bonds among C, N and O; bonds to other elements; angles with an H end; other angles), fitted by maximum likelihood over all molecules, as in scaled
quantum-mechanical force fields. What is left to compare is correlation. Each covariance must also pass an absolute check: are the whitened errors, that is, the errors in units in which the covariance makes them independent and equally wide, as even in size as normal ones would be? This is a check for outliers, not proof that the covariance is right.

The possible answers are:

- *yes*, the errors are correlated as the inverse Hessian says: the surface has the highest likelihood of the three, fewer than 5% of data sets simulated under either rival show as large a gain over that rival, and it passes the check;
- *correlated*, but not shown to follow the inverse Hessian: the surface beats no correlation in the same sense but not random forces;
- *no*: no correlation has the higher likelihood, fewer than 5% of data sets simulated with the surface's correlations favour it as strongly, and it passes the check;
- *open* otherwise.

The 5% point without correlation is the strictest of three simulations: the fitted diagonal prior, errors of the sizes in Table 3 (O–O left out), and errors of one size for all bonds.

*Table 5. How often the rule would give each answer if one of the three covariances were the true one ⟨model Hessians; 23 molecules, 185 independent errors; 200 simulated studies each⟩.*

| truth | level | yes | correlated | no | open |
|---|---|---:|---:|---:|---:|
| the surface | HF / B3LYP | 14 / 17% | 1 / 2% | 5 / 5% | 80 / 76% |
| no correlation | HF / B3LYP | 2 / 2% | 0 / 0% | 34 / 34% | 64 / 64% |
| random forces | HF / B3LYP | 0 / 1% | 28 / 30% | 2 / 4% | 70 / 65% |

False answers are rare, but the question will probably stay open (Table 5). The test has other limits. A *no* speaks against the surface's correlations, not against all: errors that come from forces along the bonds alone would give it in two of three studies. The uncertainty of the references is not included, although 30 of the 105 distinct bonds have stated uncertainties of 0.6 to 1.6 mÅ. The N–N bonds of pyridazine
and pyrazole have no offset. The result is repeated without the molecule that favours the answer most, without the two known outliers (ammonia and dioxirane, Sec. 4.2), with angles counted in radians, and for B3LYP-type functionals with a larger basis: ⟨PBE0/def2-TZVP, with offsets from its own minima⟩.

### 3.11 Uncertainties and cost

*Uncertainties* are judged by z = (fitted − reference)/(reported standard deviation) for each distinct bond, pooled over molecules. The reference's own uncertainty is not included. For a perfectly calibrated posterior
on these molecules the rms z would fall between ⟨0.8 and 1.2⟩ in 95% of cases. Inside that band the answer to question 4 is yes on average; below it the stated uncertainties are too large, above it too small. Two things lower z: a prior wider than the errors of its centre, and constants better than their weights say. ⟨At the errors of
the pool we expect 0.8 if the constants are as uncertain as Eq. (7) says and 0.4 if they are exact, so a value below the band is likely.⟩ A yes would not prove the prior width and the data weights right one by one, because one that is too wide can hide one that is too narrow. We therefore also give the rms z for each kind of bond in Table 3.

*Times* are CPU times on one thread of one machine (⟨CPU; up to four jobs ran side by side⟩), from the molecular formula to the answer: the theory minimum, the
corrections, the shift, any MP2 search and all three starts. The split between the corrections and the fit was not recorded. Separate predicates need the same corrections and targets, so their own least-squares
time, a fraction of a second, is not a fair measure of their cost, and we give both. The cheapest rivals are also shown: the improved bond lengths without any fit, which cost the theory minimum alone or an MP2 search. As a marker of cost we also give frozen-core CCSD(T)/cc-pVTZ minima of nine small molecules ⟨names⟩. Their bonds are
themselves a few milliångström too long, and about 20 mÅ for S–O, so they do not show what CCSD(T) can reach.

## 4. Results

⟨Every number in this section comes from the runs of commit 6531649, except where Sec. 4.2 says otherwise.⟩

### 4.1 Accuracy with the full data

⟨Figure 2: bond error of each test molecule. Mean bond and angle error by group and level for every method of Table 1 and both kinds of target. Table 6: the comparisons of question 1, each with its adjusted interval, the largest difference not excluded beside the largest
expected, the verdict, what the repeats leave of it with the mean difference in each, and the angle difference. One line repeats the full-data fits with shared-error weights, one uses the tight MP2 predicates.⟩

⟨Text for 1(a): the expected and the observed difference, the bound against the 0.5 mÅ yardstick, then the verdict, for the baseline as run and as held in symmetry. The molecules the hybrid loses on, by name.⟩

⟨Text for 1(b): the hybrid against the matched diagonal prior, beside the simulated chance of seeing a difference.⟩

### 4.2 Do the errors follow the inverse Hessian?

⟨To be rerun with the released script on all 23 reference molecules; the values in this paragraph come from Hessians stored during development, for 18
molecules at HF and 19 at B3LYP.⟩ With λ from Eq. (5), the prior's standard deviations for single bonds run from 13 to 27 mÅ at HF and
from 4 to 9 mÅ at B3LYP. The ratio of its rms angle width to its rms bond width is 0.14° per mÅ at both levels. The real errors have a similar
ratio. After class offsets from the other molecules, the rms bond error is 8.7 mÅ at HF and 2.9 mÅ at B3LYP (smaller than in Table 2, because only the molecules from Ref. [Piccardo2015] are included), and the rms angle
error is 1.48° and 0.49°, which gives 0.17° per mÅ at both levels; from medians it is 0.12° and 0.18°. Two outliers supply much of the HF values: ammonia,
which that level makes too flat by 9°, and the O–O bond of dioxirane, without which the bond error is 7.3 mÅ. On average, then, the surface divides its doubt between
bonds and angles to within a factor of about 1.5 of the way the real errors do.

*Among kinds of bond it does not.* The prior gives the widest margins to bonds that need them least. ⟨From the HF runs so far:⟩ bonds to hydrogen get 20–24 mÅ although their targets are good to 3.8 mÅ, more than the bonds among C, N and O (13–23 mÅ), whose targets are off by 10.6 mÅ (Table 3). ⟨Rank correlation between width and error by kind: …⟩ An energy
surface knows how soft a bond is, not how well a level of theory describes it or how well an offset repairs it. Even if its correlations are right, its widths for bonds are not, and the correlation test sets them free for that reason.

*Correlations.* ⟨Table 7: the test of Sec. 3.10 at each level: the gain over each rival in likelihood, the simulated p values, the absolute checks, the width factors, the answer, and the repeats. Also the test with Eq. (2) as it stands, without free factors, and its check.⟩ In the prior itself the correlations are modest: at HF, over ⟨six⟩ test molecules, their
rms value is 0.06 between two bonds, 0.12 between a bond and an angle and 0.30 between two angles, the last mostly because ring angles depend on one another; the matched diagonal prior has 0.03, 0.08 and 0.29.

### 4.3 Reduced data

⟨Table 8 and Figure 3: mean bond error against data set for the hybrid, the baseline and the targets alone, with bonds to
hydrogen shown apart, first with shared-error weights and beside them with Eq. (7). Table 9: the 11 and 10 molecules with published corrections, with χ² and the misfit of the reference; averages with and without formaldehyde and hydrazoic acid.⟩

### 4.4 What the prior and the constants each decide

⟨The hybrid against the fixed quadratic and against the frequency calculation only, with the
largest change for any molecule. The share of the structure fixed by the constants, tr[(G + λH)⁺G]/k, where G = JᵀΣ⁻¹J is the information in the
constants and J the derivative of B along the k symmetry-allowed displacements, for the full and reduced sets.⟩ With Eq. (7) and single substitution at B3LYP that share is about 0.33,
against 0.31 for the parent alone; with shared-error weights it is 0.51, and 0.80 if the independent error is 0.001%. ⟨To be recomputed for all molecules.⟩

### 4.5 Uncertainties

⟨Table 10 and Figure 4: rms z by group, level and kind of bond against the band and the two expectations of Sec. 3.11, and the cumulative distribution of |z|
against the normal one.⟩

### 4.6 Offsets against MP2 targets

⟨The same tables read across the two kinds of target, with sulfur dioxide apart.⟩

### 4.7 Cost

⟨Table 11 and Figure 5: median CPU time and bond error for the theory minimum, the improved bond lengths without a fit (class offsets, MP2), the hybrid with either target, and CCSD(T)/cc-pVTZ, on the same nine
molecules; the hybrid's time for all 19 apart.⟩

## 5. Discussion

### 5.1 What the prior contributes

⟨To be written from Secs. 4.1–4.4.⟩ With the weights of Eq. (7) the prior takes part in every fit here (Sec. 3.3), so these comparisons do not
show how either prior would behave in an analysis that trusts high-level corrections to a few parts in 10⁵. There the constants of a full
set of isotopologues fix the structure, and the prior hardly matters. With few isotopologues it still does, and Table 9 is our only evidence on that case.

### 5.2 When to use it

⟨To be written from Secs. 4.3 and 4.7.⟩

### 5.3 Limits

*The corrections are the weakest physical input.* They come from HF or B3LYP cubic force fields with a small basis. The 15%
uncertainty assigned to them is an assumption, not a measurement.

*The electronic term is left out of the main fits,* although the reference structures include it. ⟨Table 6 shows what each comparison becomes with it.⟩ It matters for formaldehyde, thioformaldehyde and ozone.

*The offsets are coarse.* A class ignores bond order, with the errors of Table 3. Some classes rest on
few bonds: C–N on three (HCN, HNC and pyrrole), O–O on two or three. Hydrazoic acid, 1,2,4-triazole and sulfur dioxide have bonds without any offset.

*The test molecules shaped the program* (Secs. 3.6 and 3.9).

*Some references are less certain than printed.* For six test molecules the source prints two structures, obtained with corrections from two
methods, that differ by more than 0.5 mÅ in some bond: aziridine (1.27 mÅ), formic acid (1.10), dimethyl ether (1.00), maleic anhydride (0.80),
thioformaldehyde (0.66) and acrolein (0.60). Formaldehyde's reference misses its own source's constants by up to 0.17% in A, about 0.3 mÅ, and no published structure reproduces the A constant of hydrazoic acid. Ref. [Piccardo2015] does not state the confidence level of its uncertainties. Two C–S
references in the pool (1,2,4-thiadiazole and isothiocyanic acid) meet the 0.5 mÅ limit only when their published intervals, 0.6 and 0.7 mÅ, are
read as 95% half-widths. For furan and oxazole, recent work revised the structure after treating the rotation of the principal axes
[Esselman2026; Mehalko2026]. We use the revised structures. The problem has been known in heterocycles for some time [Demaison2011Heterocycles].

*The set is small and mostly rigid.* It holds closed-shell molecules of up to twelve atoms, with first- and second-row elements. The
methyl torsions of dimethyl ether are treated like any other vibration. Nothing here speaks to open-shell, metal-containing or floppy
molecules, or to molecules with several conformers.

*Two levels of theory.* The conclusions hold for HF/6-31G and B3LYP/6-31G(d). A double-hybrid functional with a triple-zeta basis costs about as much as the MP2 step used
here and gives better geometries and force fields. Whether an energy prior still helps there is open.

## 6. Conclusions

⟨To be written from the results, for the two levels studied.⟩

## Data and code availability

The program, the benchmark scripts, the configurations and every raw result file (one per molecule, level and method, with its commit,
package versions and timings) are at ⟨repository and archive DOI⟩. Each fit also stores its constants, weights, gradient and Hessian, so
that the least-squares comparisons can be repeated without a quantum-chemistry program. The fits come from commit 6531649 and
the analysis from commit ⟨…⟩. ⟨A clean installation of both from the pinned package versions reproduced two of the stored results to the last
digit; to be repeated at these commits.⟩

## Use of AI tools

Program development, the benchmark scripts, the literature search, the reviews mentioned in Sec. 3.9 and drafts of this text were
produced with the help of an AI assistant (Claude, Anthropic; ⟨model versions and period of use, to be completed by the author⟩). ⟨The author
directed the work, confirmed the comparison rules, exclusions and interpretation, checked the results and the references, and takes full
responsibility for the content. To be signed only when true; the journal's own policy decides the wording and place of this statement.⟩

## Conflicts of interest

⟨None.⟩

## Supporting information

- S1. The correlations in each prior. Results for every molecule, method and level, with excluded molecules and the reason, and sulfur dioxide with MP2 targets; every bond
  target; the widths of the three priors for every bond and angle; sensitivity of the baseline to its angle widths.
- S2. Reference structures with sources and uncertainties, whether their analysis used predicates and whether it included the electronic term; how far each reference is from its own constants; every
  rotational constant fitted; corrections against published ones, and the reasons for the shared-error weights; equilibrium inertial defects with and without the electronic term; corrections computed at the shifted minimum for two molecules.
- S3. The bond-class offsets, every contributing bond, and the reference pool.
- S4. Electronic-structure settings and numerical limits, configurations, package versions and the commands that reproduce every table and figure.
- S5. The other fits (fixed quadratic, frequency calculation only, bare theory minimum, one width per distinct bond, tight MP2 predicates), the correlation test against further priors, and
  the reduced-data results for every molecule.
- S6. How the test molecules shaped the program, and the rules of Sec. 3.9 in every version, with dates.

## References

BibTeX keys refer to `references.bib`.
