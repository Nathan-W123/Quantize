# Quantum refinement of equilibrium structures from sparse rotational data through a joint objective

Nathan Ward

Independent researcher

*Working draft of 31 December 2026. The results with the full data are in, and those with sparse data at HF. Everything that waits for calculations or for the author is marked ⟨pending⟩.*

## Abstract

The rotational constants of a few isotopologues often do not fix the equilibrium structure of a molecule. The missing information is usually added as computed
bond lengths and angles that count as extra observations, with uncertainties set by hand (separate predicates, as in mixed estimation). Quantum refinement, known from
crystallography, adds a computed energy instead. We apply it to rotational constants corrected for vibration. One joint objective holds the misfit of the constants and the
energy surface of one HF/6-31G or B3LYP/6-31G(d) calculation, whose minimum has first been moved to better bond lengths. The surface brings its own force constants and correlations; one overall uncertainty per level is still set by hand.

The main question is whether this *hybrid fit* gives better structures than separate predicates when the data are sparse: the parent species alone, or with its singly substituted species.
At HF, over 17 molecules, its mean bond error is 0.3 to 0.9 mÅ lower with either set and either kind of bond target, for example 5.7 against 6.5 mÅ with single substitution and targets corrected by class of bond. Every interval of the difference includes zero, so this does not decide the question. ⟨pending: sparse data at B3LYP and with the stricter versions of separate predicates⟩
On reference molecules, and without any rotational data, we also measure how strongly the errors of such a surface follow the correlations of its Hessian.

As a check we fit the full data of 18 molecules. With bond targets corrected by class of bond, the mean bond error of the hybrid fit is 3.8 mÅ on the HF surface and 1.6 mÅ on the B3LYP surface, against 4.7 and 2.0 mÅ for separate predicates on the same targets.
With MP2/cc-pVTZ bond lengths as targets it is 2.7 mÅ at both levels, against 3.4 mÅ (HF) and 2.3 mÅ (B3LYP). The HF and B3LYP minima alone give 14.1 and 7.3 mÅ. Adjusted for the number of comparisons, the interval of every difference between the two fits includes zero, so these results do not show that either fit is better.
The hybrid's errors are 0.4 to 0.8 of its stated standard deviations. ⟨pending: the stricter versions of separate predicates, the correlations of the errors, the blind test⟩

No constant is trusted to better than 0.1% in the main fits, so theory influences every structure, and the molecules' scores were known during development.

## 1. Introduction

Rotational spectroscopy measures the moments of inertia of a molecule to seven or more digits. Two other things limit the
structure they give. The measured constants belong to the vibrational ground state and must be corrected to equilibrium.
And a molecule has more structural parameters than one species has constants, so several isotopologues are needed. The
semi-experimental method [Pulay1978; Demaison2011; DemaisonVogt2020; Piccardo2015; Penocchio2015] answers the first point with
computed vibration–rotation corrections and the second with isotopic substitution. With good corrections and a full set of
isotopologues it reaches a precision of a few tenths of a milliångström [Zdanovskaia2025].

Often the isotopologues do not suffice. Atoms near a principal axis or plane barely affect the moments, and enriched samples may not
exist. The missing information then comes from theory. Some parameters are held at computed or transferred values [Piccardo2015], or
computed bond lengths and angles are added to the least-squares system as extra observations, called predicates, each with an assigned
uncertainty. The latter is mixed estimation [TheilGoldberger1961; Bartell1975; Demaison2011; VogtSugars2016; Vogt2018; Mendolicchio2017]. Gas
electron diffraction does the same with flexible restraints [Blake1996; Brain1996; Mitzel2003; Vishnevskiy2012] or with a regularising term that keeps the
geometry and the force field close to their ab initio values [Kochikov1998; Kochikov1999; Kochikov2000; Kochikov2001], reviewed in Ref. [Kuramshina2017]. Regularisation has also been proposed for fits to rotational constants alone [Krasnoshchekov2006].

We call *prior* what is assumed about the structure before the constants are used: a most likely structure (its centre), how far each
bond and angle may depart from it (its widths), and how those departures go together (its correlations). Predicates with uncertainties
are one such prior. The analyst sets the widths and nearly always leaves out the correlations. A recent program makes the choices of coordinates, constraints and parameter classes explicit, and in one example varies the widths of the predicates [Barone2026]. A frequency calculation offers
both. Its Hessian, the matrix of force constants, says that a bond is stiff and a ring angle is not, and that moving one coordinate relaxes others.
Whether the *errors* of a calculation follow the same pattern is another matter (Sec. 2.2).

Computed energies have entered structure fits before: a molecular-mechanics energy for the outer atoms in electron diffraction
[Hinchley2004; Kafka2007], empirical energies in crystallography [JackLevitt1978] and later quantum energies, which is called quantum refinement [Ryde2002; Ryde2003; Zheng2017;
Zubatyuk2025], and a Boltzmann factor of the energy as the prior in structure determination from NMR data [Rieping2005; Habeck2006].
Restraint parameters have been derived from a computed Hessian [Nilsson2003].

A quantum energy also brings its level's systematic error into the fit, and at an inexpensive level that error is large: HF/6-31G makes
C–F bonds 26–35 mÅ too long in our reference molecules. Much of it is regular, and empirical bond corrections are old [Schafer1982].
"Offset forces" along the bonds were introduced to improve low-level geometries [Fogarasi1992] and carried into joint fits to crystallographic data
and a quantum energy [Sigfridsson2002; Ryde2003]. Bond lengths improved by pair of elements [Penocchio2015] have been proposed as predicates
[Ceselin2021], as has an offset taken from the same bond in another molecule [DemaisonLievin2024].

Every ingredient of this paper is therefore known, and so is the general form, because mixed estimation allows any covariance for the predicates [TheilGoldberger1961]. We do not claim the method's form.
Three things we have not found. The first is the application: quantum refinement against rotational constants, that is, a fit in which a quantum energy surface, and so its inverse Hessian as the covariance, is the prior. It is meant for molecules with few measured isotopologues.
The second is a measurement of how the errors of an inexpensive surface are correlated: not at all, as its inverse Hessian says, or as independent errors of its forces would make them (Sec. 2.2). The errors of predicted rotational constants have been calibrated statistically [Lee2020], but that is another question.
The third is a controlled test, in such fits, of whether the inverse Hessian helps as the covariance of the prior. ⟨pending: the original papers of 1998–2001 and 2006, so far read only as abstracts⟩

In the *hybrid fit* the quantum energy surface itself, moved to better bond lengths and scaled by one factor, is the prior. With *separate predicates* each bond and angle has its own computed value and its own width, and no
correlation is stated. We ask four questions:

1. With sparse data, the parent species alone or with its singly substituted species, does the hybrid fit give better structures than separate predicates? This is the main question, because the fewer the constants, the more the prior decides.
2. With the full data and identical bond targets, (a) does it give better structures, and (b) how much of any difference remains when the
   predicates also have the hybrid's centres and nearly its widths, so that little but the stated correlations differs?
3. How strongly do the errors of an inexpensive surface follow the correlations of its inverse Hessian?
4. Do the uncertainties stated by the hybrid fit match its errors?

Questions 1 and 2(a) compare complete recipes, so a better score would not prove the Hessian right; 2(b) is the controlled test, and question 3 asks about the Hessian directly, without rotational data. With
18 molecules the answer to 2(a) will most likely be an upper limit on the difference and not a winner (Sec. 3.9). The purpose is not to compete with semi-experimental
structures built on high-level force fields, which serve here as the reference.

## 2. Theory

### 2.1 The objective

Let x be the nuclear coordinates and B(x) the rigid-rotor constants of every isotopologue. The fit minimises one joint objective,

  Φ(x) = ½ d(x)ᵀ Σ⁻¹ d(x) + λ E′(x),  d(x) = Bₑ − B(x).  (1)

Bₑ are the measured constants corrected to equilibrium, Σ is their covariance (Sec. 3.3), E′ is the shifted energy surface (Sec. 2.3) and
λ, in inverse energy, sets how much the surface counts. Both terms act in every step of the fit; the surface is not only its starting point. In Bayesian terms [Rieping2005; Habeck2006] the first term is the likelihood, how probable the measured constants are for a given
structure, and exp(−λE′) near one minimum of the surface is the prior. Together they give the posterior, how probable a structure is once both are known, and the x that minimises Φ is the most
probable structure. The prior has the form of a classical Boltzmann distribution with 1/λ in the place of k_BT. At the widths used here 1/λ corresponds to
roughly 20 K at B3LYP and 200 K at HF ⟨pending: final values⟩; this is a measure of firmness, not the temperature of the sample.

### 2.2 Relation to mixed estimation

Near the minimum x₀ of E′ the surface is quadratic, and the prior term becomes

  λ E′(x) ≈ const + ½ (x − x₀)ᵀ λH (x − x₀),  (2)

a Gaussian prior with covariance (λH)⁺. Here H is the matrix of second derivatives of E′ at x₀, and ⁺ the inverse taken over the internal
motions only. Mixed estimation adds instead

  ½ Σⱼ [(qⱼ(x) − qⱼ⁰)/wⱼ]²,  (3)

with chosen coordinates qⱼ, computed values qⱼ⁰ and assigned widths wⱼ. Its general form allows any covariance for the predicates
[TheilGoldberger1961], so Eq. (2) *is* a mixed estimation, whose predicates cover every coordinate and whose covariance is the inverse
Hessian. From here on we call the usual form, Eq. (3) with a diagonal covariance, *separate predicates* (Figure 1b). What is tested is the choice of covariance and, for large
moves, the anharmonic part of E′.

Is the inverse Hessian a good choice? If the forces of a level of theory are off by f at the true structure, its minimum is off by H⁺f to first order. Independent force errors of similar relative size in every bond and angle
then give errors that are correlated through the Hessian, but with a covariance H⁺FH⁺ (F diagonal) and more strongly than in H⁺. For H⁺ itself to be right, F would have to equal H: force errors that grow with the stiffness and are themselves correlated as the force constants are coupled. We know no reason why they should.

The minimum used here is the shifted one (Sec. 2.3), and that changes the argument. Its bonds sit on their targets and its angles relax on the surface. To first order the errors of the angles are

  δ_a = H_aa⁻¹ (f_a − H_ab δ_b),

where the subscripts stand for the blocks of angles (a) and bonds (b). The part that follows the bonds is what the inverse Hessian says, so some of the assumed correlation is there by construction, whatever the errors δ_b of the targets are.
Those of MP2 targets have nothing to do with H. Those of class offsets do: such a target is the level's own bond length less a constant, so independent force errors still leave their own pattern in it.
The inverse Hessian is thus a hypothesis with two halves, widths and correlations. Section 4.2 judges the widths from known errors, and Sec. 3.10 measures the correlations.

### 2.3 The shifted surface

The minimum of an inexpensive surface is in the wrong place by a roughly known amount. Following the offset-force idea
[Fogarasi1992], we move it with a term linear in each covalent bond length r_b (Figure 1a):

  E′(x) = E(x) − Σ_b τ_b r_b(x).  (4)

The constants τ_b are solved for each molecule so that the minimum of E′ has given target bond lengths (Sec. 3.4). Being
linear in the bond lengths, the term adds no stretching or bending force constant of its own: in internal coordinates that
include the bonds, the Hessian of E′ is that of E at the shifted geometry [AllenCsaszar1993]. Bond angles and torsions are
not targeted. They take the values the surface gives them once the bonds have their targets.

*Figure 1. How theory enters the two kinds of fit, for an invented molecule with one bond and one angle. (a) Subtracting τr
from the computed energy E, with τ a constant, moves the minimum to the target bond length (τ is negative here; both curves have their
minimum at zero). (b) Cross: the structure expected before the constants are used. Grey band: structures that agree with the constants.
Ellipses: one (dark) and two (pale) standard deviations of the prior, without correlation (orange) and with it (blue; drawn with a correlation of −0.4, about the largest between a bond and an angle in our molecules; most are far smaller, S1). Markers: the resulting fits. Widths and centres are drawn equal to show correlation alone; in questions 1 and 2(a) they differ too.*

### 2.4 The width

One hand-set width per level of theory, σₓ, fixes λ for each molecule. We choose λ so that the prior's own variances of the covalent bonds average σₓ²:

  λ = (1/(n σₓ²)) Σ_b ∇r_bᵀ H⁺ ∇r_b,  (5)

where ∇r_b is the derivative of bond length b with respect to the coordinates, n the number of bonds and H the Hessian of E′ at the last point where it was computed, at the end the answer itself; λ is updated with it.
Everything else about the prior follows from H: a stiff bond gets a narrower width than a soft one, an angle gets a width
without anyone choosing it, and coordinates that relax together are correlated.

Equation (5) averages over all displacements, including those that break the symmetry of the molecule, while the fit moves
only along those that keep it. For a set of p equivalent, weakly coupled bonds the prior on their common length is
therefore about √p narrower than σₓ: at HF, 14 mÅ for the O–H bonds of water.

We use σₓ = 20 mÅ for HF/6-31G and 7 mÅ for B3LYP/6-31G(d), estimates of each level's bond error before any offset, made early in development (S6).
They are now about twice the errors of the bond targets (Table 2). With MP2 targets the same widths are inherited, although those centres do not depend on the fit level and are probably good to about 5 mÅ.
At HF the prior is then about four times too wide, so that comparison says little about MP2 bond lengths with the tight widths an analyst would give them. Recent mixed-estimation fits give predicates from better calculations 2 mÅ and 0.2–0.3° [Dindic2021; Dindic2022; Koziol2023].

### 2.5 The fits in brief

Table 1 lists the fits that carry the argument. The *reference pool* is a set of other molecules with known structures, from which class offsets and class widths come (Sec. 3.4). Section 3.7 gives the details and Table 4 (Sec. 3.9) shows which question each fit answers.

*Table 1. The main fits. Targets are the improved bond lengths of Sec. 3.4 (from class offsets or MP2, run separately). The shifted minimum is that of E′.*

| name | bonds centred on | angles centred on | widths |
|---|---|---|---|
| hybrid fit | targets | the shifted minimum | from H, Eq. (5) |
| separate predicates, as run | targets | theory minimum; with MP2 targets also the MP2 minimum | σₓ for every bond; 1.5° (HF), 0.525° (B3LYP) |
| **the same, held in symmetry** (main version) | targets | the same | the same |
| the same, class widths | targets (class offsets only) | theory minimum | by kind of bond, from the reference pool (Table 3) |
| matched diagonal prior | targets | the shifted minimum | nearly the hybrid's; the predicates are independent, but ring angles stay correlated through geometry |
| targets alone | targets | – | no fit; shows what the data add |
| no prior | – | – | shows what the prior adds; only for molecules whose constants determine every bond to better than 0.1 Å |

## 3. Methods

### 3.1 Electronic structure

The fit levels are RHF/6-31G and B3LYP/6-31G(d), with analytic gradients and Hessians from PySCF [Sun2020PySCF]. They were
chosen as inexpensive levels with large errors, not as recommended levels for structures. Each fit starts from the level's own minimum, whose search was itself started
near the answer: at the reference structure with random shifts of 0.03 Å.
B3LYP is the variant with the VWN-RPA correlation functional (libxc 402), d functions are spherical, integrals are exact (no density
fitting), and the integration grid is PySCF's level 3. S4 lists the convergence limits, the finite-difference steps and the rule that
decides which atoms are bonded.

### 3.2 Equilibrium constants

Only constants determined in the original studies are used. The equilibrium constants are

  Bₑ = B₀ + ½ Σᵥ αᵥ + ΔB_el + ΔB_BO,  (6)

with B₀ the measured ground-state constant.

*Vibration.* The vibration–rotation constants αᵥ, one for each normal mode v, come from second-order vibrational perturbation theory at the fit level: the harmonic
and Coriolis parts from the Hessian, and the anharmonic part from cubic force constants obtained by central differences of
analytic Hessians along the 3N−6 normal coordinates. They are computed once, at the level's own unshifted minimum, so that the same
corrections serve every method and both kinds of target. When substitution exchanges the order of two principal axes, their
corrections are exchanged with them, but a smaller turn of the axes between that minimum and the true structure is not corrected; it is largest for furan at HF (S2). ⟨pending: the change when the corrections are computed at the shifted minimum, S2⟩
B3LYP corrections are established in semi-experimental work, with larger basis sets than this one [Piccardo2015]; Hartree–Fock cubic constants have a longer history [Pulay1978] but are not used for accurate
structures today. S2 compares both with published corrections.

*Electrons.* The electrons do not follow the nuclei perfectly, so each constant is also corrected by ΔB_el = −(m_e/m_p) g B, where g is
the corresponding diagonal element of the molecular g tensor, computed at B3LYP/6-31G(d) for every species. The term is below 0.04% except for the A constants of thioformaldehyde (0.30%), ozone (0.22%) and
formaldehyde (0.16%). Measured g tensors change it by at most 0.01% for the test molecules checked (S2), so it gets no uncertainty of its own. At least 18 of the 19 reference structures of the test molecules include it.

ΔB_BO is a placeholder for the breakdown of the Born–Oppenheimer approximation [Watson1980], with an uncertainty at least as large as its
value; it changes bond lengths by at most 0.04 mÅ. Three effects of less than 0.01% are left out: second-order vibrational terms, centrifugal contributions and differences between reductions (S2).

### 3.3 Data weights

The covariance of the equilibrium constants is

  Σ = diag(σ_ind²) + D P D.  (7)

Each vibrational correction is given a standard deviation of 15% of the summed magnitudes of its harmonic, Coriolis and anharmonic parts,
but not less than 0.5 MHz or the numerical error of the finite differences. These standard deviations form the diagonal matrix D. P
correlates the same constant (A, B or C) across isotopologues with coefficient 0.99, because one force field makes nearly the same error
for each of them. The independent part σ_ind combines the measurement and breakdown uncertainties, with a floor of 0.1% of the constant.

The floor decides how much the data can say. With it, the constants alone leave a bond uncertain by 15 mÅ (median over the 87
bonds of the test molecules), against the 7 mÅ (B3LYP) and 20 mÅ (HF) allowed by the prior ⟨pending: final value⟩. The prior
therefore takes part in every fit, also with full isotopic data.

The floor treats the errors of the corrections as independent, which they are not: an error of the force field shifts the constants of all isotopologues by nearly the same fraction. Independent errors of that size blur the small differences
between isotopologues, which carry the structural information. We kept Eq. (7) because it was in use when the comparison was fixed, and add *shared-error weights*: an error of 0.1% common to all species along each principal axis of the parent, and an
independent error of 0.01%, or 0.03% for a species with deuterium. The values come from published B3LYP (with a quadruple-zeta basis) and CCSD(T) corrections of H₂CS alone [Muller2019] and have not been adjusted since; S2 compares them with the errors of our corrections for 12 molecules ⟨pending⟩.
A comparison must come out the same way with both weightings to be called decided (Sec. 3.9). Other weights tried during development, some of which roughly halved the hybrid's error at B3LYP, are in S6 with the reasons for not using them here.

Both weightings count three constants per species. Sixteen of the 19 test molecules are planar, and the errors of a force field nearly keep the relation I_c = I_a + I_b of a planar molecule, so for these a species supplies two independent constants rather than three. A repeat uses A and B only.

### 3.4 Bond targets

*Class offsets.* A class is a pair of elements, so C–C and C=C share one offset: the mean theory-minus-reference error of the bonds of
that class in a pool of reference molecules, 36 at B3LYP and 34 at HF. All are equilibrium or semi-experimental equilibrium structures, 24
of them from Ref. [Piccardo2015], and a bond counts only if its stated uncertainty is at most 0.5 mÅ. The theory lengths less their offsets seldom close a ring at the theory's angles, so a least-squares step reconciles the two, with weights of 0.02 Å per degree. That step is not innocent. In thiophene and thiazole at HF, where the C–S offset is large, it takes about 14 mÅ of the 80 mÅ offset
back and moves the opposite C–C or C–N bond by 20 mÅ; elsewhere it moves a target by at most 5 mÅ at HF and, everywhere, by at most 4 mÅ at B3LYP (S1). On average it changes their error by less than 0.1 mÅ (Table 2). We kept it, because it is the program's, and repeat the fits with the targets before it. Classes without a reference
(N–N, N–O, S–O) get no offset. S3 lists the offsets and every contributing bond, S1 every target.

*MP2 targets.* The targets are the bond lengths of the molecule's own frozen-core MP2/cc-pVTZ minimum. They need no reference
molecules, although σₓ still rests on some.

For either kind, the τ_b are found by Newton iteration on the real surface, with equal τ for symmetry-equivalent bonds. The iteration aims at 0.01 mÅ, and its result is accepted if every bond is within 0.1 mÅ of its target. If it is not, or the MP2 search does, the molecule is excluded from every table
at that level and listed.

*How good the targets are.* On average the errors left after the offsets are 1.4 to 2.8 times smaller than σₓ (Table 2), but they differ fivefold between kinds of bond (Table 3). The offsets work for bonds to hydrogen, fluorine
and chlorine. For bonds among C, N and O they help at B3LYP but barely at HF, where the error varies strongly within a class: in thiophene and thiazole the short ring bonds are still 19–21 mÅ too short after the offsets and the long ones 25–27 mÅ too long. For C–S the error left is as large as σₓ,
mostly because C=S and C–S share an offset (thioketene ends 35 mÅ too short at HF and 10 at B3LYP). For O–O the offset makes matters worse. 
The MP2 targets are on average better than the class offsets at HF and worse at B3LYP (Table 2). MP2/cc-pVTZ makes the C=O bonds of our references 5–7 mÅ too long, and the S–O bonds of sulfur dioxide 29 mÅ, partly because cc-pVTZ lacks the tight d functions sulfur needs
[Martin1998; Martin1999SO3].

*Table 2. Errors of bond lengths before any fit, against the prior width (mÅ). Pool rows are rms values over 94 (HF) or 97 (B3LYP) bonds;
rows for the test molecules are means over molecules of each molecule's rms. The row for all 19 test molecules after offsets is the quantity by which the final offsets were accepted, so it is not an independent check. The offsets are compared before the step that closes the rings, except in the row that says so.*

| | HF/6-31G | B3LYP/6-31G(d) |
|---|---:|---:|
| prior width σₓ | 20 | 7 |
| reference pool, no offsets | 27.5 | 10.3 |
| reference pool, after offsets, same molecules | 8.0 | 3.2 |
| reference pool, after offsets, each molecule left out in turn | 10.4 | 3.8 |
| 19 test molecules, after offsets | 14.4 | 4.4 |
| the same without sulfur dioxide, whose bond has no offset | 8.3 | 2.8 |
| the same 18, only bonds that have an offset | 7.9 | 2.5 |
| the same bonds, after the step that closes the rings | 7.9 | 2.6 |
| 19 test molecules, MP2 targets (the same at both levels) | 5.5 | 5.5 |
| the same without sulfur dioxide | 4.2 | 4.2 |

*Table 3. RMS errors by kind of bond in the reference pool (mÅ), before and after offsets from the other molecules. A bond without
another molecule in its class is left out. The "after" columns are the class widths of Table 1.*

| bonds | HF: n | before | after | B3LYP: n | before | after |
|---|---:|---:|---:|---:|---:|---:|
| to hydrogen | 49 | 11.4 | 3.8 | 50 | 7.3 | 1.9 |
| C–C, C–N, C–O | 29 | 12.5 | 10.6 | 29 | 5.9 | 3.6 |
| C–F, C–Cl | 9 | 54.5 | 7.1 | 9 | 19.6 | 5.8 |
| C–S | 5 | 80.9 | 20.9 | 6 | 22.4 | 7.9 |
| O–O | 2 | 21.2 | 42.3 | 3 | 6.8 | 8.0 |

### 3.5 Minimisation and uncertainties

Equation (1) is minimised by damped Gauss–Newton steps with the gradient and Hessian of E′ added to the normal equations, moving only along
displacements that keep the point group. Each step is solved inside the space of those displacements; the program's default, which projects a step solved in the full space, can stop up to 0.7 mÅ short of the optimum when an isotopologue breaks the symmetry. The Hessian is recomputed at the answer and the fit is converged again. Three starts are used, the theory minimum and
two copies displaced at random by 0.03 Å within the point group; S4 gives the rule that chooses among them, the step control and the convergence limits.

The reported standard deviations are those of the Gaussian approximation to the posterior at the answer, over the symmetry-allowed internal directions. The data's part of the second derivative of Φ is the Gauss–Newton one. If along one of the three softest directions
using the exact one instead would change the whole curvature, prior included, by more than half, it is used there, unless it is negative or cannot be trusted (S4). The standard deviations are not rescaled by the residuals.

### 3.6 Test molecules

Nineteen test molecules carry the conclusions (S2 lists every reference, its source and every constant fitted). None contributes to the offsets. Eleven are rings: aziridine, cyclopropanone, furan, thiophene,
oxazole, thiazole, 1,2,4-triazole, maleic anhydride, benzene, pyridine and pyrimidine. Eight are small or open-chain molecules:
formaldehyde, thioformaldehyde, ketene, formic acid, acrolein, sulfur dioxide, hydrazoic acid and dimethyl ether. All are planar
except aziridine, cyclopropanone and dimethyl ether, and dimethyl ether is the only one with large-amplitude motion. Nine more molecules, four that are also in the offsets pool and five without an equilibrium reference, are reported apart in S1 and never averaged with these.

*The test molecules are not unseen.* No parameter was fitted to them, but their scores were in view when the bond classes, the data weights, the default targets and
the meaning of σₓ were settled, all 19 were used to accept the final offsets, and earlier versions of the main comparison had been read on many of
them when the rules of Sec. 3.9 were written. S6 gives the earlier results, choices and dates.

The references are semi-experimental structures from the literature, most of them determined from the same published constants that we
fit. With the full data the comparison tests whether an inexpensive force field, a prior and generic weights recover what a dedicated high-level analysis obtained from
those constants; with sparse data, how much of it survives when most constants are withheld. A reference that itself rests on predicates would favour that method. We found no sign of this for 16 of the 19; for formic acid, maleic anhydride and dimethyl ether we could read only the abstracts (S2), and the repeat without disputed references (Sec. 3.9) leaves these three out too.

*The blind test.* The list was fixed and recorded before any calculation on it. A search of open sources gave 13 candidates that this project had never named (propane had been, and is therefore out). The list holds all of them whose equilibrium structure has every distinct bond fitted, bonds to hydrogen included, with corrections from MP2 or better, and whose constants are all free to read. The fits use the final settings, are scored once, and give means and intervals but no verdict; they are never averaged with the 19. If one fails to run, it is reported and not replaced. Methacrylonitrile has a nearly linear C–C–N angle (178°), which no predicate of the matched prior can hold, so it is missing from that comparison alone (S5).

It holds cyclopentadiene, cyclopropenone, methacrylonitrile, peroxyformic acid, propadienylidene and pyruvic acid. Their references are less certain than those of the 19 (S2 has a table), so means are also given without cyclopropenone and propadienylidene, whose stated uncertainty is 1 mÅ or more.
Peroxyformic acid has an O–O bond, for which the class offset is known to make matters worse (Table 3); we expect it to fail at HF.

### 3.7 Methods compared

All fits use the constants of Eq. (6), and all fits within a comparison the same data weights and bond targets.

*Separate predicates.* The predicates are the bonds and those angles listed with the reference structure, not every angle. The angle widths are 75° per ångström of σₓ, that is 1.5° and 0.525°; S1 gives the result with these halved and doubled, and a curve over σₓ from a quarter to four times its value for both kinds of fit (S5; added after the HF results, without a verdict). The angles are centred on the theory minimum. Besides the fit as run there are three versions:

- *Held in symmetry.* As run, the fit ties equivalent bonds and angles together but may leave the plane of a planar molecule. Angle predicates of one degree resist puckering only weakly, so errors in the constants can be absorbed that way. No analyst would accept such a structure, so the version held in symmetry is the main one.
- *Class widths.* Whoever takes offsets from a reference pool can take the scatter around them as well. Each bond gets the error left for its kind in Table 3, and the angles the rms error of the pool's theory minima, 1.48° (HF) or 0.49° (B3LYP). More than half of the squared HF error comes from ammonia; a repeat uses 0.98° and 0.48°, the values without it. This uses only what the offsets use. Bonds without an offset keep σₓ.
- *MP2's angles.* With MP2 targets the analyst has the angles of the MP2 minimum as well.

The hybrid differs from separate predicates in more than correlation: in the angles' centres, in the angles' widths, and in narrower widths for stiff bonds and for sets of equivalent ones (Sec. 2.4).

*Matched diagonal prior, question 2(b).* It removes these differences as far as separate predicates can: a predicate on every distinct bond and valence angle, centred on the shifted minimum, with the surface's own standard deviations scaled so that their rms values agree (S5).
The two priors still have much in common: over six test molecules at HF ⟨pending: all molecules⟩ the rms correlation is 0.06 between two bonds, 0.12 between a bond and an angle and 0.30 between two angles for the hybrid, and 0.03, 0.08 and 0.29 for the matched prior, because ring angles depend on one another. 2(b) therefore tests only what correlation the Hessian adds.
With class offsets σₓ is about twice the errors left in the reference pool, so both priors are also compared at the size of those errors (10.4 and 3.8 mÅ), where a prior matters more. For MP2 targets there is no such pool.

*A quadratic surface.* Only the fits with Eq. (7) minimise Eq. (1) on the real surface. With other data weights, corrections or centres the surface is replaced by its quadratic expansion at the hybrid's answer, which needs no new quantum calculation. ⟨pending: how closely the expansion follows the real surface, for the two molecules that move most⟩ S5 defines every fit and repeat. Table 8 also shows, without a verdict, predicates with each constant weighted on its own, without the 0.1% floor and the correlation between isotopologues. That is closer to common practice, where the weights of the constants are often found by iteration [Dindic2021; Koziol2023].

### 3.8 Sparse data

Each test molecule except benzene (for C₆H₆ the source prints one constant, and the program needs three) is also fitted to two smaller sets.
The *single substitution* set is the parent with every species that carries exactly one substituted heavy atom and no deuterium, 3 to 7
species in all. The *parent* set is the parent alone. Both were fixed before these runs, but not blindly: a test on formaldehyde at HF had shown
larger errors for the hybrid than for separate predicates (S6).
These comparisons became the main question of the paper on 31 December 2026, after the HF results with the full data had been read and before any of these runs had started. No rule changed with it.

Under Eq. (7) a singly substituted species is little more than a repeat of the parent. With shared-error weights the added species count, so the results with these weights are shown first.

*Published corrections.* An analyst with coupled-cluster corrections can trust the constants far more than we do. For the 12 test molecules whose sources print CCSD(T) corrections for every species we repeat the fits with those,
an error of 0.01% common to all species and 0.001% independent (0.005% with deuterium). This shows how the priors behave under tight constants, not what an analyst would do, who would then also have the CCSD(T) geometry and Hessian and so a better prior. Most of these references were fitted with the same corrections, so the sparse sets are the test.
A reference can judge such a fit only if the constants agree with it. We therefore fit the constants alone, with all species, and see how far the bonds move from the reference: at most 0.3 mÅ, except 0.7 mÅ for triazole ⟨pending: final values⟩. Averages are given for all and without molecules above 0.5 mÅ (S2, S5).

### 3.9 Scores and rules

The bond error of a molecule is the rms difference from the reference over its symmetry-distinct bonds, and the angle error the same over the angles
listed with the reference. A group's error is the mean over its molecules. Full-data averages are over at
most 18 molecules for both kinds of target: sulfur dioxide is left out because its only bond has no class offset. Sparse-data averages also leave out benzene, so 17.

*Table 4. Which comparison answers which question. Each is run at both levels of theory, and answers are given per level.*

| question | the hybrid against | data | can it be decided? | result |
|---|---|---|---|---|
| 1 | separate predicates | single substitution, class offsets | yes, by the rule below | Table 6 |
| 1 | separate predicates | single substitution, MP2 targets; parent alone; published corrections | no, difference and interval | Tables 6, 7 |
| 2(a) | separate predicates | full; class offsets, and MP2 targets | yes, by the rule below | Table 8 |
| 2(b) | matched diagonal prior, at the hybrid's widths; with class offsets also at the size of the errors | full; class offsets, and MP2 targets | no, difference and interval | Table 8 |
| 3 | (no fit) errors of 21 other molecules | none | t and its interval, Sec. 3.10 | Table 10 |
| 4 | its own stated uncertainties | full | no, rms z by kind of bond | Table 11 |

*One rule for "more accurate".* Six comparisons can be decided (single substitution with class offsets, full data with class offsets, and full data with MP2 targets, at two levels). In each we take the mean paired difference in bond error with an interval, at each end the wider of the paired
t interval and a bootstrap over molecules, adjusted for six comparisons (99.2%). The hybrid is called more accurate only if this interval lies below zero

- with both data weightings, Eq. (7) and shared-error, and
- against every version of separate predicates: as run; held in symmetry; with class offsets, also with class widths; with MP2 targets, also with MP2's angles, as run and in symmetry.

It is called less accurate if all these intervals lie above zero. Otherwise the comparison is undecided; if the hybrid then loses to one version with both weightings, that version is named, because one better rival is reason enough to prefer it.

*The limit.* Every interval is printed. Two numbers are quoted: the largest difference, either way, that the adjusted interval allows in the *main version*, Eq. (7) with the predicates held in symmetry, and the largest that any version allows. Means in the abstract are those of the main version.

*What follows from each outcome*, fixed before the results. We take 1 mÅ as the smallest difference that matters here, because the published structures of one molecule differ by that much (0.6–1.3 mÅ for six test molecules, Sec. 5.3).

| outcome | advice, for inexpensive levels and constants trusted to about 0.1% |
|---|---|
| more accurate | use the hybrid fit |
| less accurate, or one version named as better | use separate predicates, in that version |
| undecided, no version allows more than 1 mÅ | the choice does not matter; separate predicates are simpler and need no special program |
| undecided, some version allows more than 1 mÅ | no advice; more molecules or better weights are needed |

Repeats that change one choice each (S5) stand beside the result without a verdict: no electronic term, A and B only, bond targets before the ring step, no most influential molecule, no disputed references (Sec. 5.3), and formaldehyde judged by its experimental structure. Angle errors are listed, but the rule is about bonds.
All other differences have 95% intervals.

The rules were fixed before any comparison from the final runs was read, and were changed after each of six rounds of review by an AI assistant; S6 has the versions, and the date on which results were first read. No outside spectroscopist has reviewed the work. An interval over molecules speaks about a population of similar molecules, but ours were chosen because data and references exist, and their scores shaped the program, so the stated coverage is not guaranteed.

*What to expect.* We simulated the comparisons with the constants and weights of this study, drawing true structures around the hybrid's own centre with errors of the size left in the pool (10.4 and 3.8 mÅ; 5 mÅ assumed for MP2 targets). The simulations use no score. The numbers here come from model Hessians or from the first six molecules ⟨pending: all molecules⟩.

- With sparse data: ⟨pending: the chance of a decision and the expected limit, for single substitution⟩
- With full data the rule will almost never decide: in at most 0.1% of simulated studies, whichever prior is the true one. The answer to 2(a) will therefore be a limit. In the main version it should lie near 1.3 mÅ at HF and 0.6 mÅ at B3LYP, or 20–35% of the predicates' error; the version that allows most, near 4 and 1 mÅ.
- If the inverse Hessian were the right covariance, the hybrid would beat predicates of one uniform width by 7–10%. Most of that comes from centres and widths, not from correlation. If instead the errors are independent with the sizes of Table 3, predicates with class widths are the best prior, but even then the hybrid would be named as worse in only about 16% (HF) and 28% (B3LYP) of studies.
- In 2(b) the expected difference is within 1% either way at the hybrid's widths, and within 3% at the size of the errors.

So "undecided" will not show that the priors are equally good, nor that the Hessian is wrong. It limits how much the choice can matter for molecules like these.

### 3.10 The correlations, measured directly

Question 3 needs no rotational data. The energy cost of geometry errors has been studied mode by
mode [Vuckovic2020; Vuckovic2022], and there the off-diagonal terms were found to matter little [Vuckovic2020], but not, to our knowledge, as a prior. We use the 23 molecules of the offsets pool that come from Ref.
[Piccardo2015] and appear in no fit of this paper. Each surface is shifted to targets from the offsets of the *other* molecules, and the errors are the differences between the shifted minimum and the
reference.

For each molecule we take as many bonds and angles as there are displacements that keep its symmetry: all distinct bonds, then the angles that add most to them. Let R be the matrix of their correlations according to the inverse Hessian, and W the diagonal matrix of the prior's widths. The errors are modelled as normal with covariance

  W R⁽ᵗ⁾ W,  (8)

where R⁽ᵗ⁾ is the matrix R raised to the power t and rescaled to ones on the diagonal. One number, t, then covers the three cases of Sec. 2.2: t = 0 means independent errors, t = 1 the correlations of the inverse Hessian, and t = 2 those of independent force errors, equal in units of the widths.

Two things the Hessian cannot know are left free. Widths differ between kinds of bond (Table 3), so W is multiplied by a factor for each of five
kinds of coordinate (bonds to H; other bonds among C, N and O; bonds to other elements; angles with an H end; other angles), as in scaled quantum-mechanical force fields. And a level may get all angles of one kind wrong in the same direction; the offsets remove such an error from the bonds, but nothing removes it from the angles, so each of the two kinds of angle has a common error of its own.
Factors, common errors and t are fitted by maximum likelihood, one t per level of theory. The 95% interval holds every t that a simulated likelihood-ratio test does not reject at 5%; the distribution of that ratio does not depend on the factors or the common errors.

Two errors in the pool were known to be extreme before this test was designed: ammonia's angle, which HF makes too flat by 9°, and the O–O bond of dioxirane. The main version leaves both molecules out, which leaves 21. S5 lists the repeats: with them, with other choices in the model, without uncertain references, and at PBE0/def2-TZVP.

*Table 5. What the test can tell apart: 1000 simulated studies for each truth, with model force fields for 21 molecules and 179 bonds and angles. ⟨pending: the calculated force fields⟩*

| if the truth is | estimated t: median (95% range) | its interval excludes 0 | excludes 1 | excludes 2 |
|---|---:|---:|---:|---:|
| independent errors, t = 0 | 0.0 (0.0–0.7) | – | 82% | 100% |
| the inverse Hessian, t = 1 | 1.1 (0.4–1.8) | 90% | – | 81% |
| independent forces, t = 2 | 2.1 (1.5–2.8) | 100% | 90% | – |
| independent bond errors that the angles follow (Sec. 2.2) | 1.7 (1.1–2.3) | 100% | 52% | 18% |

An interval that contains 1 is compatible with the prior's correlations; it supports them only if it also excludes 0. Even then it does not say where they come from, because errors of the bond targets that have nothing to do with the surface give t near 1.7 by themselves, and the test can seldom tell that case from t = 2.
Two things pull t down, towards 1 when the truth is 2: errors of the references, and widths that differ within one kind. In simulations with t = 2, reference errors of a third of a width leave 2 in the interval in 75% of studies instead of 95%, and widths that vary by 30% in 87%. The bonds alone say almost nothing about t, so the answer is mainly about bonds with angles and angles with each other.

### 3.11 Uncertainties and cost

*Uncertainties* are judged by z = (fitted − reference)/(reported standard deviation) for each distinct bond, pooled over molecules. The reference's own uncertainty is not included. Stated uncertainties that match the errors give an rms z near 1. We do not expect that: in earlier versions it was mostly near 0.5 (S6), so the stated uncertainties were about twice the errors. Table 11 gives it for all bonds and by kind of bond, because a width too large for one kind can hide one too small for another, each with the number of bonds and molecules and the 95% range a perfectly calibrated fit would show.
Only bonds to hydrogen (37 bonds) and those among C, N and O (42) are numerous enough for a conclusion.

*Times* are CPU times on one thread of one machine (Intel Xeon, 2.1 GHz; up to four jobs ran side by side) for the theory minimum, whose search starts near the answer (Sec. 3.1), the
corrections, the g tensors, the shift, any MP2 search and all three starts of the fit. The g tensors were timed on their own, with the B3LYP minimum they need added for the HF fits; every fit of the constants bears that cost. Separate predicates need the minimum, the corrections and a fit of their own that takes seconds, and we give their cost beside the hybrid's; the part due to the corrections is estimated from the time of one Hessian and the number needed, 2(3N − 6) + 1. The cheapest rivals are the improved bond lengths without any fit. As a marker of cost we also give frozen-core CCSD(T)/cc-pVTZ minima of nine small molecules (fluoroacetylene, formaldehyde, formyl fluoride, hydrazoic acid, isocyanic acid, ketene, sulfur dioxide, thioformaldehyde and water); their bonds are
themselves a few milliångström too long, and about 20 mÅ for S–O, so they do not show what CCSD(T) can reach.

## 4. Results

All fits come from one version of the program (commit 9a72b86). So far the fits with the full data are complete at both levels, and those with sparse data at HF.

### 4.1 Accuracy with sparse data

At HF the hybrid's mean bond error is below that of separate predicates as run with both sparse sets and both kinds of target, by 0.3 to 0.9 mÅ (Table 6). Every interval of these differences includes zero.

*Table 6. Mean bond errors (mÅ) with sparse data, over the same 17 molecules, weights of Eq. (7). The rows marked "each constant on its own" carry no verdict (Sec. 3.7).*

| method | HF: parent alone | HF: single substitution | B3LYP: parent alone | B3LYP: single substitution |
|---|---:|---:|---:|---:|
| theory minimum | 14.6 | 14.6 | ⟨pending⟩ | ⟨pending⟩ |
| **Class offsets** | | | | |
| targets alone, no fit | 8.7 | 8.7 | ⟨pending⟩ | ⟨pending⟩ |
| separate predicates, as run | 7.8 | 6.5 | ⟨pending⟩ | ⟨pending⟩ |
| separate predicates, each constant on its own | 7.8 | 6.9 | ⟨pending⟩ | ⟨pending⟩ |
| hybrid fit | 6.9 | 5.7 | ⟨pending⟩ | ⟨pending⟩ |
| **MP2 targets** | | | | |
| targets alone, no fit | 4.4 | 4.4 | ⟨pending⟩ | ⟨pending⟩ |
| separate predicates, as run | 4.5 | 4.3 | ⟨pending⟩ | ⟨pending⟩ |
| separate predicates, each constant on its own | 4.6 | 4.7 | ⟨pending⟩ | ⟨pending⟩ |
| hybrid fit | 4.2 | 3.7 | ⟨pending⟩ | ⟨pending⟩ |

*Single substitution with class offsets, HF.* This is the comparison that the rule can decide. The hybrid's mean error is 0.9 mÅ below that of separate predicates as run, with a 95% interval from 1.9 mÅ below to 0.2 mÅ above and an adjusted interval from 2.4 below to 0.6 above. The hybrid is closer to the reference for 11 of the 17 molecules.
It gains most on dimethyl ether (1.3 against 6.4 mÅ), aziridine (5.0 against 7.8 mÅ) and pyridine (1.6 against 4.4 mÅ). It loses most on thioformaldehyde (6.7 against 2.6 mÅ), where the targets are off by 33 mÅ.

*The other three cases, HF.* With the parent alone and class offsets the difference is again 0.9 mÅ (95% interval from 2.2 below to 0.3 above), and the hybrid is closer for 11 of the 17 molecules. With MP2 targets it is 0.6 mÅ with single substitution (1.7 below to 0.4 above) and 0.3 mÅ with the parent alone (1.6 below to 1.1 above), and the hybrid is closer for only 7 of the 17 in either case.
Its advantage with MP2 targets lies in the bonds to hydrogen, 1.5 against 2.4 mÅ with single substitution. For bonds between heavy atoms the two fits differ little there (4.4 against 4.5 mÅ), and with the parent alone the hybrid is the worse one (5.1 against 4.7 mÅ).

*What sparse data add to the targets, HF.* With single substitution the hybrid improves on its targets by 3.1 mÅ with class offsets (95% interval from 6.4 better to 0.2 worse) and by 0.7 mÅ with MP2 targets (1.5 better to 0.1 worse). With the parent alone the gains are 1.9 mÅ (5.3 better to 1.4 worse) and 0.1 mÅ (1.1 better to 0.8 worse).
For MP2 targets and one species we therefore see no gain from the data, with either fit. MP2's bonds to hydrogen are already within 0.8 mÅ of the references, and on average both fits make them worse.

⟨pending: Figure 2; B3LYP; shared-error weights; separate predicates held in symmetry, with class widths and with MP2's angles; Table 7, published corrections⟩

### 4.2 Accuracy with the full data

On average every fit improves on the minimum of its own level, whose mean bond error is 14.1 mÅ at HF and 7.3 mÅ at B3LYP (Table 8). The hybrid also improves on its own bond targets. With class offsets the gain is 4.5 mÅ at HF (95% interval 0.8 to 8.4 mÅ) and 1.3 mÅ at B3LYP (0.3 to 2.4 mÅ); with MP2 targets it is 1.6 mÅ at both levels (0.8 to 2.4 mÅ and 1.1 to 2.1 mÅ).

*Table 8. Mean bond and angle errors over the same 18 molecules, full data, weights of Eq. (7). The rows marked "each constant on its own" weight every constant separately, without the 0.1% floor and the correlation between isotopologues, and carry no verdict (Sec. 3.7).*

| method | HF: bonds, mÅ | HF: angles, ° | B3LYP: bonds, mÅ | B3LYP: angles, ° |
|---|---:|---:|---:|---:|
| theory minimum | 14.1 | 1.34 | 7.3 | 0.47 |
| **Class offsets** | | | | |
| targets alone, no fit | 8.3 | – | 2.9 | – |
| separate predicates, as run | 4.7 | 0.48 | 2.0 | 0.30 |
| separate predicates, each constant on its own | 5.4 | 0.55 | 2.2 | 0.27 |
| hybrid fit | 3.8 | 0.30 | 1.6 | 0.15 |
| **MP2 targets** | | | | |
| MP2/cc-pVTZ minimum, no fit | 4.2 | 0.23 | 4.2 | 0.23 |
| separate predicates, as run | 3.4 | 0.46 | 2.3 | 0.31 |
| separate predicates, each constant on its own | 4.0 | 0.52 | 2.3 | 0.28 |
| hybrid fit | 2.7 | 0.29 | 2.7 | 0.19 |

*Class offsets, HF.* The hybrid's mean bond error is 0.9 mÅ below that of separate predicates as run, with a 95% interval from 1.9 mÅ below to 0.1 mÅ above, and an adjusted interval from 2.4 below to 0.6 above. The hybrid is closer to the reference for 10 of the 18 molecules.
It gains most on formic acid (0.9 against 7.4 mÅ) and aziridine (1.1 against 4.9 mÅ). It loses most on hydrazoic acid (8.7 against 6.0 mÅ), whose N–N bonds have no offset, and on cyclopropanone (2.7 against 1.3 mÅ).
Neither fit repairs thiazole and thiophene, where the offsets themselves leave 16 and 14 mÅ: the hybrid ends at 13.1 and 12.3 mÅ, separate predicates at 14.8 and 13.0 mÅ.

*MP2 targets, HF.* The hybrid's mean error is 0.7 mÅ below that of separate predicates as run (95% interval from 1.6 below to 0.1 above, adjusted from 2.0 below to 0.5 above), and it is closer for 11 of the 18 molecules. Its largest errors are those of thiazole (6.9 mÅ), oxazole (5.5 mÅ) and 1,2,4-triazole (5.1 mÅ).

*Class offsets, B3LYP.* The hybrid's mean error is 0.5 mÅ below that of separate predicates as run. The 95% interval, from 0.9 to 0.1 mÅ below, leaves out zero; the adjusted interval, from 1.0 below to 0.1 above, does not. The hybrid is closer for 10 of the 18 molecules, and it gains more where it wins than it loses elsewhere.
Its largest gains are on aziridine (0.6 against 3.2 mÅ), thioformaldehyde (0.4 against 1.8 mÅ), formaldehyde (0.1 against 1.5 mÅ) and ketene (3.3 against 4.4 mÅ). Its largest loss is on maleic anhydride (1.7 against 1.2 mÅ).

*MP2 targets, B3LYP.* Here the order is reversed. The hybrid's mean error is 0.4 mÅ above that of separate predicates as run (95% interval from 0.2 below to 1.0 above, adjusted from 0.5 below to 1.2 above), and it is closer for only 6 of the 18 molecules.
It loses most on thiazole (7.2 against 4.7 mÅ), thiophene (5.9 against 3.7 mÅ) and maleic anhydride (2.7 against 0.8 mÅ). On the first two the MP2 minimum itself is off by 7.4 and 6.3 mÅ, and the hybrid barely improves on it. At HF the hybrid's mean error is lower with MP2 targets than with class offsets (2.7 against 3.8 mÅ); at B3LYP it is higher (2.7 against 1.6 mÅ, 95% interval of the difference 0.3 to 1.8 mÅ).

All four adjusted intervals include zero, so none of these comparisons is decided, as expected (Sec. 3.9). The limit on the difference is quoted for the main version, with the predicates held in symmetry.

⟨pending: Figure 3, the bond error of each molecule; the versions of separate predicates held in symmetry, with class widths and with MP2's angles; shared-error weights; the matched diagonal prior of question 2(b); the repeats; Table 9, the blind test⟩

### 4.3 Do the errors follow the inverse Hessian?

The values in the next two paragraphs come from Hessians stored during development, for 18 molecules at HF and 19 at B3LYP ⟨pending: final values⟩.

*Overall, roughly.* With λ from Eq. (5) the ratio of the prior's rms angle width to its rms bond width is 0.14° per mÅ at both levels. In the 21 pool molecules of Sec. 3.10 the rms bond error after class offsets is 7.1 mÅ at HF and 2.9 mÅ at B3LYP, and the rms angle
error of the theory minimum 1.0° and 0.48°, which gives 0.14° and 0.17° per mÅ (with ammonia and dioxirane 0.17° at both levels). The surface divides its doubt between
bonds and angles much as the real errors do.

*Among kinds of bond, not.* The prior gives all kinds of bond nearly the same width, while their errors differ fivefold. At HF its rms widths for individual bonds run only from 19 mÅ (bonds among C, N and O) over 20 mÅ (to hydrogen) and 22 mÅ (to F and Cl) to 25 mÅ (C–S); at B3LYP from 6.7 to 8.2 mÅ. The targets are off by 3.8 mÅ for bonds to hydrogen and by 20.9 mÅ for C–S at HF (Table 3). An energy
surface knows how soft a bond is, not how well a level of theory describes it or how well an offset repairs it.

*Correlations.* ⟨pending: Table 10, the fitted t at each level with its interval⟩

### 4.4 What the prior and the constants each decide

The share of the structure that the constants fix is tr[(G + λH)⁺G]/k, where G = JᵀΣ⁻¹J is the information in the constants and J the derivative of B along the k displacements that keep the symmetry.
With Eq. (7) and single substitution at B3LYP that share is about 0.33, against 0.31 for the parent alone; with shared-error weights it is 0.51 ⟨pending: all molecules, and the hybrid against its quadratic expansion⟩.

### 4.5 Uncertainties

At both levels the errors of the hybrid are on the whole smaller than its stated standard deviations: about half as large with class offsets, and 0.4 (HF) and 0.8 (B3LYP) times as large with MP2 targets (Table 11). For bonds among C, N and O with MP2 targets at B3LYP the two agree.
The stated uncertainties are too small for C–S with class offsets at both levels and for N–N with MP2 targets at B3LYP, but these rest on four and three bonds.

*Table 11. Rms of error over stated standard deviation for the distinct bonds of 18 molecules; 1 means that the uncertainties match the errors. ⟨pending: the range a calibrated fit would show⟩*

| bonds | number (molecules) | HF, class offsets | HF, MP2 targets | B3LYP, class offsets | B3LYP, MP2 targets |
|---|---:|---:|---:|---:|---:|
| all | 86 (18) | 0.58 | 0.38 | 0.49 | 0.81 |
| to hydrogen | 37 (18) | 0.32 | 0.33 | 0.24 | 0.33 |
| C–C, C–N, C–O | 42 (16) | 0.62 | 0.40 | 0.51 | 0.98 |
| C–S | 4 (3) | 1.24 | 0.37 | 1.12 | 0.78 |
| N–N | 3 (2) | 0.95 | 0.61 | 0.96 | 1.83 |

### 4.6 Cost

At HF the hybrid fit takes a median of 11 minutes with class offsets and 24 minutes with MP2 targets, half of it for the MP2 search (Table 12). At B3LYP it takes 1.6 and 1.7 hours, and 7.3 hours for benzene, the longest with class offsets. The nine CCSD(T)/cc-pVTZ minima took a median of 12 minutes, for molecules of three to five atoms.

*Table 12. Median CPU time and mean bond error for the 18 molecules of Table 8. Every method below the first row also needs the theory minimum. The electronic term's g tensors are not included. ⟨pending: the cost of the corrections and of the g tensors, and the comparison with CCSD(T) on the same molecules⟩*

| method | HF: CPU time, s | HF: bond error, mÅ | B3LYP: CPU time, s | B3LYP: bond error, mÅ |
|---|---:|---:|---:|---:|
| theory minimum | 40 | 14.1 | 208 | 7.3 |
| separate predicates, class offsets: the fit alone, without the corrections | 3 | 4.7 | 2 | 2.0 |
| hybrid fit, class offsets | 668 | 3.8 | 5740 | 1.6 |
| MP2/cc-pVTZ search alone | 725 | 4.2 | 490 | 4.2 |
| hybrid fit, MP2 targets | 1429 | 2.7 | 6256 | 2.7 |

## 5. Discussion

### 5.1 What the prior contributes

With the weights of Eq. (7) the prior takes part in every fit here, so these comparisons do not
show how either prior would behave in an analysis that trusts high-level corrections to a few parts in 10⁵. There the constants of a full
set of isotopologues fix the structure, and the prior hardly matters. ⟨pending: the rest of this section, from Secs. 4.1–4.4⟩

### 5.2 When to use it

⟨pending: from Secs. 4.1 and 4.6⟩

### 5.3 Limits

*The corrections are the weakest physical input.* They come from HF or B3LYP cubic force fields with a small basis, and the 15%
uncertainty assigned to them is an assumption.

*The offsets are coarse.* A class ignores bond order. Some classes rest on
few bonds: C–N on three (HCN, HNC and pyrrole), O–O on two or three. Hydrazoic acid, 1,2,4-triazole and sulfur dioxide have bonds without any offset.

*Some references are less certain than printed.* For six test molecules the source prints two structures, obtained with corrections from two
methods, that differ by more than 0.5 mÅ in some bond: aziridine (1.27 mÅ), formic acid (1.10), dimethyl ether (1.00), maleic anhydride (0.80),
thioformaldehyde (0.66) and acrolein (0.60). For formaldehyde our reference differs by 0.3 mÅ in the C–H bond from an experimental structure (a 2006 thesis quoted in [Morgan2018]) that agrees better with the constants. It was chosen before that was known, so it stays, and the other is a repeat. For furan and oxazole we use the structures revised after the rotation of the principal axes had been treated
[Demaison2011Heterocycles; Esselman2026; Mehalko2026].

*The set is small and mostly rigid.* It holds closed-shell molecules of up to twelve atoms, with first- and second-row elements, and the
methyl torsions of dimethyl ether are treated like any other vibration. Nothing here speaks to open-shell, metal-containing or floppy
molecules. Each molecule is treated in one known conformer; the choice between conformers is not tested.

*Two levels of theory.* The conclusions hold for HF/6-31G and B3LYP/6-31G(d). With a triple-zeta basis only question 3 is asked, not 1, 2 or 4. A double-hybrid functional gives better geometries and force fields. Its minimum costs about as much as the MP2 step used
here, its Hessian and cubic constants far more. Whether an energy prior still helps there is open.

*One correlated prior is tested.* Independent errors of the forces would make the covariance H⁺FH⁺ and not H⁺ (Sec. 2.2). We measure which is closer to the errors (Sec. 4.3), but no fit uses the first as its prior: the comparisons were fixed before the results, and this one would have been chosen after some of them. It is left for later work.

## 6. Conclusions

⟨pending: from the results at both levels⟩

## Data and code availability

The program, the benchmark scripts, the configurations and every raw result file (one per molecule, level and method, with its commit,
package versions and timings) are at ⟨pending: repository address and archive DOI⟩. Each fit also stores its constants, weights, gradient and Hessian, so
that the least-squares comparisons can be repeated without a quantum-chemistry program. The fits come from commit 9a72b86 and
the analysis from commit ⟨pending⟩. The exact step and the electronic term are settings of the benchmark script; the program's default uses neither. 

## Use of AI tools

Program development, the benchmark scripts, the literature search, the reviews mentioned in Sec. 3.9 and drafts of this text were
produced with the help of an AI assistant (Claude, Anthropic). ⟨pending: model versions, period of use and the author's statement of responsibility⟩

## Conflicts of interest

None. ⟨pending: to be confirmed by the author⟩

## Supporting information

S1, results for every molecule, method and level, bond targets, and the widths and correlations of each prior. S2, references, constants, corrections and the electronic term. S3, the offsets and the reference pool. S4, settings, limits and commands. S5, the definition of every further fit and repeat, and the simulations. S6, how the test molecules shaped the program, and every version of the rules.

## References

The keys in square brackets refer to `references.bib`.
