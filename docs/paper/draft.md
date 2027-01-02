# Quantum refinement of equilibrium structures from sparse rotational data through a joint objective

Nathan Ward

Independent researcher

*Working draft of 2 January 2027. The results with the full data are in, and those with sparse data at HF. Everything that waits for calculations or for the author is marked ⟨pending⟩.*

## Abstract

The rotational constants of a few isotopologues often do not fix the equilibrium structure of a molecule. We apply quantum refinement, known from crystallography, to this case: one joint objective holds the misfit of the constants, corrected for vibration, and the energy surface of one HF/6-31G or B3LYP/6-31G(d) calculation, whose minimum has first been moved to better bond lengths.

We compare this *hybrid fit* with *separate predicates*: computed bond lengths and angles added as observations with assigned uncertainties. With sparse data (17 molecules at HF, the parent species alone or with singly substituted ones) the mean bond errors are 3.7 to 6.9 milliångström (mÅ) for the hybrid fit and 4.4 to 7.9 mÅ for separate predicates, against 14.6 mÅ for the HF minimum. With the full data (18 molecules, both levels) the hybrid's error is between 0.9 mÅ lower and 0.6 mÅ higher. Adjusted for the number of comparisons, every interval of these differences includes zero; the hybrid may still be up to 2.8 mÅ better at HF or 1.4 mÅ worse at B3LYP.

Other predicates do as well or better. With widths that follow the error of each kind of bond the hybrid's lead falls to 0.3 mÅ or less, or reverses. With MP2's bonds and angles, separate predicates have sparse-data errors 1.3 to 1.5 mÅ lower than the hybrid, which takes only bond lengths from MP2. Holding parameters exactly at computed values gives the largest errors. ⟨pending: sparse data at B3LYP; correlations of the errors; the blind test⟩

Theory influences every structure, because no constant is trusted to better than 0.1% in the main fits, and the scores of the test molecules were known during development.

## 1. Introduction

Rotational spectroscopy measures the moments of inertia of a molecule to seven or more digits. Two other things limit the
structure they give. The measured constants belong to the vibrational ground state and must be corrected to equilibrium.
And a molecule has more structural parameters than one species has constants, so several isotopologues are needed. The
semi-experimental method [Pulay1978; Demaison2011; DemaisonVogt2020; Piccardo2015; Penocchio2015] answers the first point with
computed vibration–rotation corrections and the second with isotopic substitution. With good corrections and a full set of
isotopologues it reaches a precision of a few tenths of a milliångström (mÅ) [Zdanovskaia2025].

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
The inverse Hessian is thus a hypothesis with two halves, widths and correlations. Section 4.3 judges the widths from known errors, and Sec. 3.10 measures the correlations.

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
They are now about twice the errors of the bond targets (Table 1). With MP2 targets the same widths are inherited, although those centres do not depend on the fit level and are probably good to about 5 mÅ.
At HF the prior is then about four times too wide, so that comparison says little about MP2 bond lengths with the tight widths an analyst would give them. Recent mixed-estimation fits give predicates from better calculations 2 mÅ and 0.2–0.3° [Dindic2021; Dindic2022; Koziol2023].

## 3. Methods

### 3.1 Electronic structure

The fit levels are RHF/6-31G and B3LYP/6-31G(d), with analytic gradients and Hessians from PySCF [Sun2020PySCF]. They were chosen as inexpensive levels with large errors, not as recommended levels for structures. Each fit starts from the level's own minimum, whose search was itself started near the answer: at the reference structure with random shifts of 0.03 Å. B3LYP is the variant with the VWN-RPA correlation functional, and d functions are spherical. S4 gives the grid, the convergence limits, the finite-difference steps and the rule that decides which atoms are bonded.

### 3.2 Equilibrium constants

Only constants determined in the original studies are used. The equilibrium constants are

  Bₑ = B₀ + ½ Σᵥ αᵥ + ΔB_el + ΔB_BO,  (6)

with B₀ the measured ground-state constant.

*Vibration.* The vibration–rotation constants αᵥ, one for each normal mode v, come from second-order vibrational perturbation theory at the fit level: the harmonic and Coriolis parts from the Hessian, the anharmonic part from cubic force constants, obtained by central differences of analytic Hessians along the 3N−6 normal coordinates. They are computed once, at the level's own unshifted minimum, so that the same corrections serve every method and both kinds of target. A turn of the principal axes between that minimum and the true structure is not corrected for unless it exchanges two of them (largest for furan at HF, S2). ⟨pending: the change when the corrections are computed at the shifted minimum, S2⟩ B3LYP corrections are established in semi-experimental work, with larger basis sets [Piccardo2015]; Hartree–Fock cubic constants have a longer history [Pulay1978] but are not used for accurate structures today. S2 compares both with published corrections.

*Electrons.* The electrons do not follow the nuclei perfectly, so each constant is also corrected by ΔB_el = −(m_e/m_p) g B, where g is the corresponding diagonal element of the molecular g tensor, computed at B3LYP/6-31G(d) for every species. The term is below 0.04%, except for three A constants (at most 0.30%, for thioformaldehyde). It gets no uncertainty of its own, because measured g tensors change it by at most 0.01% for the test molecules checked (S2). At least 18 of the 19 test references include it.

ΔB_BO is a placeholder for the breakdown of the Born–Oppenheimer approximation [Watson1980], with an uncertainty at least as large as its value; it changes bond lengths by at most 0.04 mÅ. Three effects of less than 0.01% are left out (S2).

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

The floor treats the errors of the corrections as independent, but an error of the force field shifts the constants of all isotopologues by nearly the same fraction. Independent errors of that size blur the small differences between isotopologues, which carry the structural information. We kept Eq. (7) because it was in use when the comparison was fixed, and add *shared-error weights*: an error of 0.1% common to all species along each principal axis of the parent, and an independent error of 0.01%, or 0.03% for a species with deuterium. These values come from published corrections of H₂CS alone [Muller2019] and have not been adjusted since (S2). S6 lists other weights tried during development, some of which roughly halved the hybrid's error at B3LYP, and why they are not used here.

Both weightings count three constants per species. For the 16 planar test molecules that is one too many, because the errors of a force field nearly keep I_c = I_a + I_b; a repeat uses A and B only.

### 3.4 Bond targets

*Class offsets.* A class is a pair of elements, so C–C and C=C share one offset: the mean theory-minus-reference error of the bonds of that class in the *reference pool*, 36 (B3LYP) or 34 (HF) other molecules with equilibrium or semi-experimental equilibrium structures, 24 of them from Ref. [Piccardo2015]. A bond counts only if its stated uncertainty is at most 0.5 mÅ. Classes without a reference (N–N, N–O, S–O) get no offset. S3 lists the offsets and every contributing bond, S1 every target.

The theory lengths less their offsets seldom close a ring at the theory's angles, so a least-squares step reconciles the two, with weights of 0.02 Å per degree. In thiophene and thiazole at HF it moves the C–S bonds by about 14 mÅ and the bond opposite by 20 mÅ; in the other molecules every target moves by at most 5 mÅ (S1, S5), and the mean error hardly changes (Table 1). The fits are repeated with the targets before it.

*MP2 targets.* The targets are the bond lengths of the molecule's own frozen-core MP2/cc-pVTZ minimum. They need no reference molecules, although σₓ still rests on some.

For either kind, the τ_b are found by Newton iteration on the real surface, equal for symmetry-equivalent bonds, and accepted if every bond is within 0.1 mÅ of its target (S4). If this or the MP2 search fails, the molecule is listed and excluded from every table at that level.

*How good the targets are* (Tables 1 and 2). The offsets work for bonds to hydrogen, fluorine and chlorine. Among C, N and O they help at B3LYP but barely at HF, where the error varies strongly within a class (S5). For C–S the error left is as large as σₓ, mostly because C=S and C–S share an offset, and for O–O the offset makes matters worse. MP2 targets are on average better than class offsets at HF and worse at B3LYP. MP2/cc-pVTZ makes the C=O bonds of our references 5–7 mÅ too long, and the S–O bonds of sulfur dioxide 29 mÅ, partly because cc-pVTZ lacks the tight d functions sulfur needs [Martin1998; Martin1999SO3].

*Table 1. Errors of bond lengths before any fit, against the prior width (mÅ). Pool rows are rms values over 94 (HF) or 97 (B3LYP) bonds;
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

*Table 2. RMS errors by kind of bond in the reference pool (mÅ), before and after offsets from the other molecules. A bond without
another molecule in its class is left out. The "after" columns are the class widths of Table 3.*

| bonds | HF: n | before | after | B3LYP: n | before | after |
|---|---:|---:|---:|---:|---:|---:|
| to hydrogen | 49 | 11.4 | 3.8 | 50 | 7.3 | 1.9 |
| C–C, C–N, C–O | 29 | 12.5 | 10.6 | 29 | 5.9 | 3.6 |
| C–F, C–Cl | 9 | 54.5 | 7.1 | 9 | 19.6 | 5.8 |
| C–S | 5 | 80.9 | 20.9 | 6 | 22.4 | 7.9 |
| O–O | 2 | 21.2 | 42.3 | 3 | 6.8 | 8.0 |

### 3.5 Minimisation and uncertainties

Equation (1) is minimised by damped Gauss–Newton steps with the gradient and Hessian of E′ added to the normal equations, moving only along displacements that keep the point group. The Hessian is recomputed at the answer and the fit is converged again. Three starts are used, the theory minimum and two copies displaced at random by 0.03 Å within the point group. S4 gives the rule that chooses among them, the step control (not the program's default) and the convergence limits.

The reported standard deviations are those of the Gaussian approximation to the posterior at the answer, over the symmetry-allowed internal directions, and are not rescaled by the residuals. The data's part of the second derivative of Φ is the Gauss–Newton one, except along a soft direction where the exact one would change the whole curvature by more than half (S4).

### 3.6 Test molecules

Nineteen test molecules carry the conclusions (Chart 1; S2 lists every reference, its source and every constant fitted). None contributes to the offsets. All are planar except aziridine, cyclopropanone and dimethyl ether, and dimethyl ether is the only one with large-amplitude motion. Four more molecules, which are also in the reference pool (water, ozone, vinyl fluoride and chlorofluoromethane), are reported apart in S1 and never averaged with these.

*Chart 1. The 19 test molecules, drawn from their reference structures to one scale, the eleven rings first. Corners without a letter are carbon atoms, and hydrogen is grey. Aziridine, cyclopropanone and dimethyl ether are not planar and are seen at an angle: wedges point towards the reader, hashed bonds away. Where two arrangements of double bonds are equivalent or nearly so, one is shown.*

*What was known when.* The test molecules are not unseen. No parameter was fitted to them, but their scores were in view when the bond classes, the data weights, the default targets and the meaning of σₓ were settled, and all 19 were used to accept the final offsets. The data sets of Sec. 3.8 and the rules of Sec. 3.9 were fixed before any comparison from the final runs was read, but not blindly: earlier versions of the main comparison had been read on many of the molecules, and when the first rule was written a test with sparse data on formaldehyde at HF had already shown larger errors for the hybrid than for separate predicates. The rules were changed after each of six rounds of review by an AI assistant; the rule for "more accurate" has not changed since (S6 lists two later changes of Table 4). Sparse data became the main question on 31 December 2026, after the HF results with the full data had been read and before any final run with sparse data had started. No outside spectroscopist has reviewed the work. An interval over molecules speaks about a population of similar molecules, but ours were chosen because data and references exist, and their scores shaped the program, so the stated coverage of the intervals is not guaranteed. S6 gives the earlier results, every version of the rules, and the dates.

*The references* are semi-experimental structures from the literature, most of them determined from the same published constants that we fit. The comparison therefore tests how much of a dedicated high-level analysis is recovered with an inexpensive force field, a prior and generic weights, from all of these constants or from a few. A reference that itself rests on predicates would favour that method. We found no sign of this for 16 of the 19; for formic acid, maleic anhydride and dimethyl ether we could read only the abstracts (S2), and the repeat without disputed references (Sec. 3.9) leaves these three out too.

*The blind test* uses six molecules that this project had never named: cyclopentadiene, cyclopropenone, methacrylonitrile, peroxyformic acid, propadienylidene and pyruvic acid. The list was fixed and recorded before any calculation on it, by stated criteria (S2). The fits use the final settings, are scored once, give means and intervals but no verdict, and are never averaged with the 19. A molecule that fails to run is reported and not replaced. Means are also given without cyclopropenone and propadienylidene, whose references have a stated uncertainty of 1 mÅ or more. We expect peroxyformic acid to fail at HF, because of its O–O bond (Table 2).

### 3.7 Methods compared

Table 3 lists the fits. All use the constants of Eq. (6), and all fits within a comparison the same data weights and bond targets. Table 4 shows which question each answers, and S5 defines every further fit and repeat.

*Table 3. The main fits. Targets are the improved bond lengths of Sec. 3.4 (from class offsets or MP2, run separately); separate predicates and held parameters take a bond without one from the theory minimum. The shifted minimum is that of E′.*

| name | bonds centred on | angles centred on | widths |
|---|---|---|---|
| hybrid fit | targets | the shifted minimum | from H, Eq. (5) |
| separate predicates, as run | targets | theory minimum | σₓ for every bond; 1.5° (HF), 0.525° (B3LYP) |
| **the same, held in symmetry** (main version) | targets | theory minimum | the same |
| the same, class widths (class offsets only) | targets | theory minimum | the error left for each kind of bond (Table 2), σₓ without an offset; 1.48° (HF), 0.49° (B3LYP) |
| the same, MP2's angles (MP2 targets only), as run and in symmetry | targets | MP2 minimum | as in the version as run; in a further fit 3 mÅ and 0.3° (S5) |
| matched diagonal prior | targets | the shifted minimum | nearly the hybrid's |
| fits with held parameters | with hydrogen: held at the targets; others: no prior | with hydrogen, or all: held at the theory minimum; others: no prior | none; the constants alone give what is not held |
| targets alone | targets | – | no fit; shows what the data add |
| no prior | – | – | shows what the prior adds; only for molecules whose constants determine every bond to better than 0.1 Å |

*Separate predicates.* The predicates are the bonds and those angles listed with the reference structure, not every angle. The angle widths are 75° per ångström of σₓ. Without a verdict, S1 gives the result with these halved and doubled, and S5 a curve over σₓ from a quarter to four times its value for both kinds of fit, added after the HF results.

- *Held in symmetry.* As run, the fit ties equivalent bonds and angles together but may leave the plane of a planar molecule and so absorb errors in the constants, because angle predicates of one degree resist puckering only weakly. No analyst would accept such a structure, so the version held in symmetry is the main one.
- *Class widths.* Whoever takes offsets from a reference pool can take the scatter around them as well. The angle widths are the rms errors of the pool's theory minima; a repeat leaves out ammonia, which has a large part in them (S5).

*Matched diagonal prior, question 2(b).* The hybrid differs from separate predicates in more than correlation: in the angles' centres and widths, and in narrower widths for stiff bonds and for sets of equivalent ones (Sec. 2.4). The matched prior removes these as far as separate predicates can: one on every distinct bond and valence angle, with the surface's own standard deviations scaled so that their rms values agree. Because ring angles depend on one another, the two priors still have much in common (S5), and 2(b) tests only what correlation the Hessian adds. With class offsets both are also compared at the size of the errors left in the reference pool (10.4 and 3.8 mÅ), where a prior matters more.

*Fits with held parameters.* Holding some parameters at computed values is common practice [Piccardo2015], so two such fits are shown: *bonds and angles with hydrogen held at computed values*, those on which separate predicates are centred, and *all other angles held too*. They were added on 2 January 2027, after the results with the full data and the HF results with sparse data had been seen, and carry no verdict. They are made only for molecules whose constants then fix every bond to better than 0.1 Å, and the hybrid is averaged over the same ones. Because the angles of a ring or of a planar atom depend on one another, the two hold practically the same parameters in 12 of 18 molecules (S5).

*Weights and surface.* Tables 6 and 8 also show, without a verdict, predicates with each constant weighted on its own, without the 0.1% floor and the correlation between isotopologues. That is closer to common practice, where these weights are often found by iteration [Dindic2021; Koziol2023]. Only the fits with Eq. (7) minimise Eq. (1) on the real surface. With other data weights, corrections or centres the surface is replaced by its quadratic expansion at the hybrid's answer. ⟨pending: how closely the expansion follows the real surface, for the two molecules that move most⟩

### 3.8 Sparse data

Each test molecule except benzene (for C₆H₆ the source prints one constant, and the program needs three) is also fitted to two smaller sets. The *single substitution* set is the parent with every species that carries exactly one substituted heavy atom and no deuterium, 3 to 7 species in all. The *parent* set is the parent alone.

Under Eq. (7) a singly substituted species is little more than a repeat of the parent. With shared-error weights the added species count, so the results with these weights are shown first.

*Published corrections.* An analyst with coupled-cluster corrections can trust the constants far more than we do. For the 12 test molecules whose sources print CCSD(T) corrections for every species the fits are repeated with these and an error of 0.01% common to all species and 0.001% independent (0.005% with deuterium). This shows how the priors behave under tight constants, not what an analyst would do, who would then also have a better prior from CCSD(T). Most of these references were fitted with the same corrections, so the sparse sets are the test. Averages are given for all and without molecules whose bonds the constants alone move by more than 0.5 mÅ from the reference (S2, S5).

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

It is called less accurate if all these intervals lie above zero. Otherwise the comparison is undecided; if the hybrid then loses to one version (adjusted interval above zero) with both weightings, that version is named, because one better rival is reason enough to prefer it.

*The limit.* Every interval is printed. Two numbers are quoted: the largest difference, either way, that the adjusted interval allows in the *main version*, Eq. (7) with the predicates held in symmetry, and the largest that any version allows. Means in the abstract are those of the main version.

Repeats that change one choice each (S5) stand beside the result without a verdict: no electronic term, A and B only, bond targets before the ring step, no most influential molecule, no disputed references (Sec. 5.3), and formaldehyde judged by its experimental structure. Angle errors are listed, but the rule is about bonds.
All other differences have 95% intervals. We take 1 mÅ as the smallest difference that matters, because published structures of one molecule differ by that much (Sec. 5.3).

*What to expect.* Simulations made without any score say that with the full data the rule will almost never decide, so the answer to 2(a) will be a limit on the difference, in the main version near 1.3 mÅ at HF and 0.6 mÅ at B3LYP ⟨pending: all molecules⟩. "Undecided" will not show that the priors are equally good, nor that the Hessian is wrong. S5 has the simulations and the advice that follows from each outcome, which was fixed before the results.

### 3.10 The correlations, measured directly

Question 3 needs no rotational data. The energy cost of geometry errors has been studied mode by mode [Vuckovic2020; Vuckovic2022], where the off-diagonal terms were found to matter little [Vuckovic2020], but not, to our knowledge, as a prior. We use 21 molecules of the reference pool that come from Ref. [Piccardo2015] and appear in no fit of this paper; two more, ammonia and dioxirane, are left out of the main version because each was known to have one extreme error before this test was designed (S5 has the repeat with them, and others). One repeat is made at PBE0/def2-TZVP. Each surface is shifted to targets from the offsets of the *other* molecules, and the errors are the differences between the shifted minimum and the reference.

For each molecule we take as many bonds and angles as there are displacements that keep its symmetry. With R the matrix of their correlations according to the inverse Hessian, and W the diagonal matrix of the prior's widths, the errors are modelled as normal with covariance

  W R⁽ᵗ⁾ W,  (8)

where R⁽ᵗ⁾ is the matrix R raised to the power t and rescaled to ones on the diagonal. One number, t, then covers three cases: t = 0 means independent errors, t = 1 the correlations of the inverse Hessian, and t = 2 those of independent force errors (Sec. 2.2), equal in units of the widths. Two things the Hessian cannot know are left free: a factor on the widths for each of five kinds of coordinate, and a common error for each of two kinds of angle (S5). They and t are fitted by maximum likelihood, one t per level of theory. The 95% interval holds every t that a simulated likelihood-ratio test does not reject at 5%.

An interval that contains 1 is compatible with the prior's correlations; it supports them only if it also excludes 0. Even then it does not say where they come from, because independent errors of the bond targets that the angles follow (Sec. 2.2) give t near 1.7 by themselves. In simulations with model force fields ⟨pending: the calculated ones⟩ the interval leaves out a wrong one of the three cases in 81 to 100% of studies, but it can seldom tell those target errors from t = 2 (S5).

### 3.11 Uncertainties and cost

*Uncertainties* are judged by z = (fitted − reference)/(reported standard deviation) for each distinct bond, pooled over molecules. The reference's own uncertainty is not included. An rms z near 1 means that the stated uncertainties match the errors; in earlier versions it was mostly near 0.5 (S6), and we expect that again. Table 11 gives it for all bonds and by kind of bond, because a width too large for one kind can hide one too small for another. Only bonds to hydrogen (37 bonds) and those among C, N and O (42) are numerous enough for a conclusion.

*Times* are CPU times on one thread of an Intel Xeon at 2.1 GHz, with up to four jobs side by side, for the theory minimum, the corrections, the g tensors (timed on their own, S4), the shift, any MP2 search and all three starts of the fit. Separate predicates need the minimum, the corrections and a fit of their own that takes seconds; the part due to the corrections is estimated from the time of one Hessian and the number needed, 2(3N − 6) + 1. As a marker of cost we also give frozen-core CCSD(T)/cc-pVTZ minima of nine small molecules (formaldehyde, hydrazoic acid, ketene, sulfur dioxide, thioformaldehyde, water, and three that are in no fit: fluoroacetylene, formyl fluoride and isocyanic acid). Their bonds are themselves a few milliångström too long, and about 20 mÅ for S–O, so they do not show what CCSD(T) can reach.

## 4. Results

All fits come from one version of the program (commit 9a72b86). So far the fits with the full data are complete at both levels, and those with sparse data at HF. *Separate predicates* without an addition are the main version, held in symmetry. As run, free to leave the point group, their mean bond errors differ from these by at most 0.3 mÅ, and no adjusted interval changes side (S5). Differences are hybrid fit minus separate predicates, so a negative value favours the hybrid; adjusted intervals are the 99.2% ones of Sec. 3.9.

### 4.1 Accuracy with sparse data

*One molecule from start to finish.* Table 5 follows trans-formic acid, picked by rule: of the 17 molecules fitted at HF with single substitution and class offsets it has the median difference between the two fits. It is not a best case. The differences were known when the rule was written.

The parent's constants fix only two combinations of four bond lengths and three angles. Both fits share the offsets, which improve C–H and O–H, but turn C=O from 6.6 mÅ too long to 6.6 too short and C–O from 4.2 too long to 8.9 too short. With sparse data both move every bond towards the reference without reaching it. The hybrid is closer for C–H, C–O and O–H and worse for C=O (3.2 against 1.9 mÅ with single substitution). They differ by at most 2.0 mÅ, less than a fifth of the hybrid's standard deviations.

Neither repairs the C–O–H angle, 8.0° too wide at HF. With single substitution 6.9° (hybrid, twice its standard deviation) and 7.7° (separate predicates) remain; with the parent alone both are slightly worse than HF. With full data the bond errors are 0.9 mÅ (hybrid) and 7.4 mÅ (separate predicates; 0.9 without the predicate that allows this angle 1.5°), the hybrid's largest gain there, so it is a median case for sparse data only. A second published structure differs by 1.1 mÅ in C–O [Piccardo2015].

*Table 5. One molecule from measured constants to structure: trans-formic acid at HF/6-31G, with class offsets and the weights of Eq. (7). It is the median case of the main sparse comparison, picked by rule. (a) Rotational constants of the parent species in MHz: measured [Piccardo2015], the corrections of Eq. (6), and the value used, with the standard deviation it has in the fit. For A this is more than half of the vibrational correction, because 15% is taken of the summed magnitudes of its parts (Sec. 3.3), and these partly cancel: they sum to 399 MHz, their magnitudes to 1396 MHz. (b) Bond lengths and angles; the last column is the RMS error of the four bonds. Separate predicates are held in symmetry. In brackets: the hybrid's stated uncertainty, one standard deviation in units of the last digits, so 1.0863(214) means 1.0863 ± 0.0214 Å and 113.90(329) means 113.90 ± 3.29°. Those of the angles were computed afterwards from the saved arrays of each fit, with the formula that returns the stored ones of the bonds (the inverse of λH + JᵀΣ⁻¹J, with H the Hessian of the surface and J the derivatives of the constants). For separate predicates none are given. The reference is the semi-experimental structure of [Demaison2007FormicAcid], as quoted in [Piccardo2015].*

(a) Constants of the parent species, MHz

| | measured, B₀ | vibration | electrons | Born–Oppenheimer | used, Bₑ | standard deviation in the fit |
|---|---:|---:|---:|---:|---:|---:|
| A | 77512.229 | +398.87 | +12.23 | −1.27 | 77922.06 | 223 |
| B | 12055.105 | +80.65 | +0.57 | −0.20 | 12136.13 | 23 |
| C | 10416.114 | +83.31 | +0.13 | −0.17 | 10499.38 | 19 |

(b) Structure

| structure | C–H, Å | C=O, Å | C–O, Å | O–H, Å | H–C=O, ° | O–C=O, ° | C–O–H, ° | bond error, mÅ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| reference | 1.0920 | 1.1980 | 1.3406 | 0.9662 | 125.04 | 124.83 | 106.97 | – |
| theory minimum | 1.0732 | 1.2046 | 1.3448 | 0.9553 | 124.94 | 124.44 | 114.93 | 11.5 |
| bond targets | 1.0837 | 1.1914 | 1.3317 | 0.9627 | – | – | – | 7.1 |
| **Parent alone (1 species)** |  |  |  |  |  |  |  |  |
| separate predicates | 1.0844 | 1.1964 | 1.3370 | 0.9632 | 124.93 | 124.58 | 114.96 | 4.5 |
| hybrid fit | 1.0857(230) | 1.1944(128) | 1.3385(136) | 0.9638(194) | 124.92(275) | 124.59(55) | 115.15(363) | 4.0 |
| **Single substitution (4 species)** |  |  |  |  |  |  |  |  |
| separate predicates | 1.0852 | 1.1961 | 1.3375 | 0.9629 | 125.01 | 124.60 | 114.71 | 4.2 |
| hybrid fit | 1.0863(214) | 1.1948(101) | 1.3392(106) | 0.9641(192) | 125.13(268) | 124.64(49) | 113.90(329) | 3.5 |
| **Full data (11 species)** |  |  |  |  |  |  |  |  |
| separate predicates | 1.0915 | 1.2081 | 1.3302 | 0.9629 | 125.04 | 124.87 | 108.38 | 7.4 |
| hybrid fit | 1.0917(27) | 1.1989(87) | 1.3401(88) | 0.9676(44) | 124.85(222) | 124.86(16) | 106.92(75) | 0.9 |

Species. Parent alone: HCOOH. Single substitution: HCOOH, H¹³COOH, HC¹⁸OOH (¹⁸O in the C=O group) and HCO¹⁸OH. Full data: these four and DCOOH, D¹³COOH, DC¹⁸OOH, DCO¹⁸OH, HCOOD, DCOOD and D¹³COOD.

With sparse data at HF the hybrid has a lower mean bond error than separate predicates in every case of Table 6, by 0.1 to 1.0 mÅ, but every 95% interval includes zero. Some other predicates do as well as the hybrid or better.

*Table 6. Mean bond errors (mÅ) with sparse data at HF, over the same 17 molecules. An asterisk marks a fit whose difference from the hybrid fit has a 95% interval without zero (the minimum and the targets were not tested). Only separate predicates and those with class widths, for single substitution, enter the rule of Sec. 3.9. With shared-error weights the parent alone gives nearly the same as with Eq. (7). A dash: not fitted with these weights, or, for held parameters, not possible for every molecule. ⟨pending: B3LYP⟩*

| method | parent alone, Eq. (7) | single substitution, shared-error weights | single substitution, Eq. (7) |
|---|---:|---:|---:|
| theory minimum | 14.6 | 14.6 | 14.6 |
| **Class offsets** | | | |
| targets alone, no fit | 8.7 | 8.7 | 8.7 |
| hybrid fit | 6.9 | 5.0 | 5.7 |
| **separate predicates** | 7.9 | 5.1 | 6.5 |
| the same, class widths | 6.6 | 4.0 | 5.8 |
| the same, each constant on its own | 7.9 | – | 6.8* |
| matched diagonal prior | 7.0 | 4.9 | 5.8 |
| hydrogen parameters held | – | 8.6 | 10.2 |
| all angles held too | – | 10.5 | 12.3* |
| **MP2 targets** | | | |
| targets alone, no fit | 4.4 | 4.4 | 4.4 |
| hybrid fit | 4.2 | 4.4 | 3.7 |
| **separate predicates** | 4.8 | 4.5 | 4.4 |
| the same, MP2's angles | 2.7* | 3.9 | 2.4* |
| the same, MP2's angles and narrow widths | 2.8* | 2.2 | 2.7* |
| the same, each constant on its own | 4.8 | – | 4.7 |
| matched diagonal prior | 4.3 | 4.1 | 3.9* |
| hydrogen parameters held | – | 7.9 | 9.9* |
| all angles held too | – | 10.1 | 12.5* |

*Single substitution with class offsets.* This is the comparison that the rule can decide. With Eq. (7) the difference is −0.9 mÅ (95% interval −1.9 to 0.1, adjusted −2.3 to 0.5), and the hybrid is closer to the reference for 12 of the 17 molecules. With shared-error weights it is −0.1 mÅ (−1.4 to 1.2).
Once the predicates have widths that follow the error of each kind of bond, the lead with Eq. (7) is 0.1 mÅ (−1.2 to 1.0), and with shared-error weights the predicates are ahead by 1.0 mÅ (−1.5 to 3.6). All adjusted intervals include zero, so the comparison is undecided. In the main version the adjusted interval allows the hybrid to be up to 2.3 mÅ better or 0.5 mÅ worse; over the versions computed so far, up to 4.7 mÅ worse.

With Eq. (7) the hybrid gains most on dimethyl ether (1.3 against 5.3 mÅ) and loses most on thioformaldehyde (6.7 against 2.6 mÅ), whose targets are off by 33 mÅ. It also loses on formaldehyde, as in the earlier test (Sec. 3.6).
With shared-error weights two molecules, furan and oxazole, set the means: they are 10 to 26 mÅ off in every one of these fits, because constants trusted this far carry the errors of their corrections into the structure (for furan see S2). Without them, a look taken afterwards, the hybrid has 2.2 mÅ and separate predicates 2.9 mÅ with either kind of width.

*MP2 targets.* With Eq. (7) the difference is −0.8 mÅ with single substitution (95% interval −1.8 to 0.3) and −0.6 mÅ with the parent alone (−1.9 to 0.7). The hybrid's lead comes from the bonds to hydrogen (1.5 against 2.7 mÅ with single substitution); between heavy atoms the two differ little (4.4 against 4.5 mÅ). It is closer for only 8 and 7 of the 17 molecules.

This order reverses when the predicates take MP2's angles as well as its bonds. They are then off by 2.4 mÅ against the hybrid's 3.7 mÅ with single substitution (difference 1.3 mÅ, 95% interval 0.5 to 2.0), and by 2.7 against 4.2 mÅ with the parent alone (1.5 mÅ, 0.7 to 2.4), where the hybrid is closer for only one of the 17 molecules. The narrow widths an analyst might give MP2 values do equally well.
With shared-error weights and single substitution the difference is 0.5 mÅ and its interval includes zero (−0.3 to 1.3). These comparisons carry no verdict (Table 4), but among fits with a prior on every bond and angle they are the clearest difference in the sparse results. The likely reason is the angles: MP2's are off by 0.2°, while the hybrid takes only bond lengths from MP2, and its angles, which come from the HF surface, end 0.8° (single substitution) and 1.1° (parent alone) off.

*Held parameters.* Values held exactly do worst. With single substitution and Eq. (7) the mean error is 10.2 mÅ with the hydrogen parameters held at the class-offset targets and HF's angles, and 12.3 mÅ with all angles held, against 5.7 mÅ for the hybrid; only the second difference has a 95% interval without zero (−11.1 to −2.2). A few molecules make these means (medians 7.1 and 7.7 mÅ, hybrid 4.3). With the parent alone the constants allow these fits for only 10 and 11 molecules, where they give 8.2 and 18.5 mÅ against 5.0 and 5.9 mÅ for the hybrid (medians 6.8 and 7.3 against 4.2 and 4.5). What is held wrong goes into what is left free; an analyst would hold better angles than HF's.

*What sparse data add to the targets.* With Eq. (7) and class offsets the hybrid improves on its targets by 3.1 mÅ with single substitution (95% interval −0.2 to 6.4) and by 1.9 mÅ with the parent alone (−1.4 to 5.3).
With MP2 targets the gain is 0.7 mÅ (−0.1 to 1.5) and 0.1 mÅ (−0.8 to 1.1), because both fits make MP2's bonds to hydrogen, good to 0.8 mÅ on average, worse. With MP2's angles too, the predicates gain 2.0 mÅ (1.4 to 2.5) and, from the parent alone, 1.6 mÅ (1.2 to 2.1), and they do so for each of the 17 molecules. Three constants can thus improve an MP2 structure, if the prior holds its angles. With shared-error weights and single substitution no gain over the MP2 targets is established for either, because furan and oxazole end 20 to 26 mÅ off.

*Sparse against full data.* Figure 2 adds the full data for the same 17 molecules. One would expect the choice of prior to matter most where the constants are fewest. With Eq. (7) the means do not show it: from the parent alone to the full data the difference stays at −1.0 mÅ with class offsets and goes from −0.6 to −0.8 mÅ with MP2 targets. With shared-error weights it shrinks as expected, from −0.9 and −0.5 mÅ to less than 0.1 mÅ. The 95% intervals of all four changes include zero.

*Figure 2. Mean bond error against the data set at HF, over the same 17 molecules at every point (no benzene, no sulfur dioxide). Squares: separate predicates, held in symmetry. Circles and triangles: the hybrid fit, with class offsets and with MP2 targets. Dashed: the targets alone, no fit. At every point the 95% interval of the difference between the two fits includes zero. ⟨pending: B3LYP⟩*

*What the constants fix.* The share of the structure that the constants fix is tr[(G + λH)⁺G]/k, where G = JᵀΣ⁻¹J is the information in the constants and J the derivative of B along the k displacements that keep the symmetry. With Eq. (7) and class offsets at HF it averages 0.31 for the parent alone, 0.38 with single substitution and 0.78 with the full data.
The prior thus decides most of the structure with either sparse set.
At B3LYP it is about 0.31, 0.33 ⟨pending: all molecules⟩ and 0.59. Shared-error weights raise it with single substitution to 0.70 at HF and about 0.51 at B3LYP ⟨pending: all molecules, and the hybrid against its quadratic expansion⟩, so the prior should count for less there.

⟨pending: B3LYP; the versions of separate predicates as run, with shared-error weights and with MP2's angles, which cannot turn "undecided" into a verdict; Table 7, published corrections⟩

### 4.2 Accuracy with the full data

On average every fit improves on the minimum of its own level, whose mean bond error is 14.1 mÅ at HF and 7.3 mÅ at B3LYP (Table 8). The hybrid also improves on its own bond targets. With Eq. (7) and class offsets the gain is 4.5 mÅ at HF (95% interval 0.8 to 8.4 mÅ) and 1.3 mÅ at B3LYP (0.3 to 2.3 mÅ); with MP2 targets it is 1.6 mÅ at both levels (0.8 to 2.4 mÅ and 1.1 to 2.1 mÅ).

*Table 8. Mean bond errors (mÅ) and angle errors (°) over the same 18 molecules, full data. Shared: shared-error weights. Asterisks as in Table 6. Only separate predicates, class widths and MP2's angles enter the rule.*

| method | HF: bonds, shared | HF: bonds, Eq. (7) | HF: angles, Eq. (7) | B3LYP: bonds, shared | B3LYP: bonds, Eq. (7) | B3LYP: angles, Eq. (7) |
|---|---:|---:|---:|---:|---:|---:|
| theory minimum | 14.1 | 14.1 | 1.34 | 7.3 | 7.3 | 0.47 |
| **Class offsets** | | | | | | |
| targets alone, no fit | 8.3 | 8.3 | – | 2.9 | 2.9 | – |
| hybrid fit | 1.8 | 3.8 | 0.30 | 1.0 | 1.6 | 0.15 |
| **separate predicates** | 1.7 | 4.8 | 0.45 | 1.0 | 1.9* | 0.24 |
| the same, class widths | 1.8 | 4.1 | 0.41 | 1.0 | 1.8 | 0.24 |
| the same, each constant on its own | – | 5.4* | 0.54 | – | 2.3* | 0.25 |
| matched diagonal prior | 1.9 | 3.9 | 0.31 | 1.0* | 1.8* | 0.18 |
| hydrogen parameters held | 9.6* | 13.1* | 1.21 | 3.3* | 4.6* | 0.45 |
| all angles held too | 12.7* | 13.6* | 1.34 | 4.0* | 5.7* | 0.47 |
| **MP2 targets** | | | | | | |
| targets alone, no fit | 4.2 | 4.2 | 0.23 | 4.2 | 4.2 | 0.23 |
| hybrid fit | 1.4 | 2.7 | 0.29 | 1.3 | 2.7 | 0.19 |
| **separate predicates** | 1.4 | 3.5 | 0.42 | 1.1 | 2.0* | 0.24 |
| the same, MP2's angles | 1.4 | 1.9* | 0.18 | 1.2 | 2.2* | 0.18 |
| the same, MP2's angles and narrow widths | 1.9 | 2.4 | 0.25 | 1.9* | 2.4* | 0.22 |
| the same, each constant on its own | – | 4.0* | 0.51 | – | 2.3 | 0.25 |
| matched diagonal prior | 1.4 | 2.9* | 0.30 | 1.4 | 2.6 | 0.19 |
| hydrogen parameters held | 8.5* | 11.5* | 1.21 | 3.2* | 4.5 | 0.45 |
| all angles held too | 12.5* | 13.7* | 1.34 | 3.9* | 5.0 | 0.47 |

With Eq. (7) the mean bond errors of the two fits again differ by less than 1 mÅ:

- class offsets, HF: −0.9 mÅ (95% interval −2.0 to 0.1, adjusted −2.4 to 0.5); the hybrid is closer for 11 of the 18 molecules;
- class offsets, B3LYP: −0.3 mÅ (−0.59 to −0.01, adjusted −0.7 to 0.1); closer for 10;
- MP2 targets, HF: −0.8 mÅ (−1.7 to 0.1, adjusted −2.0 to 0.4); closer for 10;
- MP2 targets, B3LYP: +0.6 mÅ (0.1 to 1.2, adjusted −0.1 to 1.4); closer for 5.

All four adjusted intervals include zero, so none of these comparisons is decided, as expected (Sec. 3.9). The largest differences they allow are 2.4 mÅ at HF and, at B3LYP, 0.7 mÅ with class offsets and 1.4 mÅ with MP2 targets; the simulations had led us to expect about 1.3 mÅ at HF and 0.6 mÅ at B3LYP.
A difference that would matter (1 mÅ, Sec. 3.9) is thus excluded in the main version only at B3LYP with class offsets.

*Other predicates.* With widths for each kind of bond the hybrid's lead is 0.3 mÅ at HF (−1.4 to 0.8) and 0.2 mÅ at B3LYP (−0.5 to 0.1). With MP2's angles separate predicates are ahead of the hybrid by 0.8 mÅ at HF (0.3 to 1.3, adjusted 0.1 to 1.6) and by 0.4 mÅ at B3LYP (0.1 to 0.7, adjusted −0.04 to 0.9).
With shared-error weights that advantage is gone (0.0 and 0.1 mÅ), and the adjusted interval excludes zero only at HF with Eq. (7), so the rule names no better version.

*The data weights matter more than the prior.* Shared-error weights lower the hybrid's mean error from 3.8 to 1.8 mÅ and from 2.7 to 1.4 mÅ at HF, and from 1.6 to 1.0 mÅ and from 2.7 to 1.3 mÅ at B3LYP; all four 95% intervals exclude zero. With these weights the constants fix most of each structure, and the fits with a prior lie close together: within 0.13 mÅ with class offsets and, narrow widths apart, within 0.4 mÅ with MP2 targets. The hybrid's values with these weights come from the quadratic expansion (Sec. 3.7).

*What the correlations add, question 2(b).* Against the matched diagonal prior, which has nearly the hybrid's widths but only the correlations that geometry imposes, the hybrid differs by −0.1 mÅ (class offsets) and −0.3 mÅ (MP2 targets) at HF and by −0.2 and 0.0 mÅ at B3LYP. The 95% interval excludes zero at B3LYP with class offsets (−0.3 to −0.1; with shared-error weights −0.13 to −0.05) and, barely, at HF with MP2 targets (−0.5 to −0.0; not with shared-error weights). None reaches beyond 0.5 mÅ. The correlations of the inverse Hessian may thus help a little, but by less than we count as a difference that matters.

*Held parameters.* With hydrogen parameters held at class offsets and the theory's angles the mean error is 13.1 mÅ at HF, hardly better than the minimum itself, and 4.6 mÅ at B3LYP. With all angles held it is 13.6 and 5.7 mÅ. With shared-error weights it is lower, but still three to seven times that of the hybrid.

*Angles.* The hybrid's mean angle error is lower than that of separate predicates in all four comparisons, by 0.06 to 0.15°, but the hybrid also centres its angles differently and gives them about twice the width, about 0.14° against 0.075° per mÅ of bond width. Only this ratio is nearer to the real one (Sec. 4.3); the widths themselves are about twice the real errors.

*MP2 targets at B3LYP.* Here the order is reversed. The hybrid loses in the bonds between heavy atoms (3.2 against 2.3 mÅ, 95% interval of the difference 0.4 to 1.6), not in those to hydrogen (1.0 against 1.2 mÅ). It loses most on thiophene, thiazole and maleic anhydride. On the first two the MP2 minimum itself is off by 6.3 and 7.4 mÅ, and the hybrid barely improves on it.
For the hybrid, MP2 targets give a lower mean error than class offsets at HF (2.7 against 3.8 mÅ, −2.7 to 0.3) and a higher one at B3LYP (2.7 against 1.6 mÅ, 0.3 to 1.8).

*Single molecules (Figure 3).* With class offsets the hybrid gains most on formic acid and aziridine at HF, and on ketene and thioformaldehyde at B3LYP. It loses most on hydrazoic acid, whose N–N bonds have no offset, and cyclopropanone at HF, and on maleic anhydride at B3LYP.
Neither fit repairs thiazole and thiophene at HF, where the offsets themselves leave 16 and 14 mÅ: one offset per pair of elements cannot suit both the short and the long ring bonds, and the step that closes the ring takes back part of the C–S offset (Sec. 3.4).

*Figure 3. Bond error of each test molecule with the full data, weights of Eq. (7): 18 molecules with class offsets, 19 with MP2 targets. Squares: separate predicates, held in symmetry. Circles and triangles: the hybrid fit. Molecules are ordered by the difference between the two fits in the first panel. Sulfur dioxide has no class offset; the means of Table 8 leave it out.*

⟨pending: the matched diagonal prior at the size of the errors left in the pool; the versions as run, with shared-error weights and with MP2's angles; the repeats; Table 9, the blind test⟩

### 4.3 Do the errors follow the inverse Hessian?

The values in the next two paragraphs come from Hessians stored during development, for 18 molecules at HF and 19 at B3LYP ⟨pending: final values⟩.

*Overall, roughly.* With λ from Eq. (5) the ratio of the prior's rms angle width to its rms bond width is 0.14° per mÅ at both levels. In the 21 pool molecules of Sec. 3.10 the rms bond error after class offsets is 7.1 mÅ at HF and 2.9 mÅ at B3LYP, and the rms angle
error of the theory minimum 1.0° and 0.48°, which gives 0.14° and 0.17° per mÅ (with ammonia and dioxirane 0.17° at both levels). The surface divides its doubt between
bonds and angles much as the real errors do.

*Among kinds of bond, not.* The prior gives all kinds of bond nearly the same width, while their errors differ fivefold. At HF its rms widths for individual bonds run only from 19 mÅ (bonds among C, N and O) over 20 mÅ (to hydrogen) and 22 mÅ (to F and Cl) to 25 mÅ (C–S); at B3LYP from 6.7 to 8.2 mÅ. The targets are off by 3.8 mÅ for bonds to hydrogen and by 20.9 mÅ for C–S at HF (Table 2). An energy
surface knows how soft a bond is, not how well a level of theory describes it or how well an offset repairs it.

*Correlations.* ⟨pending: Table 10, the fitted t at each level with its interval⟩

### 4.4 Uncertainties

At both levels the errors of the hybrid are on the whole smaller than its stated standard deviations: about half as large with class offsets, and 0.4 (HF) and 0.8 (B3LYP) times as large with MP2 targets (Table 11). For bonds among C, N and O with MP2 targets at B3LYP the two agree.
The ratio exceeds 1 for C–S with class offsets at both levels and for N–N with MP2 targets at B3LYP. These rest on four and three bonds, for which even a calibrated fit gives up to 1.7 and 2.0 (upper end of the 95% range, simulated), so they prove little.

*Table 11. Rms of error over stated standard deviation for the distinct bonds of 18 molecules; 1 means that the uncertainties match the errors. ⟨pending: the range a calibrated fit would show⟩*

| bonds | number (molecules) | HF, class offsets | HF, MP2 targets | B3LYP, class offsets | B3LYP, MP2 targets |
|---|---:|---:|---:|---:|---:|
| all | 86 (18) | 0.58 | 0.38 | 0.49 | 0.81 |
| to hydrogen | 37 (18) | 0.32 | 0.33 | 0.24 | 0.33 |
| C–C, C–N, C–O | 42 (16) | 0.62 | 0.40 | 0.51 | 0.98 |
| C–S | 4 (3) | 1.24 | 0.37 | 1.12 | 0.78 |
| N–N | 3 (2) | 0.95 | 0.61 | 0.96 | 1.83 |

### 4.5 Cost

At HF the hybrid fit takes a median of 11 minutes with class offsets and 24 minutes with MP2 targets, half of it for the MP2 search (Table 12). At B3LYP it takes 1.6 and 1.7 hours, and 7.3 hours for benzene, the longest with class offsets. The nine CCSD(T)/cc-pVTZ minima took a median of 12 minutes, for molecules of three to five atoms.

*Table 12. Median CPU time and mean bond error for the 18 molecules of Table 8. Every method below the first row also needs the theory minimum. The electronic term's g tensors are not included. ⟨pending: the cost of the corrections and of the g tensors, and the comparison with CCSD(T) on the same molecules⟩*

| method | HF: CPU time, s | HF: bond error, mÅ | B3LYP: CPU time, s | B3LYP: bond error, mÅ |
|---|---:|---:|---:|---:|
| theory minimum | 40 | 14.1 | 208 | 7.3 |
| separate predicates, class offsets: the fit alone, without the corrections | 3 | 4.8 | 2 | 1.9 |
| hybrid fit, class offsets | 668 | 3.8 | 5740 | 1.6 |
| MP2/cc-pVTZ search alone | 725 | 4.2 | 490 | 4.2 |
| hybrid fit, MP2 targets | 1429 | 2.7 | 6256 | 2.7 |

## 5. Discussion

### 5.1 What the prior contributes

With the weights of Eq. (7) the prior takes part in every fit here, so these comparisons do not
show how either prior would behave in an analysis that trusts high-level corrections to a few parts in 10⁵. There the constants of a full
set of isotopologues fix the structure, and the prior hardly matters. ⟨pending: the rest of this section, from Secs. 4.1–4.3⟩

### 5.2 When to use it

⟨pending: from Secs. 4.1 and 4.5⟩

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

*One correlated prior is tested.* Independent errors of the forces would call for another covariance than the inverse Hessian (Sec. 2.2). We measure which is closer to the errors (Sec. 4.3), but no fit uses that other one as its prior: the comparisons were fixed before the results, and this one would have been chosen after some of them. It is left for later work.

## 6. Conclusions

⟨pending: from the results at both levels⟩

## Data and code availability

The program, the benchmark scripts, the configurations and every raw result file (one per molecule, level and method, with its commit,
package versions and timings) are at ⟨pending: repository address and archive DOI⟩. Each fit also stores its constants, weights, gradient and Hessian, so
that the least-squares comparisons can be repeated without a quantum-chemistry program. The fits come from commit 9a72b86 and
the analysis from commit ⟨pending⟩. The exact step and the electronic term are settings of the benchmark script; the program's default uses neither. 

## Use of AI tools

Program development, the benchmark scripts, the literature search, the reviews mentioned in Sec. 3.6 and drafts of this text were
produced with the help of an AI assistant (Claude, Anthropic). ⟨pending: model versions, period of use and the author's statement of responsibility⟩

## Conflicts of interest

None. ⟨pending: to be confirmed by the author⟩

## Supporting information

S1, results for every molecule, method and level, bond targets, and the widths and correlations of each prior. S2, references, constants, corrections and the electronic term. S3, the offsets and the reference pool. S4, settings, limits and commands. S5, the definition of every further fit and repeat, the simulations, what follows from each outcome of the rule, and what the test of the correlations can tell apart. S6, how the test molecules shaped the program, and every version of the rules.

## References

The keys in square brackets refer to `references.bib`.
