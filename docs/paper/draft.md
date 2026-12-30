# Do the force constants of an inexpensive calculation improve equilibrium structures fitted to rotational constants?

*Working draft, revised after review round 5. The Google Doc in the author's Drive will carry the same text. Items in
⟨angle brackets⟩ wait for the runs of commit 9a72b86; no result is written before its run exists. The file and line behind
every statement in the methods are in `methods_code_map.txt`.*

⟨First author⟩, ⟨affiliation⟩

## Abstract

Equilibrium structures are fitted to the rotational constants of several isotopologues, corrected for vibration. When isotopologues are too few, computed
bond lengths and angles are added as extra observations with uncertainties set by hand (separate predicates, as in mixed estimation). The force constants of a
frequency calculation could supply those uncertainties, and also the correlations that are normally left out. We test whether they help. In the *hybrid fit* the
energy surface of one HF/6-31G or B3LYP/6-31G(d) calculation is added to the misfit, after its minimum has been moved to better bond lengths; one overall uncertainty per level is still set by hand.
(1) With full data for 18 molecules and class-corrected bond lengths, its mean bond error is ⟨x⟩ and ⟨x⟩ mÅ, against ⟨z⟩ and ⟨z⟩ mÅ for separate predicates on the same bond lengths with one uncertainty for all bonds,
and ⟨w⟩ and ⟨w⟩ mÅ with uncertainties that differ by kind of bond. ⟨Verdict, or: a difference of more than … mÅ can be excluded.⟩ With MP2 bond lengths ⟨…⟩.
(2) On a scale where 0 means independent errors, 1 the correlations of the inverse Hessian and 2 those of independent force errors, the errors of the two shifted surfaces in ⟨21⟩ other molecules lie at ⟨t⟩ and ⟨t⟩
(95% intervals ⟨…⟩). (3) With singly substituted species only, ⟨…⟩; with the parent alone, ⟨…⟩. (4) The hybrid's errors are ⟨…⟩ of its stated standard deviations.
No constant is trusted to better than 0.1% in the main fits, so theory influences every structure, and the molecules' scores were known during development. ⟨Conclusion in one sentence.⟩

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
geometry and the force field close to their ab initio values [Kuramshina2017, reviewing Kochikov1998; Kochikov1999; Kochikov2000;
Kochikov2001]. Regularisation has also been proposed for fits to rotational constants alone [Krasnoshchekov2006].

We call *prior* what is assumed about the structure before the constants are used: a most likely structure (its centre), how far each
bond and angle may depart from it (its widths), and how those departures go together (its correlations). Predicates with uncertainties
are one such prior. The analyst sets the widths and nearly always leaves out the correlations. A frequency calculation offers
both. Its Hessian, the matrix of force constants, says that a bond is stiff and a ring angle is not, and that moving one coordinate relaxes others.
Whether the *errors* of a calculation follow the same pattern is another matter (Sec. 2.2).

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
   predicates also have the hybrid's centres and nearly its widths, so that mainly the correlations differ?
2. How strongly do the errors of an inexpensive surface follow the correlations of its inverse Hessian?
3. What happens when only a few isotopologues, or only the parent, are available?
4. Do the uncertainties stated by the hybrid fit match its errors?

Question 1(a) compares complete recipes, so a better score would not prove the Hessian right; 1(b) is the controlled test, and question 2 asks about the Hessian directly, without rotational data. With
18 molecules the answer to 1(a) will most likely be an upper limit on the difference and not a winner (Sec. 3.9). The purpose is not to compete with semi-experimental
structures built on high-level force fields, which serve here as the reference.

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
Hessian. From here on we call the usual form, Eq. (3) with a diagonal covariance, *separate predicates* (Figure 1b). What is tested is the choice of covariance and, for large
moves, the anharmonic part of E′.

Is the inverse Hessian a good choice? If the forces of a level of theory are wrong by f at the true structure, its minimum is off by H⁺f to first order. Independent force errors of similar relative size in every bond and angle
then give errors that are correlated through the Hessian, but with a covariance H⁺FH⁺ (F diagonal) and more strongly than in H⁺. For H⁺ itself to be right, the force errors would have to grow with the stiffness in one particular way, and we know no reason why they should.

The minimum used here is the shifted one (Sec. 2.3), and that changes the argument. Its bonds sit on their targets, so their errors δ_b are those of the targets, and nothing links them to H. Its angles relax on the surface. To first order their errors are

  δ_a = −H_aa⁻¹ (f_a + H_ab δ_b),

where a and b stand for the angles and the bonds. The part that follows the bonds is what the inverse Hessian says, so some of the assumed correlation is there by construction. The inverse Hessian is thus a hypothesis with two halves, widths and correlations. Section 4.2 judges the
widths from known errors, and Sec. 3.10 measures the correlations.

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
angle is ⟨0.39⟩ and between two bonds ⟨0.20⟩, most are far smaller, S1). Markers: the resulting fits. Widths and centres are drawn equal to show correlation alone; in question 1(a) they differ too.*

### 2.4 The width

One hand-set width per level of theory, σₓ, fixes λ for each molecule. We choose λ so that the prior's own variances of the covalent bonds average σₓ²:

  λ = (1/(n σₓ²)) Σ_b ∇r_bᵀ H⁺ ∇r_b,  (5)

where n is the number of bonds and H the Hessian of E′ at the last point where it was computed; λ is updated with it.
Everything else about the prior follows from H: a stiff bond gets a narrower width than a soft one, an angle gets a width
without anyone choosing it, and coordinates that relax together are correlated.

Equation (5) averages over all displacements, including those that break the symmetry of the molecule, while the fit moves
only along those that keep it. For a set of p equivalent, weakly coupled bonds the prior on their common length is
therefore about √p narrower than σₓ: at HF, 14 mÅ for the O–H bonds of water.

We use σₓ = 20 mÅ for HF/6-31G and 7 mÅ for B3LYP/6-31G(d), estimates of each level's bond error before any offset, made early in development (S6).
They are now about twice the errors of the shifted minima (Table 2). With MP2 targets the same widths are inherited, although those centres do not depend on the fit level and are probably good to about 5 mÅ.
At HF the prior is then about four times too wide, so that comparison says little about MP2 bond lengths as anyone would use them.

### 2.5 The fits in brief

Table 1 lists the fits that carry the argument, Sec. 3.7 gives the details and Table 4 (Sec. 3.9) shows which question each answers.

*Table 1. The main fits. Targets are the improved bond lengths of Sec. 3.4 (class offsets or MP2, run separately). The
shifted minimum is that of E′.*

| name | bonds centred on | angles centred on | widths | question |
|---|---|---|---|---|
| hybrid fit | targets | the shifted minimum | from H, Eq. (5) | all |
| separate predicates | targets | theory minimum; with MP2 targets also the MP2 minimum | σₓ for every bond; 1.5° (HF), 0.525° (B3LYP) | 1(a), 3 |
| separate predicates, class widths | targets (class offsets only) | theory minimum | by kind of bond, from the reference pool (Table 3) | 1(a), 3 |
| matched diagonal prior | targets | the shifted minimum | nearly the hybrid's, uncorrelated | 1(b) |
| targets alone | targets | – | – | what the data add (no fit) |
| no prior | – | – | – | what the prior adds; only for the ⟨n⟩ molecules whose constants determine every bond to better than 0.1 Å |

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

  Bₑ = B₀ + ½ Σᵥ αᵥ + ΔB_el + ΔB_BO.  (6)

*Vibration.* The constants αᵥ come from second-order vibrational perturbation theory at the fit level: the harmonic
and Coriolis parts from the Hessian, and the anharmonic part from cubic force constants obtained by central differences of
analytic Hessians along the 3N−6 normal coordinates. They are computed once, at the level's own unshifted minimum, so that the same
corrections serve every method and both kinds of target. When substitution exchanges the order of two principal axes, their
corrections are exchanged with them, but a smaller turn of the axes between that minimum and the true structure is not corrected; it is largest for furan at HF (S2). ⟨S2 gives the change when the corrections are computed at the shifted minimum, for furan at HF and two other molecules.⟩
B3LYP corrections are established in semi-experimental work, with larger basis sets than this one [Piccardo2015]; Hartree–Fock cubic constants have a longer history [Pulay1978] but are not used for accurate
structures today. S2 compares both with published corrections.

*Electrons.* The electrons do not follow the nuclei perfectly, so each constant is also corrected by ΔB_el = −(m_e/m_p) g B, where g is
the corresponding diagonal element of the molecular g tensor, computed at B3LYP/6-31G(d) for every species. For most molecules this is below 0.04%. For the A constants of three it is larger: 0.30% for thioformaldehyde, 0.22% for ozone and 0.16% for
formaldehyde. Measured g tensors change A by at most 0.01% for formaldehyde, thioformaldehyde and sulfur dioxide (0.06% for ozone, which is not a test molecule), so the term gets no uncertainty of its own beside the 0.1% of Sec. 3.3. At least 18 of the 19 reference structures of the test molecules include it.

ΔB_BO is a placeholder for the breakdown of the Born–Oppenheimer approximation [Watson1980], with an uncertainty at least as large as its
value; it changes bond lengths by at most 0.04 mÅ. Three small effects are left out: second-order vibrational terms (for H₂CS about 0.003% of A and up to 0.006% of B and C [Muller2019]), centrifugal contributions to the constants (0.005% of C there), and differences between reductions.

### 3.3 Data weights

The covariance of the equilibrium constants is

  Σ = diag(σ_ind²) + D R D.  (7)

Each vibrational correction is given a standard deviation of 15% of the summed magnitudes of its harmonic, Coriolis and anharmonic parts,
but not less than 0.5 MHz or the numerical error of the finite differences. These standard deviations form the diagonal matrix D. R
correlates the same constant (A, B or C) across isotopologues with coefficient 0.99, because one force field makes nearly the same error
for each of them. The independent part σ_ind combines the measurement and breakdown uncertainties, with a floor of 0.1% of the constant.

The floor decides how much the data can say. With it, the constants alone leave a bond uncertain by 15 mÅ (median over the 87
bonds of the test molecules), against the 7 mÅ (B3LYP) and 20 mÅ (HF) allowed by the prior. The prior
therefore takes part in every fit, also with full isotopic data.

The floor treats the errors of the corrections as independent, which they are not: an error of the force field shifts the constants of all isotopologues by nearly the same fraction. Independent errors of that size blur the small differences
between isotopologues, which carry the structural information. We kept Eq. (7) because it was in use when the comparison was fixed, and add *shared-error weights*: an error of 0.1% common to all species along each principal axis of the parent, and an
independent error of 0.01%, or 0.03% for a species with deuterium. The values come from published B3LYP and CCSD(T) corrections of H₂CS alone [Muller2019] and are not adjusted to anything since; S2 compares them with the errors of our corrections for 12 molecules ⟨so far four, at HF: a common part of 0.03–0.07%, except 0.6% for A of hydrazoic acid, and 0.001–0.03% left for species without deuterium⟩.
A comparison must come out the same way with both weightings to be called decided (Sec. 3.9). Other weights tried during development, some of which roughly halved the hybrid's error at B3LYP, are in S6 with the reasons for not using them here.

Both weightings count three constants per species. Sixteen of the 19 test molecules are planar, and the errors of a force field nearly keep the relation I_c = I_a + I_b of a planar molecule, so for these a species supplies two independent constants rather than three. A repeat uses A and B only.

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

*How good the targets are.* On average the errors left after the offsets are 1.4 to 2.5 times smaller than σₓ (Table 2), but they differ fivefold between kinds of bond (Table 3). The offsets work for bonds to hydrogen, fluorine
and chlorine. For bonds among C, N and O they help at B3LYP but barely at HF, where the error varies strongly within a class: in thiophene and thiazole the short ring bonds are still 19–21 mÅ too short after the offsets and the long ones 25–27 mÅ too long. For C–S the error left is as large as σₓ,
mostly because C=S and C–S share an offset (thioketene ends 35 mÅ too short at HF and 10 at B3LYP). For O–O the offset makes matters worse. ⟨MP2 targets: Table 2 and, by kind of bond, S1.⟩ MP2/cc-pVTZ makes the C=O bonds of our references 5–7 mÅ too long, and the S–O bonds of sulfur dioxide 29 mÅ, partly because cc-pVTZ lacks the tight d functions sulfur needs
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

*Table 3. RMS errors by kind of bond in the reference pool (mÅ), before and after offsets from the other molecules. A bond without
another molecule in its class is left out. The "after" columns are the class widths of Table 1. Prior: the rms width Eq. (5) gives bonds of that kind, over the displacements that keep the symmetry, in the 23 pool molecules of Sec. 3.10 (which have no C–S bond).*

| bonds | HF: n | before | after | prior | B3LYP: n | before | after | prior |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| to hydrogen | 49 | 11.4 | 3.8 | ⟨…⟩ | 50 | 7.3 | 1.9 | ⟨…⟩ |
| C–C, C–N, C–O | 29 | 12.5 | 10.6 | ⟨…⟩ | 29 | 5.9 | 3.6 | ⟨…⟩ |
| C–F, C–Cl | 9 | 54.5 | 7.1 | ⟨…⟩ | 9 | 19.6 | 5.8 | ⟨…⟩ |
| C–S | 5 | 80.9 | 20.9 | – | 6 | 22.4 | 7.9 | – |
| O–O | 2 | 21.2 | 42.3 | ⟨…⟩ | 3 | 6.8 | 8.0 | ⟨…⟩ |

### 3.5 Minimisation and uncertainties

Equation (1) is minimised by damped Gauss–Newton steps with the gradient and Hessian of E′ added to the normal equations, moving only along
displacements that keep the point group. Each step is solved inside the space of those displacements; the program's default, which projects a step solved in the full space, can stop up to 0.7 mÅ short of the optimum when an isotopologue breaks the symmetry. The Hessian is recomputed at the answer and the fit is converged again. Three starts are used, the theory minimum and
two copies displaced at random by 0.03 Å within the point group; S4 gives the rule that chooses among them, the step control and the convergence limits.

The reported standard deviations are those of the Gaussian approximation to the posterior at the answer: the inverse of the
second derivative of Φ over the symmetry-allowed internal directions. They are not rescaled by the residuals.

### 3.6 Test molecules

Nineteen test molecules carry the conclusions (S2 lists every reference, its source and every constant fitted). None contributes to the offsets. Eleven are rings: aziridine, cyclopropanone, furan, thiophene,
oxazole, thiazole, 1,2,4-triazole, maleic anhydride, benzene, pyridine and pyrimidine. Eight are small or open-chain molecules:
formaldehyde, thioformaldehyde, ketene, formic acid, acrolein, sulfur dioxide, hydrazoic acid and dimethyl ether. All are planar
except aziridine, cyclopropanone and dimethyl ether, and dimethyl ether is the only one with large-amplitude motion. Nine more molecules, four that are also in the offsets pool and five without an equilibrium reference, are reported apart in S1 and never averaged with these.

*The test molecules are not unseen.* No parameter was fitted to them, but their scores were in view when the bond classes, the data weights, the default targets and
the meaning of σₓ were settled, all 19 were used to accept the final offsets, and earlier versions of the main comparison had been read on many of
them when the rules of Sec. 3.9 were written. S6 gives every earlier result, choice and date. Six further molecules that no version had been run on (cyclopentadiene, cyclopropenone, methacrylonitrile, peroxyformic acid, propadienylidene and pyruvic acid) were
fixed as a list before any calculation on them: all those found in open sources with a complete equilibrium structure, bonds to hydrogen included. ⟨They are scored once and reported in Sec. 4.1, apart from the 19.⟩

The references are semi-experimental structures from the literature, most of them determined from the same published constants that we
fit. With the full data the comparison tests whether an inexpensive force field, a prior and generic weights recover what a dedicated high-level analysis obtained from
those constants; with reduced data, how much of it survives when most constants are withheld. At least two references, for aziridine [Csaszar2015] and dimethyl ether [Vogt2014DME], come from analyses that used predicates themselves ⟨S2 marks all of them; the comparisons are repeated without them⟩.

### 3.7 Methods compared

All fits use the constants of Eq. (6), and all fits within a comparison the same data weights and bond targets.

*Separate predicates.* The predicates are the bonds and those angles listed with the reference structure, not every angle. The angle widths are 75° per ångström of σₓ, that is 1.5° and 0.525°, close to the
levels' measured angle errors (1.48° and 0.49°, Sec. 4.2) ⟨S1: the effect of halving and doubling them⟩. The angles are centred on the theory minimum. We run three versions besides:

- *Held in symmetry.* As run, the fit ties equivalent bonds and angles together but may leave the plane of a planar molecule. Angle predicates of one degree resist puckering only weakly, so errors in the constants can be absorbed that way ⟨largest movement out of the plane: … mÅ⟩. No analyst would accept such a structure.
- *Class widths.* Whoever takes offsets from a reference pool can take the scatter around them as well. Each bond gets the error left for its kind in Table 3, and the angles 1.48° or 0.49°. This uses only what the offsets use. Bonds without an offset keep σₓ.
- *MP2's angles.* With MP2 targets the analyst has the angles of the MP2 minimum as well.

Besides correlation, the hybrid differs from separate predicates in that it is narrower on sets of equivalent bonds (Sec. 2.4), gives stiff bonds narrower widths than soft ones, leaves the angles more freedom ⟨rms …° against …° at HF, …° against …° at B3LYP⟩ and centres them on the shifted minimum.

*Matched diagonal prior, question 1(b).* It removes these differences as far as separate predicates can. It puts a predicate on every symmetry-distinct bond and valence angle that the symmetry
leaves free, centred on the shifted minimum. Each width starts from the standard deviation the surface gives that coordinate, and all bond widths and all angle widths are then
rescaled by one factor each until the rms standard deviations equal the surface's, because predicates on dependent coordinates, as in rings, tighten each other. Single widths can still differ (S1).

*The surface as a quadratic.* Only the fits with Eq. (7) minimise Eq. (1) on the real surface. With other data weights and corrections the surface is replaced by its quadratic expansion at the hybrid's answer, so no new quantum calculation is needed. ⟨The minimum of that quadratic differs from the shifted minimum by at most … mÅ in a bond, and the fit on the real surface
from that on the quadratic by at most … mÅ, for the two molecules that move most.⟩

S5 has further fits: E′ replaced by its expansion about the shifted minimum; a single Hessian at the theory minimum with its centre moved to the targets by linear response, which needs nothing but an ordinary frequency calculation; predicates centred on the uncorrected theory
minimum; σₓ applied to each distinct bond; and uncorrected MP2 values with tight widths (3 mÅ, 0.3°). Table 6 also shows predicates with each constant weighted on its own,
without the 0.1% floor and without correlation between isotopologues, which is closest to common practice.

### 3.8 Reduced data

Each test molecule except benzene (for C₆H₆ the source prints one constant, and the program needs three) is also fitted to two smaller sets.
The *single substitution* set is the parent with every species that carries exactly one substituted heavy atom and no deuterium, 3 to 7
species in all. The *parent* set is the parent alone. Both were fixed before these runs, but not blindly: a test on formaldehyde at HF had shown
larger errors for the hybrid than for separate predicates (S6).

Under Eq. (7) a singly substituted species is little more than a repeat of the parent. With shared-error weights the added species count, so the results with these weights are shown first.

*Good corrections.* An analyst with coupled-cluster corrections can trust the constants far more than we do. For the 12 test molecules whose sources print CCSD(T) corrections for every species (listed in S2) we repeat all fits with those corrections, our electronic term,
and an error of 0.01% common to all species and 0.001% independent (0.005% with deuterium). This shows how the two priors behave under tight constants. It does not represent practice, because whoever has such corrections also has the CCSD(T) geometry and Hessian, which would make the better prior; we have not tested that. Sulfur dioxide has no class offset and benzene no reduced sets, so 11 molecules enter with full and 10 with reduced data. Most of these references were fitted with the same
corrections, so the reduced sets are the test. For each molecule we give χ² of the
constants alone and the largest misfit between the constants and the reference structure itself. That misfit is at most 0.03% for nine of the 12, but 0.17% for formaldehyde, 0.12% for hydrazoic acid and 0.07% for sulfur dioxide, all in A. Averages are therefore also given without them. For formaldehyde and sulfur dioxide, structure, corrections and constants come from three different sources, so the misfit does not show an error in any of them.

### 3.9 Scores and rules

The bond error of a molecule is the rms difference from the reference over its symmetry-distinct bonds, and the angle error the same over the angles
listed with the reference. A group's error is the mean over its molecules. Full-data averages are over at
most 18 molecules for both kinds of target: sulfur dioxide is left out because its only bond has no class offset. Reduced-data averages also leave out benzene, so 17.

*Table 4. Which comparison answers which question. Each is run at both levels of theory, and answers are given per level.*

| question | the hybrid against | data | can it be decided? | result |
|---|---|---|---|---|
| 1(a) | separate predicates | full; class offsets, and MP2 targets | yes, by the rule below | Table 6 |
| 1(b) | matched diagonal prior | full | no, difference and interval | Table 6 |
| 2 | (no fit) errors of 21 other molecules | none | t and its interval, Sec. 3.10 | Table 7 |
| 3 | separate predicates | single substitution, class offsets | yes, by the rule below | Table 8 |
| 3 | separate predicates | parent alone; published corrections | no, difference and interval | Tables 8, 9 |
| 4 | its own stated uncertainties | full | no, rms z by kind of bond | Table 10 |

*One rule for "more accurate".* Six comparisons can be decided (three rows of data and targets, two levels). In each we take the mean paired difference in bond error with an interval, at each end the wider of the paired
t interval and a bootstrap over molecules, adjusted for six comparisons (99.2%). The hybrid is called more (or less) accurate only if this interval lies on the same side of zero

- with both data weightings, Eq. (7) and shared-error, and
- against every version of separate predicates: as run; held in symmetry; with class offsets, also with class widths; with MP2 targets, also with MP2's angles.

Otherwise the comparison is undecided, and we give the largest difference inside the adjusted interval, in mÅ and as a share of the predicates' error. Repeats carry no verdict and stand beside the result: without the electronic term, planar molecules with A and B only, without the most influential molecule, without the six molecules whose references are in dispute (Sec. 5.3), and with formaldehyde judged by its experimental structure. Angle errors are listed, but the rule is about bonds.
All other differences have 95% intervals.

The rules were fixed before any comparison from the final runs was read, and were changed after each of five rounds of review by an AI assistant; S6 has every version. ⟨No outside spectroscopist has reviewed the work.⟩ An interval over molecules speaks about a population of similar molecules, but ours were chosen because data and references exist, and their scores shaped the program, so the stated coverage is not guaranteed.

*What to expect.* Before reading any score we simulated the comparisons with the actual constants, weights and Hessians, drawing true structures around the hybrid's own centre with errors of the size left in the pool (10.4 and 3.8 mÅ; 5 mÅ assumed for MP2 targets). ⟨All numbers here come from model Hessians or from the first six molecules, and will be replaced.⟩

- With full data the rule will almost never decide: in at most 0.1% of simulated studies, whichever prior is the true one. The answer to 1(a) will therefore be a limit. It should lie near 1.3 mÅ at HF and 0.6 mÅ at B3LYP, or 20–35% of the predicates' error.
- If the inverse Hessian were the right covariance, the hybrid would beat predicates of one uniform width by 7–10%. Most of that comes from centres and widths, not from correlation. If instead the errors are independent with the sizes of Table 3, predicates with class widths are the best prior and should win.
- In 1(b) the expected difference is within 1% either way. The hybrid can come out slightly worse even if its correlations are the true ones, because its widths are about twice too large.

So "undecided" will not show that the priors are equally good, nor that the Hessian is wrong. It limits how much the choice can matter for molecules like these.

### 3.10 The correlations, measured directly

Question 2 needs no rotational data. The energy cost of geometry errors has been studied mode by
mode [Vuckovic2020; Vuckovic2022], and there the off-diagonal terms were found to matter little [Vuckovic2020], but not, to our knowledge, as a prior. We use the 23 molecules of the offsets pool that come from Ref.
[Piccardo2015] and appear in no fit of this paper. Each surface is shifted to targets from the offsets of the *other* molecules, and the errors are the differences between the shifted minimum and the
reference.

For each molecule we take as many bonds and angles as there are displacements that keep its symmetry: all distinct bonds, then the angles that add most to them. Let R be the matrix of their correlations according to the inverse Hessian, and W the diagonal matrix of the prior's widths. The errors are modelled as normal with covariance

  W Rᵗ W,  (8)

where Rᵗ is the t-th power of R, rescaled to ones on the diagonal. One number, t, then covers the three cases of Sec. 2.2: t = 0 means independent errors, t = 1 the correlations of the inverse Hessian, and t = 2 those of independent force errors, equal in units of the widths.

Table 3 shows that widths differ between kinds of bond in ways the Hessian does not know. We therefore multiply W by a free factor for each of five
kinds of coordinate (bonds to H; other bonds among C, N and O; bonds to other elements; angles with an H end; other angles), as in scaled quantum-mechanical force fields. The factors and t are fitted by maximum likelihood, one t per level of theory. The 95% interval holds every t that a simulated likelihood-ratio test does not reject at 5%. Because the factors only rescale the errors, the distribution of that ratio does not depend on them.

Two errors in the pool were known to be extreme before this test was designed: ammonia's angle, which HF makes too flat by 9°, and the O–O bond of dioxirane. The main version leaves both molecules out, which leaves 21. It is repeated with them, with another choice of angles, with one width per kind of coordinate, and at ⟨PBE0/def2-TZVP⟩.

*Table 5. What the test can tell apart ⟨model force fields, 23 molecules, 185 bonds and angles, 400 simulated studies each⟩.*

| if the truth is | estimated t: median (95% range) | its interval excludes 0 | 1 | 2 |
|---|---:|---:|---:|---:|
| independent errors, t = 0 | 0.0 (0.0–0.7) | – | 88% | 100% |
| the inverse Hessian, t = 1 | 1.0 (0.4–1.7) | 92% | – | 91% |
| independent forces, t = 2 | 2.0 (1.4–2.6) | 100% | 90% | – |
| angles only follow the bonds (Sec. 2.2) | 1.7 (1.0–2.2) | | | |

An interval that contains 1 supports the prior's correlations. It does not say where they come from: independent errors in the targets and in the forces on the angles would by themselves give t near 1.7. The bonds alone say almost nothing about t, so the answer is mainly about bonds with angles and angles with each other. The uncertainty of the references is not included, although 30 of the 105 distinct bonds have stated uncertainties of 0.6 to 1.6 mÅ.

### 3.11 Uncertainties and cost

*Uncertainties* are judged by z = (fitted − reference)/(reported standard deviation) for each distinct bond, pooled over molecules. The reference's own uncertainty is not included. Stated uncertainties that match the errors give an rms z near 1. We do not expect that: in earlier versions, with other offsets, it was 0.51 at HF (13 molecules) and 0.46 at B3LYP (19), so the stated uncertainties were about twice the errors. Table 10 shows whether this still holds, and for which kinds of bond, because a width that is too large for one kind can hide one that is too small for another.

*Times* are CPU times on one thread of one machine (⟨CPU; up to four jobs ran side by side⟩) for the theory minimum, from a start within about 0.03 Å of it, the
corrections, the g tensor, the shift, any MP2 search and all three starts of the fit. Separate predicates need the same steps apart from the shift and the fit, and we give their cost beside the hybrid's; the part due to the corrections is estimated from the time of one Hessian and the number needed, 2(3N − 6) + 1. The cheapest rivals are the improved bond lengths without any fit. As a marker of cost we also give frozen-core CCSD(T)/cc-pVTZ minima of nine small molecules ⟨names⟩; their bonds are
themselves a few milliångström too long, and about 20 mÅ for S–O, so they do not show what CCSD(T) can reach.

## 4. Results

⟨Every number in this section comes from the runs of commit 9a72b86, except where Sec. 4.2 says otherwise.⟩

### 4.1 Accuracy with the full data

⟨Figure 2: bond error of each test molecule. Table 6: mean bond and angle error for every method of Table 1, with both data weightings; the difference of the hybrid from each version of separate predicates with its adjusted interval, the outcome, and the limit; the repeats; the matched diagonal prior; two rows without verdict, predicates with each constant weighted on its own and uncorrected MP2 values with tight widths.⟩

⟨Text for 1(a): the outcome by the rule, then the limit beside the expected one. The molecules the hybrid loses on, by name. The unseen molecules. Text for 1(b).⟩

### 4.2 Do the errors follow the inverse Hessian?

⟨The values in the next paragraph come from Hessians stored during development, for 18
molecules at HF and 19 at B3LYP; to be rerun.⟩

*Overall, roughly.* With λ from Eq. (5) the ratio of the prior's rms angle width to its rms bond width is 0.14° per mÅ at both levels. In the 23 pool molecules, after class offsets from the other molecules, the rms bond error is 8.7 mÅ at HF and 2.9 mÅ at B3LYP, and the rms angle
error is 1.48° and 0.49°, which gives 0.17° per mÅ at both levels (0.12° and 0.18° from medians). The surface divides its doubt between
bonds and angles to within a factor of about 1.5 of the way the real errors do.

*Among kinds of bond, not.* The prior gives all kinds of bond nearly the same width, while their errors differ fivefold. At HF its rms widths for individual bonds run only from 19 mÅ (bonds among C, N and O) over 20 mÅ (to hydrogen) and 22 mÅ (to F and Cl) to 25 mÅ (C–S); at B3LYP from 6.7 to 8.2 mÅ. The targets are off by 3.8 mÅ for bonds to hydrogen and by 20.9 mÅ for C–S at HF (Table 3). An energy
surface knows how soft a bond is, not how well a level of theory describes it or how well an offset repairs it.

*Correlations.* ⟨Table 7: t at each level with its interval, the p values of 0, 1 and 2, the width factors and the repeats, beside the value if only the angles follow the bonds.⟩ In the prior itself the correlations are modest: at HF, over ⟨six⟩ test molecules, their
rms value is 0.06 between two bonds, 0.12 between a bond and an angle and 0.30 between two angles, the last mostly because ring angles depend on one another; the matched diagonal prior has 0.03, 0.08 and 0.29.

### 4.3 Reduced data

⟨Table 8 and Figure 3: mean bond error of 17 molecules against data set for the hybrid, separate predicates (both widths) and the targets alone, with shared-error weights and with Eq. (7); bonds to
hydrogen apart in the table. Table 9: the 11 and 10 molecules with published corrections, with χ² and the misfit of the reference; averages with and without the three misfits.⟩

### 4.4 What the prior and the constants each decide

⟨The hybrid against its expansion about the shifted minimum and against the single frequency calculation, with the
largest change for any molecule. The share of the structure fixed by the constants, tr[(G + λH)⁺G]/k, where G = JᵀΣ⁻¹J is the information in the
constants and J the derivative of B along the k symmetry-allowed displacements.⟩ With Eq. (7) and single substitution at B3LYP that share is about 0.33,
against 0.31 for the parent alone; with shared-error weights it is 0.51. ⟨To be recomputed for all molecules.⟩

### 4.5 Uncertainties

⟨Table 10: rms z by level and kind of bond, beside 1 and the earlier values. Figure 4: the cumulative distribution of |z| against the normal one.⟩

### 4.6 Cost

⟨Table 11 and Figure 5: median CPU time and bond error for the theory minimum, the improved bond lengths without a fit (class offsets, MP2), separate predicates, the hybrid with either target, and CCSD(T)/cc-pVTZ, on the same nine
molecules; the hybrid's time for all 19 apart.⟩

## 5. Discussion

### 5.1 What the prior contributes

⟨To be written from Secs. 4.1–4.4.⟩ With the weights of Eq. (7) the prior takes part in every fit here, so these comparisons do not
show how either prior would behave in an analysis that trusts high-level corrections to a few parts in 10⁵. There the constants of a full
set of isotopologues fix the structure, and the prior hardly matters.

### 5.2 When to use it

⟨To be written from Secs. 4.3 and 4.6.⟩

### 5.3 Limits

*The corrections are the weakest physical input.* They come from HF or B3LYP cubic force fields with a small basis, and the 15%
uncertainty assigned to them is an assumption.

*The offsets are coarse.* A class ignores bond order. Some classes rest on
few bonds: C–N on three (HCN, HNC and pyrrole), O–O on two or three. Hydrazoic acid, 1,2,4-triazole and sulfur dioxide have bonds without any offset.

*Some references are less certain than printed.* For six test molecules the source prints two structures, obtained with corrections from two
methods, that differ by more than 0.5 mÅ in some bond: aziridine (1.27 mÅ), formic acid (1.10), dimethyl ether (1.00), maleic anhydride (0.80),
thioformaldehyde (0.66) and acrolein (0.60). For formaldehyde our reference differs by 0.3 mÅ in the C–H bond from an experimental structure (a 2006 thesis quoted in [Morgan2018]) that agrees better with the constants (0.05% instead of 0.17% in A). It was chosen before that was known, so it stays, and the other is a repeat. No published structure reproduces the A constant of hydrazoic acid. For furan and oxazole we use the structures revised after the rotation of the principal axes had been treated
[Demaison2011Heterocycles; Esselman2026; Mehalko2026].

*The set is small and mostly rigid.* It holds closed-shell molecules of up to twelve atoms, with first- and second-row elements, and the
methyl torsions of dimethyl ether are treated like any other vibration. Nothing here speaks to open-shell, metal-containing or floppy
molecules, or to molecules with several conformers.

*Two levels of theory.* The conclusions hold for HF/6-31G and B3LYP/6-31G(d). A double-hybrid functional with a triple-zeta basis costs about as much as the MP2 step used
here and gives better geometries and force fields. Whether an energy prior still helps there is open.

## 6. Conclusions

⟨To be written from the results, for the two levels studied.⟩

## Data and code availability

The program, the benchmark scripts, the configurations and every raw result file (one per molecule, level and method, with its commit,
package versions and timings) are at ⟨repository and archive DOI⟩. Each fit also stores its constants, weights, gradient and Hessian, so
that the least-squares comparisons can be repeated without a quantum-chemistry program. The fits come from commit 9a72b86 and
the analysis from commit ⟨…⟩. The exact step and the electronic term are settings of the benchmark script; the program's default uses neither. ⟨A clean installation from the pinned package versions reproduced two of the stored results to the last
digit; to be repeated at these commits.⟩

## Use of AI tools

Program development, the benchmark scripts, the literature search, the reviews mentioned in Sec. 3.9 and drafts of this text were
produced with the help of an AI assistant (Claude, Anthropic; ⟨model versions and period of use, to be completed by the author⟩). ⟨The author
directed the work, confirmed the comparison rules, exclusions and interpretation, checked the results and the references, and takes full
responsibility for the content. To be signed only when true; the journal's own policy decides the wording and place of this statement.⟩

## Conflicts of interest

⟨None.⟩

## Supporting information

S1, results for every molecule, method and level, bond targets, and the widths and correlations of each prior. S2, references, constants, corrections and the electronic term. S3, the offsets and the reference pool. S4, settings, limits and commands. S5, further fits and repeats. S6, how the test molecules shaped the program, and every version of the rules.

## References

BibTeX keys refer to `references.bib`.
