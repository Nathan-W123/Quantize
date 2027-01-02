# S2. Notes to the tables of references and constants

`s2_molecules.csv` and `s2_constants.csv` also list acetyl fluoride, fluoroacetylene, fluoroethane, formyl fluoride and isocyanic acid, for which
we have no equilibrium structure to score against. The paper has no fit of them (S6, 2 January 2027).

## The electronic term in the reference structures

The last column of `s2_molecules.csv` says for each reference whether its structure was fitted with the electronic term. Of the 19 test molecules 18 say so. The source of the structure of sulfur dioxide could not be read.

The fits include the term, from g tensors computed at B3LYP/6-31G(d) for every species (`docs/paper/electronic_g.json`). It changes A by 0.30% for thioformaldehyde, 0.22% for ozone, 0.16% for formaldehyde and less than 0.04% for the others. For HDCS and D₂CS the source of the H₂CS constants
prints 585 and 423 MHz [Muller2019], where our g tensors give 416 and 217 MHz. The printed values fall with A itself; ΔB_el = −(m_e/m_p) g B with g proportional to B falls with its square. We use our own. With them the reference structure misses A of these two species by 0.02% and 0.03%, with the printed ones by 0.10% and 0.17%.

Measured g tensors change A by at most 0.01% for formaldehyde, thioformaldehyde and sulfur dioxide, and by 0.06% for ozone, which is not a test molecule.

## Predicates in the reference structures

If a reference had itself been fitted with predicates, a comparison against it would favour separate predicates. `s2_molecules.csv` says for each test molecule what we found.

- For 14 of the 19 the source describes a least-squares fit to moments of inertia or constants and names neither predicates nor a fixed structure parameter. For seven of these the authors' own fit output shows that every parameter was varied.
- Two are settled only indirectly. The structure of aziridine comes from a paper that uses predicates for other molecules [Csaszar2015]; a later paper that quotes these structures [Piccardo2015] names the method for them and not for aziridine. Sulfur dioxide has an experimental equilibrium structure from one species [Flaud1993].
- For formic acid, maleic anhydride and dimethyl ether we could read only the abstracts. That of dimethyl ether discusses predicates without saying whether this structure used them. All three are among the six disputed references, so the repeat without those leaves them out.

Of the molecules of the blind test, one has a constrained reference: in methacrylonitrile the angle C2–C4–N was held at its computed value [Smith2023Thesis]. For pyruvic acid the source gives no details of the fit; an almost identical structure is a fit to moments of inertia [Barone2015].

## Small terms left out

Three effects of less than 0.01% are left out of the fits: second-order vibrational terms, centrifugal contributions and differences between reductions.
For H₂CS the authors of [Muller2019] estimate second-order vibrational terms at about 0.003% of A and up to 0.006% of B and C, and centrifugal contributions at up to 0.005% of C. Constants in the A and S reductions differ little: for methacrylonitrile, where both are printed, by at most 0.003% (one poorly determined A constant apart).

A structure that includes the term should agree better with constants that include it. With the published corrections that is so for thioformaldehyde and acrolein. It is not for formaldehyde (rms deviation 0.027% without the
term, 0.085% with it) and sulfur dioxide (0.026% and 0.044%); the next section gives the likely reason.

## References that miss their own constants

`s2_reference_misses.csv` ⟨written with the final runs⟩ gives every species, those with deuterium included. It compares each measured constant, corrected with the source's published vibrational corrections and our electronic term, with the constant of the reference structure taken as rigid. A column gives the level of those corrections, because six molecules have only lower-level or incomplete ones (MP2, B2PLYP, or a scaled force field for ketene), whose larger differences say little about the reference. Largest difference for each of the twelve with CCSD(T) corrections:

| molecule | species, constant | difference |
|---|---|---:|
| formaldehyde | D₂CO, A | +0.171% |
| hydrazoic acid | HN₃, A | +0.119% |
| sulfur dioxide | parent, A | +0.073% |
| thioformaldehyde | D₂CS, A | +0.029% |
| 1,2,4-triazole | [3,5-²H, 2-¹⁵N], A | +0.011% |
| the other seven | | 0.009% or less |

For two of the three, structure, corrections and constants come from different sources, so the difference does not show an error in any of them:

| molecule | structure | vibrational corrections | constants |
|---|---|---|---|
| formaldehyde | [Penocchio2016], B2PLYP corrections, fitted to I_b and I_c only | CCSD(T), [Piccardo2015] | [Muller2017] and the CDMS catalogue |
| sulfur dioxide | [Flaud1993], not read in the original | CCSD(T), Alessandrini et al., J. Chem. Theory Comput. 14, 5360 (2018) | [Lovas1978] |

An experimental structure of formaldehyde (thesis of J. Lohilahti, Oulu 2006, quoted in [Morgan2018]: C=O 1.20461 Å, C–H 1.10046 Å, H–C–H 116.72°) misses the same constants by 0.05% at most. It differs from the main reference by 0.3 mÅ in C–H. The main reference was chosen before this was known and stays; the fits are also judged by the other one.

A miss in A says little about a bond, because A may hardly depend on it or the other constants may outvote it. What matters for the fits with published corrections, which trust constants to 0.01%, is how far those constants alone would move the reference. Largest change of a bond when all species are fitted without any prior, with the weights of those fits ⟨to be recomputed with the final runs⟩:

| molecule | largest change (mÅ) |
|---|---:|
| 1,2,4-triazole | 0.71 |
| formaldehyde | 0.30 |
| furan | 0.20 |
| pyridine | 0.19 |
| acrolein, hydrazoic acid | 0.17 |
| cyclopropanone, thiophene | 0.16 |
| oxazole | 0.13 |
| thioformaldehyde | 0.10 |
| benzene, sulfur dioxide | 0.02 |

Averages are given for all and without molecules above 0.5 mÅ. That limit is the one the test molecules' own references had to meet. An earlier version of the rule used the misses above, with a limit of 0.05%, and would have left out formaldehyde, hydrazoic acid and sulfur dioxide; it was replaced after the values of both tables had been seen, and before any fit with published corrections had been run on the final data.

## Where the shared-error weights come from

For H₂CS the source prints corrections at B3LYP with a quadruple-zeta basis and at CCSD(T) [Muller2019], neither of them at a level fitted here. They differ by 0.06 to 0.10% of the constant, but equally, to within 0.001%, in every species with one heavy atom substituted. In HDCS and D₂CS the difference departs from the parent's by 0.01 to 0.03%.
From this we took an error of 0.1% common to all species and an independent one of 0.01%, or 0.03% with deuterium. The rule I_c = I_a + I_b of a planar molecule holds nearly exactly for these differences (0.0017, 0.0162 and 0.0182 uÅ² along a, b and c), so the errors of the three constants of one species are not independent, as both weightings assume. A repeat of the fits therefore uses A and B only for planar molecules.
H₂CS alone would allow an independent error of 0.001%, so results are given for that value too. The values were fixed before our corrections were compared with
published ones for the other molecules, and have not been changed since.

`s2_corrections.csv` ⟨written with the final runs⟩ holds that comparison. ⟨First four molecules, at HF: the part common to a molecule's species is 0.03–0.07% of the constant, except 0.6% for the A constant of hydrazoic acid, about twice the whole published correction of that constant (0.33%), and what is left for species without
deuterium is 0.001–0.03%.⟩

## Corrections and turned axes

The corrections are computed at the level's own minimum. If the principal axes there are turned against those of the true structure, part of the correction for A lands in B and the reverse [Esselman2026]. The programs exchange the corrections when two axes have changed places, but do not turn them by smaller angles. At HF/6-31G the *a* and *b* axes of furan are exchanged
in the parent, and for its two singly ¹³C-substituted species 41° and 33° are left after the exchange. That moves about 0.05% of the constant between A and B, five times the independent error assumed in the shared-error weights. For pyridine at HF the shift is 0.01%, at B3LYP it is 0.002% or less for every molecule. ⟨A fit with corrections computed at the shifted minimum, for furan, pyridine (the largest
turns of the axes) and thiophene (the largest shift of the minimum) at HF, will be given here.⟩ The comparison in `s2_corrections.csv` is therefore limited to molecules whose axes do not turn.

## The blind test

The list was fixed and recorded before any calculation on it (S6). A search of open sources gave 13 candidates that this project had never named; propane had been, and is therefore out.
The list holds all of them whose published equilibrium structure has every distinct bond fitted, bonds to hydrogen included, with corrections from MP2 or better, and whose constants are all free to read.
These references are less certain than those of the 19 test molecules, so means are also given without cyclopropenone and propadienylidene, whose stated uncertainty is 1 mÅ or more.

Transcribed from the sources by one reader and typed again from the page images by a second, without a difference. Uncertainty: the largest one stated for a bond, in mÅ.

| molecule | species (constants) used | structure's vibrational corrections | uncertainty (mÅ) | electronic term | note |
|---|---:|---|---:|---|---|
| cyclopentadiene [Bonah2025] | 9 (27) | CCSD(T) | 0.35, level not stated | not stated | |
| cyclopropenone [Muller2021] | 6 (17) | MP2 | 1.2 (1σ) | not stated | *A* of the ¹⁸O species was held fixed in the source, so it is not used |
| methacrylonitrile [Smith2023Thesis] | 32 (96) | CCSD(T) | 0.8 (2σ) | included | methyl rotor; one angle held at a computed value in the source; two more species, left out of the source's own structure, are not used |
| peroxyformic acid [Penocchio2015; Oldani1983] | 8 (24) | B2PLYP | 0.3, level not stated | included | O–O bond; with B3LYP corrections the source's O–H bond is 4 mÅ longer |
| propadienylidene [Gottlieb1993; Spezzano2016] | 6 (18) | CEPA-1 | 1 (authors' estimate) | not stated | *A* known to between 2 and 230 MHz of about 10⁵ |
| pyruvic acid [Ceselin2021; Penocchio2015] | 11 (33) | not stated; the constants fit B2PLYP | none printed | not stated | methyl rotor |

The class offset of O–O bonds is known to make matters worse (Table 2 of the paper), so peroxyformic acid was expected to fail at HF when the list was fixed. In the source of propadienylidene only B and C were fitted, and its corrections were printed for the parent alone.
