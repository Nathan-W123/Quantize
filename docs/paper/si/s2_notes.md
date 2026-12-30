# S2. Notes to the tables of references and constants

## The electronic term in the reference structures

The last column of `s2_molecules.csv` says for each reference whether its structure was fitted with the electronic term. Of the 19 test molecules 18 say so. The source of the structure of sulfur dioxide could not be read.

The fits include the term, from g tensors computed at B3LYP/6-31G(d) for every species (`docs/paper/electronic_g.json`). It changes A by 0.30% for thioformaldehyde, 0.22% for ozone, 0.16% for formaldehyde and less than 0.04% for the others. For HDCS and D₂CS the source of the H₂CS constants
prints 585 and 423 MHz [Muller2019], where our g tensors give 416 and 217 MHz. The printed values fall with A itself; ΔB_el = −(m_e/m_p) g B with g proportional to B falls with its square. We use our own.

A structure that includes the term should agree better with constants that include it. With the published corrections that is so for thioformaldehyde and acrolein. It is not for formaldehyde (rms deviation 0.027% without the
term, 0.085% with it) and sulfur dioxide (0.026% and 0.044%); the next section gives the likely reason.

## References that miss their own constants

`s2_reference_misses.csv` ⟨written with the final runs⟩ compares each measured constant, corrected with published CCSD(T) vibrational corrections and our electronic term, with the constant of the reference structure taken as rigid. Largest difference per molecule:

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

The fits with published corrections trust constants to 0.01%, so the first three references cannot judge them, and averages are given with and without them. The limit of 0.05% was set after these differences had been seen, and before any fit with published corrections had been run on
the final data. No molecule lies between 0.03% and 0.07%.

## Where the shared-error weights come from

For H₂CS the source prints corrections at B3LYP and at CCSD(T) [Muller2019]. They differ by 0.06 to 0.10% of the constant, but equally, to within 0.001%, in every species with one heavy atom substituted. In HDCS and D₂CS the difference departs from the parent's by 0.01 to 0.03%.
From this we took an error of 0.1% common to all species and an independent one of 0.01%, or 0.03% with deuterium. The rule I_c = I_a + I_b of a planar molecule holds nearly exactly for these differences (0.0017, 0.0162 and 0.0182 uÅ² along a, b and c), so the errors of the three constants of one species are not independent, as both weightings assume. A repeat of the fits therefore uses A and B only for planar molecules.
H₂CS alone would allow an independent error of 0.001%, so results are given for that value too. The values were fixed before our corrections were compared with
published ones for the other molecules, and have not been changed since.

`s2_corrections.csv` ⟨written with the final runs⟩ holds that comparison. ⟨First four molecules, at HF: the part common to a molecule's species is 0.03–0.07% of the constant, except 0.6% for the A constant of hydrazoic acid, and what is left for species without
deuterium is 0.001–0.03%.⟩

## Corrections and turned axes

The corrections are computed at the level's own minimum. If the principal axes there are turned against those of the true structure, part of the correction for A lands in B and the reverse [Esselman2026]. The programs exchange the corrections when two axes have changed places, but do not turn them by smaller angles. At HF/6-31G the *a* and *b* axes of furan are exchanged
in the parent, and for its two singly ¹³C-substituted species 41° and 33° are left after the exchange. That moves about 0.05% of the constant between A and B, five times the independent error assumed in the shared-error weights. For pyridine at HF the shift is 0.01%, at B3LYP it is 0.002% or less for every molecule. ⟨A fit with corrections computed at the shifted minimum, for furan at HF
and two other molecules, will be given here.⟩ The comparison in `s2_corrections.csv` is therefore limited to molecules whose axes do not turn.
