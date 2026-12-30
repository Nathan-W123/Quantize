# S2. Notes to the tables of references and constants

## The electronic term in the reference structures

The last column of `s2_molecules.csv` says for each reference whether its structure was fitted with the electronic term. Of the 19 test molecules 18 say so. The source of the structure of sulfur dioxide could not be read.

The main fits leave the term out, so they are not compared like with like for these molecules. The term changes A by 0.30% for thioformaldehyde, 0.22% for ozone, 0.16% for formaldehyde and less than 0.04% for the others.

A structure that includes the term should agree better with constants that include it. With the published corrections that is so for thioformaldehyde and acrolein. It is not for formaldehyde (rms deviation 0.027% without the
term, 0.085% with it) and sulfur dioxide (0.026% and 0.044%). For formaldehyde this cannot mean that the term was left out, because the source says otherwise. It is a disagreement between the structure and the constants.

## References that miss their own constants

`s2_reference_misses.csv` ⟨written with the final runs⟩ compares each measured constant, corrected with the source's own vibrational corrections and our electronic term, with the constant of the reference structure taken as rigid. Largest difference per molecule:

| molecule | species, constant | difference |
|---|---|---:|
| formaldehyde | D₂CO, A | +0.171% |
| hydrazoic acid | HN₃, A | +0.119% |
| sulfur dioxide | parent, A | +0.073% |
| thioformaldehyde | D₂CS, A | +0.029% |
| 1,2,4-triazole | [3,5-²H, 2-¹⁵N], A | +0.011% |
| the other seven | | 0.009% or less |

The fits with published corrections trust constants to 0.01%, so the first three references cannot judge them, and averages are given with and without them. The limit of 0.05% was set after these differences had been seen, and before any fit with published corrections had been run on
the final data. No molecule lies between 0.03% and 0.07%.

## Where the shared-error weights come from

For H₂CS the source prints corrections at B3LYP and at CCSD(T) [Muller2019]. They differ by 0.06 to 0.10% of the constant, but equally, to within 0.001%, in every species with one heavy atom substituted. In HDCS and D₂CS the difference departs from the parent's by 0.01 to 0.03%.
From this we took an error of 0.1% common to all species and an independent one of 0.01%, or 0.03% with deuterium. H₂CS alone would allow an independent error of 0.001%, so results are given for that value too. The values were fixed before our corrections were compared with
published ones for the other molecules, and have not been changed since.

`s2_corrections.csv` ⟨written with the final runs⟩ holds that comparison. ⟨First four molecules, at HF: the part common to a molecule's species is 0.03–0.07% of the constant, except 0.6% for the A constant of hydrazoic acid, and what is left for species without
deuterium is 0.001–0.03%.⟩
