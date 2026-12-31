# What the draft still needs

Working notes taken out of `draft.md` on 31 December 2026, so that the paper itself reads clean. A mark ⟨pending⟩ in the draft
points to an item here. Nothing is written before its run exists.

**Filled on 31 December (HF, full data, commit 9a72b86):** abstract, Table 2 (MP2 rows), Table 8 (HF columns), Sec. 4.2 (HF), Table 11 (HF), Table 12 (HF).
**Filled on 31 December (B3LYP, full data, same commit, read at 05:36 UTC after all 46 fits had finished):** abstract, Table 8, Sec. 4.2, Table 11, Table 12 with the text of Secs. 4.5 and 4.6.
**Filled on 31 December (HF, sparse data, same commit, read at 08:23 UTC after all 90 HF files had finished):** abstract, Table 6 (HF columns), Sec. 4.1 (HF).
The abstract quotes separate predicates *as run*; Sec. 3.9 says it quotes the main version (held in symmetry), so these two numbers change when the refits exist.

| place | to fill | comes from |
|---|---|---|
| title page | the affiliation is "Independent researcher" for now (the author, 31 December); confirm before submission | the author |
| abstract | the main version of separate predicates; outcome by the rule or the limits excluded in the main and in every version; the difference when only correlations differ; t at both levels with intervals (about 1.7 is expected if the angles merely follow independent bond errors); singly substituted species, parent alone; errors over stated standard deviations at both levels; one concluding sentence | all runs |
| Sec. 1 | the originals of 1998–2001 and the 2006 paper, to be read in full; the functional is quoted from the 2017 review | the author, through a library |
| Sec. 1 | Demaison 2007 (Mol. Phys. 105, 3109), Sec. 4.5: said to write mixed estimation with any covariance and the augmented solution, after Bartell. Read it, then cite it beside Theil and Goldberger; Barone 2026 (read as abstract and reference list only) in full | the author, through a library |
| Sec. 2.1 | 1/λ in kelvin at both levels | run inputs |
| Fig. 1 | largest correlation between a bond and an angle (0.39 so far) and between two bonds (0.20 so far) | `paper_controls.py correlations` |
| Table 1 | number of molecules whose constants determine every bond to better than 0.1 Å | refits |
| Sec. 3.2 | change when the corrections are computed at the shifted minimum: furan, thiophene, pyridine at HF | `paper_shifted_corrections.py` |
| Sec. 3.3 | median data-only uncertainty of a bond, both weightings; errors of our corrections for 12 molecules (first four, HF: common part 0.03–0.07%, 0.6% for A of hydrazoic acid; 0.001–0.03% left without deuterium) | `paper_controls.py` |
| Table 3 | a column with the rms width Eq. (5) gives each kind of bond, for the 23 molecules of Sec. 3.10 (no C–S), over symmetry-keeping displacements | `paper_prior_shape.py` |
| Sec. 3.5 | in how many main fits the exact curvature was used | run files |
| Sec. 3.7 | largest movement out of the plane; rms angle widths of the hybrid against the predicates; correlations for all molecules; real surface against its expansion for the two molecules that move most | `paper_controls.py` |
| Sec. 3.7, S1 | the curve over σₓ for both priors, both weightings; perhaps a figure in the SI | `paper_controls.py table` |
| Sec. 3.8 | how far the constants alone move the reference's bonds | `paper_controls.py corrections` |
| Sec. 3.9 | expected limits and chances from the real Hessians, single substitution included; the sentence on outside review, if one happens | `paper_controls.py power` |
| Table 5 | the same with calculated force fields; PBE0 repeat | `paper_prior_shape.py` |
| Sec. 4.1, the main question | Table 6 for B3LYP; Figure 2; both weightings; the stricter versions of separate predicates; bonds to hydrogen apart; Table 7: the 11 and 10 molecules with published corrections, with χ², averages with and without those above 0.5 mÅ | sparse-data runs |
| Sec. 4.2 | Figure 3 (bond error of each molecule); Table 8: in-symmetry version, class widths, MP2's angles, shared-error weights, matched diagonal prior, uncorrected MP2 values with tight widths; outcome by the rule beside the expected limit; molecules the hybrid loses on; repeats; Table 9 (blind test) beside the 19 | refits, blind runs |
| Sec. 4.3 | prior widths from the final Hessians; Table 10: t, p values of 0, 1 and 2, width factors, common angle errors, repeats, and the value if the angles follow the bonds | `paper_prior_shape.py table` |
| Sec. 4.4 | share fixed by the constants for all molecules; the hybrid against its expansion about the shifted minimum and against the single frequency calculation, with the largest change | ablation runs |
| Sec. 4.5 | Table 11: the 95% range of a calibrated fit; earlier values; Figure 4 (distribution of the ratios against the normal one) | refits |
| Sec. 4.6 | Table 12: corrections and g tensors; the same nine molecules with CCSD(T); Figure 5 | timed g-tensor runs |
| Secs. 5.1, 5.2, 6 | discussion and conclusions | all results |
| Data availability | repository address, archive DOI, analysis commit; repeat the clean installation at these commits (an earlier one reproduced two stored results to the last digit) | the author; final commit |
| Use of AI tools | model versions, period of use; that the author directed the work, confirmed the comparison rules, exclusions and interpretation, checked results and references and takes full responsibility: to be signed only when true; the journal's policy decides wording and place | the author |
| Conflicts of interest | confirm "none" | the author |
| all figures | Figures 1 to 5 are placed in the Google Doc by hand: the connector cannot insert local images | `paper_figures.py` |
| before submission | choose the journal (J. Chem. Phys., REVTeX; or J. Phys. Chem. A, achemso) and set the text in its template; a read by a rotational spectroscopist is advised | the author |
