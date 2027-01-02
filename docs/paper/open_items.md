# What the draft still needs

Working notes, kept out of `draft.md` so that the paper itself reads clean. A mark ⟨pending⟩ in the draft
points to an item here. Nothing is written before its run exists. Brought up to date on 2 January 2027 for the cut and renumbered paper
(D-529; old and new numbers stand side by side in `si/s6_history.md`).

**In the draft already**, all from commit 9a72b86: the full data at HF and at B3LYP (Secs. 4.2, 4.4 and 4.5, Tables 8, 11 and 12), and the sparse data at HF (Sec. 4.1, Table 6).
The abstract quotes separate predicates *as run*; Sec. 3.9 names the version held in symmetry as the main one, so these numbers change when the refits exist.

| place | to fill | comes from |
|---|---|---|
| Sec. 4.1, the main question | **B3LYP results with sparse data**: Table 6, Figure 2, the text, and Table 5 at B3LYP | sparse-data runs at B3LYP, still running; `paper_figures.py sparse`, `paper_example.py` |
| Sec. 4.1 | both weightings (shared-error first); the stricter versions of separate predicates; outcome by the rule; bonds to hydrogen apart; Table 7: the 11 and 10 molecules with published corrections, with χ², averages with and without those above 0.5 mÅ | refits of the sparse runs |
| Secs. 4.1 and 4.2, S5 | **fits with held parameters** (`held_hydrogen`, `held_angles`): means beside the hybrid over the same molecules, with their numbers, for three weightings; no verdict | `paper_controls.py fit`, then `table` |
| Sec. 4.1, S5 | share fixed by the constants for all molecules; the hybrid against its expansion about the shifted minimum and against the single frequency calculation, with the largest change | refits, ablation runs |
| Sec. 4.2 | Table 8: in-symmetry version, class widths, MP2's angles, shared-error weights, matched diagonal prior, uncorrected MP2 values with tight widths; outcome by the rule beside the expected limit; repeats; Table 9 (blind test) beside the 19 | refits, blind runs |
| Figures 2 and 3 | **final drawing**, once the sparse B3LYP results and the main version of separate predicates are in | `paper_figures.py sparse` and `errors` |
| Sec. 4.3 | prior widths from the final Hessians; Table 10: t, p values of 0, 1 and 2, width factors, common angle errors, repeats, and the value if the angles follow the bonds | `paper_prior_shape.py table` |
| Sec. 4.4 | Table 11: the 95% range of a calibrated fit; Figure 4 (distribution of the ratios against the normal one) | refits |
| Sec. 4.5 | Table 12: corrections and g tensors; the hybrid beside CCSD(T) for the six of its nine molecules that have a fit (formaldehyde, hydrazoic acid, ketene, sulfur dioxide, thioformaldehyde, water; the other three were dropped and stay as markers of cost); Figure 5 | timed g-tensor runs |
| Secs. 5.1, 5.2, 6 | **discussion and conclusions** | all results |
| abstract | sparse data at B3LYP; the main version of separate predicates, with the outcome by the rule or the limits; t at both levels (about 1.7 is expected if the angles merely follow independent bond errors); one concluding sentence | all results |
| Sec. 1 | the originals of 1998–2001 and the 2006 paper, to be read in full; the functional is quoted from the 2017 review | the author, through a library |
| Sec. 1 | Demaison 2007 (Mol. Phys. 105, 3109), Sec. 4.5: said to write mixed estimation with any covariance and the augmented solution, after Bartell. Read it, then cite it beside Theil and Goldberger; Barone 2026 (read as abstract and reference list only) in full | the author, through a library |
| Sec. 2.1 | 1/λ in kelvin at both levels | run inputs |
| Figure 1 | largest correlation between a bond and an angle (0.39 so far) and between two bonds (0.20 so far) | `paper_controls.py correlations` |
| Table 2 | a column with the rms width Eq. (5) gives each kind of bond, for the 23 molecules of Sec. 3.10 (no C–S), over symmetry-keeping displacements | `paper_prior_shape.py` |
| Table 3 | number of molecules whose constants determine every bond to better than 0.1 Å | refits |
| Sec. 3.2, S2 | change when the corrections are computed at the shifted minimum: furan, thiophene, pyridine at HF | `paper_shifted_corrections.py` |
| Sec. 3.3, S2 | median data-only uncertainty of a bond, both weightings; errors of our corrections for 12 molecules (first four, HF: common part 0.03–0.07%, 0.6% for A of hydrazoic acid; 0.001–0.03% left without deuterium) | `paper_controls.py` |
| Sec. 3.5, S4 | in how many main fits the exact curvature was used | `paper_curvature.py` |
| Sec. 3.7, S5 | largest movement out of the plane; rms angle widths of the hybrid against the predicates; correlations for all molecules; real surface against its expansion for the two molecules that move most | `paper_controls.py` |
| S1 | **the sparse runs molecule by molecule**, in no file yet. The main text no longer gives single molecules with sparse data (aziridine 5.0 against 7.8 mÅ, pyridine 1.6 against 4.4; HF, single substitution, class offsets), so they must stand here; the script returns both from the finished runs | `paper_results.py <thin> docs/paper/si s1_sparse`, once the sparse B3LYP runs and the refits are in |
| S1 | its other files, none of them written yet: every fit, every bond, every target; the correlations of each prior (printed by molecule, not yet a file); the prior's widths for the test molecules (no script lists them by molecule) | `paper_results.py`, `paper_targets.py`, `paper_controls.py correlations` |
| S1, S5 | the curve over σₓ for both priors, both weightings; perhaps a figure in the SI | `paper_controls.py table` |
| Sec. 3.8, S2 | how far the constants alone move the reference's bonds | `paper_controls.py corrections` |
| S5, the simulations | expected limits and chances from the real Hessians, single substitution included | `paper_controls.py power` |
| Table S5.5 | the same with calculated force fields; PBE0 repeat | `paper_prior_shape.py` |
| S1, S2 | the five dropped molecules are still rows of `s2_molecules.csv` and `s2_constants.csv`, and `paper_results.py` will list their theory minima in S1: leave them out of the final files, or keep the note in S2 | `paper_si.py`, `paper_results.py` |
| Sec. 3.9 | the sentence on outside review, if one happens | the author |
| title page | the affiliation is "Independent researcher" for now (the author, 31 December); confirm before submission | the author |
| Data availability | repository address, archive DOI, analysis commit; repeat the clean installation at these commits (an earlier one reproduced two stored results to the last digit) | the author; final commit |
| Use of AI tools | model versions, period of use; that the author directed the work, confirmed the comparison rules, exclusions and interpretation, checked results and references and takes full responsibility: to be signed only when true; the journal's policy decides wording and place | the author |
| Conflicts of interest | confirm "none" | the author |
| all figures | Chart 1 and Figures 1 to 5 are placed in the Google Doc by hand: the connector cannot insert local images | `paper_figures.py` |
| before submission | choose the journal (J. Chem. Phys., REVTeX; or J. Phys. Chem. A, achemso) and set the text in its template; a read by a rotational spectroscopist is advised | the author |
