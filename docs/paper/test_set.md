# The test set for the paper

The paper fits 23 molecules, and six more in the blind test. The 19 held-out molecules carry the
conclusions; the other four are also in the offsets pool and are reported apart. All are scored
against an equilibrium (r_e) structure.

## The groups

**Calibration (4 molecules).** These are in the shipped bond-offsets pool at both levels, with 32
(B3LYP) or 30 (HF) more references that no table scores:

chlorofluoromethane, ozone, vinyl fluoride and water.

Their "theory + offsets" results are in-sample, because the offsets were fitted to them.

**Dropped: no equilibrium reference (5 molecules).** Acetyl fluoride, fluoroacetylene, fluoroethane, formyl
fluoride and isocyanic acid. They left the pool when the offsets were refitted against r_e
structures only (D-493, D-497). Their 20 fits were planned as rows apart and dropped on
2 January 2027 (D-529): a miss against an r_s or effective structure is not an equilibrium error.
None of the fits had been run. The CCSD(T) minima of fluoroacetylene, formyl fluoride and
isocyanic acid stay as markers of cost.

**Held out (19 molecules).** None of these molecules is in the offsets pool:

- Ten from the earlier T-231 benchmark: aziridine, acrolein, pyridine, oxazole, furan,
  cyclopropanone, 1,2,4-triazole, pyrimidine, thiazole and thiophene.
- Five more: formaldehyde, formic acid, ketene, sulfur dioxide and thioformaldehyde.
- Three more: maleic anhydride (2 December) and benzene (4 December), both before the class offsets
  and the correlated weights became defaults, and hydrazoic acid (25 December). The table of
  dates in `si/s6_history.md` has the whole history.
- One flexible molecule, dimethyl ether, added for the paper (D-485).

`scripts/paper_benchmark.py` defines these groups (`GROUPS`, the dropped one included), and a test
checks them against the shipped pool.

## Dimethyl ether, the flexible case

Dimethyl ether has 9 atoms and two methyl rotors. It is the set's first molecule with internal
rotation, and it brings bonds no other held-out molecule has: a single sp3 C-O bond and methyl
C-H bonds.

- **Reference structure:** Vogt et al., J. Comput. Chem. 35, 2333 (2014), as quoted in Piccardo
  et al., J. Phys. Chem. A 119, 2058 (2015). It is an MP2-corrected semi-experimental structure.
  The paper prints an uncertainty of 0.2 mÅ, which we read as 1σ.
- **Constants:** 17 isotopologues from Niide & Hayashi (2003), all of them scored.
- **Limits:**
  - The same paper's B3LYP-corrected structure differs from the reference by up to 1.0 mÅ. The
    correction method, not the data, therefore sets the reference's real error.
  - We did not read how the original source treated the torsional splitting in the constants.

## Left out

**cis-1,3,5-Hexatriene (14 atoms).** We transcribed and checked it; the files are in
`candidates/`. It is left out because its central C=C bond has an uncertainty of 0.87 mÅ with no
stated level. Read at 1σ, that fails the 0.5 mÅ limit, which is the same reason pyridazine was
left out (D-462). Its SI also has a misprint: D(-C3) is missing a leading 1 in B0 and C0, so that
isotopologue would not be scored. Both molecules do serve as references for the bond offsets, through
their other bonds, whose stated uncertainties are within the limit (D-493). The decision to leave it out was taken automatically when the
question went unanswered (Q-335, D-487).

**Fluorocyclohexane (PCCP 2017) and proline (PCCP 2025).** The publisher's pages blocked
automated access, so these are not transcribed. Fluorocyclohexane's abstract quotes about 1 mÅ
accuracy, which would also fail the limit.

**Propane (Molecules 2024, open access).** It has two rotors and is a usable second flexible
case. It is not built. Because it is named here, it could not join the blind test.

## The blind test (D-516)

Six molecules that this project had never named: cyclopentadiene, cyclopropenone, methacrylonitrile, peroxyformic
acid, propadienylidene and pyruvic acid. The list was fixed on 30 December before any calculation on
them. They are run once, at the final settings, scored once, and never averaged with the 19. Their
references are described in `si/s2_notes.md`. The transcriptions (`dev/validation_molecules/`) were typed twice,
independently, and `dev/blind_references.py` keeps them out of every group and average.

## What the set does not cover

- No molecule has more than 14 atoms.
- Each molecule is treated in one known conformer; the choice between conformers is not tested.
- Dimethyl ether's methyl torsions are the only large-amplitude motion in the set.
