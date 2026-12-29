"""Validation set: molecules no calibration in this repository has seen.

The nine benchmark molecules (dev.monofluoro_references) are the ones every
default was tuned on, and the calibration-only references
(dev.monofluoro_references.CALIBRATION_ONLY) feed the bond-class offsets. A score on them is partly a score of the tuning. These
molecules are held out of both: nothing is fitted to them, they are not in the
offsets pool, and the benchmark scores them in a results file of its own
(``scripts/accuracy_upgrades_benchmark.py scored=validation``), so the existing
table cannot change by adding them (decisions D-154).

Every molecule has a semi-experimental equilibrium structure (r_e^SE) with a
stated uncertainty, so the score measures the engine against the quantity it
targets rather than an r_s or r_0 yardstick, plus the ground-state A0, B0, C0
of several isotopologues with their stated uncertainties.

    formaldehyde      H2CO   r_e^SE, Penocchio et al. 2016             6 species
    thioformaldehyde  H2CS   r_e^SE, Muller et al. 2019                8 species
    ketene            H2CCO  r_e^SE, Smith et al. 2023                16 species
    sulfur_dioxide    SO2    r_e, Flaud & Lafferty 1993 via Demaison   3 species
    pyrimidine        C4H4N2 r_e^SE, Heim et al. 2020                 16 species
    thiophene         C4H4S  r_e^SE, Esselman et al. 2025;            24 species
                             constants Orr et al. 2021
    thiazole          C3H3NS r_e^SE, Esselman et al. 2021             24 species
    formic_acid       HCOOH  r_e^SE, Demaison et al. 2007 via         11 species
                             Piccardo et al. 2015 (constants: its SI)
    aziridine         C2H5N  r_e^SE, Csaszar et al. 2015 via           7 species
                             Piccardo et al. 2015 (constants: its SI)
    acrolein          C3H4O  r_e^SE, Piccardo et al. 2015 (CCSD(T)     9 species
                             corrections; constants: its SI)
    maleic_anhydride  C4H2O3 r_e^SE, Vogt et al. 2011 via            10 species
                             Piccardo et al. 2015 (constants: its SI)
    pyridine          C5H5N  r_e^SE, Zdanovskaia et al. 2025         27 of 32 species
    benzene           C6H6   r_e^SE, Esselman et al. 2023          7 species
                             (constants: its Table 3 refit)
    furan             C4H4O  r_e^SE, Mehalko et al. 2026            44 species
    cyclopropanone    C3H4O  r_e^SE, Styers et al. 2026             10 species
    triazole_124      C2H3N3 r_e^SE, Bunn et al. 2022           25 of 26 species
    oxazole           C3H3NO r_e^SE, Esselman et al. 2026         27 of 30 species
    hydrazoic_acid    HN3    r_e^SE, Owen et al. 2022 (constants:     14 species
                             Owen 2022 thesis, Amberger 2015 thesis)

The numbers live in dev/validation_molecules/<name>.py, transcribed from
downloaded sources, with <name>.numbers.json beside each giving the table, row,
column and exact source line of every number. Independent re-reads against
their own downloads found no transcription discrepancy; two found that the
shared M_O18 is 1.4e-6 u above the current NIST value, which is kept (D-156).

Conventions decided here, not in the sources
--------------------------------------------
* The reference bar (RE_REFERENCE_MAX_UNCERTAINTY_MA, 0.5 mA) is read at
  1-sigma, as the existing references quote it. A source that quotes 2-sigma is
  halved: ketene's 0.69 mA becomes 0.345, pyrimidine's 0.45 becomes 0.225,
  thiophene's 0.3 becomes 0.15 (D-155). The entry modules keep the
  figure as printed; the conversion is in ONE_SIGMA_UNCERTAINTY_MA below.
* Sulfur dioxide is scored on its three species with fitted, stated-sigma
  constants (32S, 33S, 34S16O2). The other 16 ground-state species in its
  source are Kivelson-Wilson determinable constants printed without
  uncertainties; they stay in the entry module but are not scored (D-155).
  Formaldehyde's HDCO and D2CO also lack a printed sigma, but they are modern
  S-reduction fits of the same kind as the other species, so they are kept and
  floored at their quoted precision like any constant without a stated sigma.
* Thiophene's 2025 study prints its constants without uncertainties, so its
  entry scores the same group's 2021 S-reduced constants, which print them,
  for the 24 species that study's structure used (D-158).
* Thiazole and trans-formic acid were added later (D-213), to widen what the
  set covers: thiazole's ring C=N, C-N and two different C-S bonds, and
  formic acid's O-H and single C-O, which no other held-out molecule has.
  Formic acid's reference is the least certain in the set: its printed (1)
  is 0.1 mA, but the same paper's B3LYP-corrected r_e^SE differs from it by
  up to 1.1 mA (C-O), so the correction method, not the data, sets its error.
  Aziridine (D-213 too) adds N-H, single C-N and sp3 C-C/C-H; its reference
  has the same limit (1.3 mA on C-N between the two corrections), and of its
  eight transcribed species 15ND is not scored: its printed A0 is larger
  than ND's, which adding mass cannot do.
  s-trans-Acrolein (D-213) adds a conjugated single C-C bond; its reference
  is CCSD(T)-corrected and within 0.6 mA of the B3LYP-corrected one.
* Maleic anhydride (D-225, T-120) adds an anhydride ring: a ring C-O between
  two carbonyls. Its reference is Vogt et al.'s MP2-corrected r_e^SE as
  Piccardo et al. quote it, printed (5) on two bonds with no stated level,
  read at 1-sigma like formic acid's and aziridine's: 0.5 mA, on the bar.
  The SI labels its species in furan-2,5-dione numbering, settled from the
  numbers (the entry's docstring); its ground-state inertial defects are
  slightly negative, as acrolein's.
* Pyridine (D-225, T-120): 32 isotopologues, CCSD(T)-corrected with
  electron-mass corrections, 2-sigma (2) on four bonds, so 0.1 mA at 1-sigma.
  Five species are not scored: the five whose constants the authors' own fit
  gave zero weight (A and B of [3-2H, 2-13C], [3-2H, 3-13C],
  [2,3,4,5,6-2H, 4-13C] and [2,3,4,5,6-2H, 15N], whose A0 < B0; A of [2,5-2H]).
  Its ortho and meta 13C sit closer in the heavy-atom shift test than any
  earlier pair (wrong site 0.088 points), so that test's line is 0.075.
* Benzene (D-251, T-133; built and tested out of sample in T-132, D-249):
  CCSD(T)-corrected with electron-mass corrections, 2-sigma (2) on C-C and
  (10) on C-H, so 0.05 mA at 1-sigma. Its seven species are the C2v
  deuterated asymmetric tops with the authors' refit constants (Table 3, the
  set the structure used); the four D6h tops print one constant each and are
  left out. The mass parent is therefore C6H5D, not C6H6, and every species
  is a deuterium substitution, so the heavy-atom shift tests do not apply;
  the D placements are settled by observed/rigid ratios instead.
* Furan, cyclopropanone and 1H-1,2,4-triazole (D-305, T-160) were added to
  test the "spread" correlated-floor placement on molecules it had never
  been run on. All three are CCSD(T)/cc-pCVTZ-corrected with 2-sigma
  printed uncertainties. Furan (44 species, all used by its fit) adds the
  ring C-O of an aromatic five-ring; its dependent R C3-C4 rebuilds 0.14 mA
  above its print from the rounded inputs (the unrounded fit reproduces it).
  Cyclopropanone (10 species) adds a strained three-ring and a C=O on it;
  it is nonplanar (the CH2 groups straddle the ring plane), and its cis and
  trans [2,3-2H] are told apart by the sign of their A-constant differences.
  1H-1,2,4-triazole (26 species) adds N-N and N-H in a ring; [1,3-2H] is
  not scored (the authors left it out of their fit), and the paper's 3/5
  labels on deuterium are swapped against its own structure and its own
  computed constants (its 13C and 15N labels are not): [3-2H] carries D on
  C5's hydrogen, which the entry's docstring sets out.
* 1,3-Oxazole (D-312, T-163) was added to test the level-difference error
  model on a molecule that played no part in choosing it. Its recommended
  r_e^SE (30 isotopologues, CCSD(T)/cc-pCVTZ corrections at the initial
  r_e^SE geometry, 2-sigma) moves R C2-N 0.6 mA from the paper's initial
  column. Three species whose A and B the authors' fit left out are not
  scored (27 of 30).
* Hydrazoic acid (an independent re-read found 0 wrong values) adds the set's first
  N=N and N#N bonds (the N-N class, which triazole's ring N-N also has),
  on a four-atom molecule with a very large A (611 GHz). Its r_e^SE (14
  isotopologues, CCSD(T)/cc-pCV5Z vibration-rotation AND electron-mass
  corrections, 2-sigma, 0.28 mA at 1-sigma) is scored on the constants its
  fit used: determinable constants averaged over the A and S reductions
  (Owen's thesis Table 2.6), with the S-reduced fits' sigmas (Amberger's
  thesis). They sit 0.43-0.81 MHz above the S-reduced B0, C0: the DJK
  terms of the determinable-constant formulas. The source's printed B_e
  rows add the electron-mass term that its equation and its structure
  subtract; the entry's docstring sets out the evidence.
* Dimethyl ether (D-485, T-238) is the set's first molecule with internal
  rotors: two methyl tops on one oxygen. It adds sp3 C-O and methyl C-H,
  bond kinds no held-out molecule had. Its reference is Vogt et al.'s
  MP2-corrected r_e^SE as Piccardo et al. quote it, (2)-(20) in the last
  digit with no stated level, read at 1-sigma like aziridine's: 0.2 mA. As
  for formic acid and aziridine, the same paper's B3LYP-corrected fit
  differs by up to 1.0 mA (C-Hplane), so the correction method sets its
  real error. All 17 species are scored. Its vibrational corrections reach
  1.52% on B, which the source's own correction column also gives, so the
  rigid-constants test allows 1.6% for it alone.
"""

from __future__ import annotations

import numpy as np

from dev.monofluoro_references import Isotopologue, ReferenceMolecule
from dev.validation_molecules import (
    acrolein,
    aziridine,
    benzene,
    cyclopropanone,
    formaldehyde,
    formic_acid,
    furan,
    ketene,
    maleic_anhydride,
    pyridine,
    pyrimidine,
    sulfur_dioxide,
    thiazole,
    thioformaldehyde,
    thiophene,
    triazole_124,
    oxazole,
    hydrazoic_acid,
    dimethyl_ether,
)

#: The entry modules, in the order the set is reported.
ENTRY_MODULES = (formaldehyde, thioformaldehyde, ketene, sulfur_dioxide, pyrimidine,
                 thiophene, thiazole, formic_acid, aziridine, acrolein, maleic_anhydride,
                 pyridine, benzene, furan, cyclopropanone, triazole_124, oxazole,
                 hydrazoic_acid, dimethyl_ether)

#: The raw entries, with everything the ReferenceMolecule leaves out: each
#: species' source and note, and a second equilibrium structure where the
#: sources give one (formaldehyde's purely experimental r_e, ketene's 1995 one,
#: pyrimidine's two other r_e^SE columns, thiophene's 2021 structure and its
#: 2025 constants, SPECIES in its module).
ENTRIES = {m.ENTRY["key"]: m.ENTRY for m in ENTRY_MODULES}

#: 1-sigma bond uncertainty (mA) where the source quotes another level (D-155).
ONE_SIGMA_UNCERTAINTY_MA = {
    # Smith et al. 2023 Table IV, r(C-C) 1.31218(69) A, 2-sigma as the
    # abstract states.
    "ketene": 0.345,
    # Heim et al. 2020 Table IV, r(C4-C5) 1.38675(45) A, 2-sigma (footnote c,
    # abstract, Fig. 5 caption). The cross-ring C2...C5 parameter, 0.52 mA at
    # 2-sigma, is not a bond and not scored.
    "pyrimidine": 0.225,
    # Esselman et al. 2025 Table IV, r(C3-C4) 1.4222(3) A (a dependent
    # parameter; the largest independent one is r(C2-C3), 0.2), 2-sigma
    # (footnote c).
    "thiophene": 0.15,
    # Esselman et al. 2021 Table IV, r(C2-N3) 1.30062(90) A (a dependent
    # parameter; the largest independent one is r(C4-C5), 0.48), 2-sigma
    # (text: "2σ statistical uncertainties of ≤0.0009 Å").
    "thiazole": 0.45,
    # Zdanovskaia et al. 2025 Table 4, (2) on R C4-H, C2-C3, C3-C4 and the
    # dependent N-C2, 2-sigma (abstract, Fig. 4 caption, SI Table S34
    # footnote a); the fit's own largest 1-sigma is 0.098 mA.
    "pyridine": 0.1,
    # Esselman et al. 2023 Table 2, r_e^SE this work, R(C-H) 1.08093(10) A
    # (C-C 1.39134(2)), 2-sigma (footnote b).
    "benzene": 0.05,
    # Mehalko et al. 2026 Table 4, R C3-C4 1.4331(3) A (dependent; the
    # largest independent bond figure is (2)), 2-sigma (footnote c).
    "furan": 0.15,
    # Styers et al. 2026 Table 3, r(C1-O) 1.19630(35) A, 2-sigma (footnote a,
    # Fig. 7 caption).
    "cyclopropanone": 0.175,
    # Bunn et al. 2022 Table 6, r(C3-N2) 1.3208(9) A, 2-sigma (Fig. 6
    # caption, text p. 8205, abstract).
    "triazole_124": 0.45,
    # Esselman et al. 2026 Table 5, reSE(final) (recommended), bonds (2) or
    # (1), 2-sigma (Fig. 9 and 10 captions, text: "2σ uncertainties of
    # 0.0001 Å or 0.0002 Å").
    "oxazole": 0.1,
    # Owen et al. 2022 Table III, cc-pCV5Z, R(N2-N3) 1.130 68(56) A, 2-sigma
    # (Fig. 2 caption: "with 2σ statistical uncertainties"; abstract and
    # conclusions: "statistical uncertainties (2σ)").
    "hydrazoic_acid": 0.28,
}

#: Species scored, by label, where not every transcribed species is (D-155).
SCORED_SPECIES = {
    "sulfur_dioxide": ("32S16O2", "33S16O2", "34S16O2"),
    "aziridine": tuple(s["label"] for s in aziridine.SPECIES
                       if s["label"] not in aziridine.NOT_SCORED),
    "pyridine": tuple(s["label"] for s in pyridine.SPECIES
                      if s["label"] not in pyridine.NOT_SCORED),
    "triazole_124": tuple(s["label"] for s in triazole_124.SPECIES
                          if s["label"] not in triazole_124.NOT_SCORED),
}


def _isotopologue(sp: dict) -> Isotopologue:
    sigma = sp.get("measured_sigma_mhz")
    return Isotopologue(
        label=str(sp["label"]),
        subs={int(i): float(m) for i, m in sp["subs"].items()},
        abc_mhz=tuple(float(v) for v in sp["abc_mhz"]),
        decimals=tuple(int(d) for d in sp["decimals"]),
        measured_sigma_mhz=None if sigma is None else tuple(float(s) for s in sigma),
    )


def reference_molecule(entry: dict) -> ReferenceMolecule:
    """The ReferenceMolecule for one entry, with this module's conventions."""
    key = entry["key"]
    species = list(entry["species"])
    keep = SCORED_SPECIES.get(key)
    if keep is not None:
        by_label = {sp["label"]: sp for sp in species}
        missing = [lbl for lbl in keep if lbl not in by_label]
        if missing:
            raise KeyError(f"{key}: scored species not in the entry: {missing}")
        species = [by_label[lbl] for lbl in keep]
    if species[0]["subs"]:
        raise ValueError(f"{key}: the first species must be the parent")
    return ReferenceMolecule(
        key=key,
        name=entry["name"],
        formula=entry["formula"],
        elems=list(entry["elems"]),
        geometry=np.asarray(entry["geometry"], dtype=float),
        masses=np.asarray(entry["masses"], dtype=float),
        species=[_isotopologue(sp) for sp in species],
        structure_source=entry["structure_source"],
        constants_source=entry["constants_source"],
        structure_type=entry["structure_type"],
        geometry_re_uncertainty_ma=ONE_SIGMA_UNCERTAINTY_MA.get(
            key, entry["geometry_re_uncertainty_ma"]),
        bonds={k: [tuple(p) for p in v] for k, v in entry["bonds"].items()},
        angles={k: [tuple(t) for t in v] for k, v in entry["angles"].items()},
    )


FORMALDEHYDE = reference_molecule(formaldehyde.ENTRY)
THIOFORMALDEHYDE = reference_molecule(thioformaldehyde.ENTRY)
KETENE = reference_molecule(ketene.ENTRY)
SULFUR_DIOXIDE = reference_molecule(sulfur_dioxide.ENTRY)
PYRIMIDINE = reference_molecule(pyrimidine.ENTRY)
THIOPHENE = reference_molecule(thiophene.ENTRY)
THIAZOLE = reference_molecule(thiazole.ENTRY)
FORMIC_ACID = reference_molecule(formic_acid.ENTRY)
AZIRIDINE = reference_molecule(aziridine.ENTRY)
ACROLEIN = reference_molecule(acrolein.ENTRY)
MALEIC_ANHYDRIDE = reference_molecule(maleic_anhydride.ENTRY)
PYRIDINE = reference_molecule(pyridine.ENTRY)
BENZENE = reference_molecule(benzene.ENTRY)
FURAN = reference_molecule(furan.ENTRY)
CYCLOPROPANONE = reference_molecule(cyclopropanone.ENTRY)
TRIAZOLE_124 = reference_molecule(triazole_124.ENTRY)
OXAZOLE = reference_molecule(oxazole.ENTRY)
HYDRAZOIC_ACID = reference_molecule(hydrazoic_acid.ENTRY)
DIMETHYL_ETHER = reference_molecule(dimethyl_ether.ENTRY)

#: The validation set, in report order. Never pooled into the offsets.
VALIDATION_SET = [FORMALDEHYDE, THIOFORMALDEHYDE, KETENE, SULFUR_DIOXIDE, PYRIMIDINE,
                  THIOPHENE, THIAZOLE, FORMIC_ACID, AZIRIDINE, ACROLEIN, MALEIC_ANHYDRIDE,
                  PYRIDINE, BENZENE, FURAN, CYCLOPROPANONE, TRIAZOLE_124, OXAZOLE,
                  HYDRAZOIC_ACID, DIMETHYL_ETHER]
