"""Validation-molecule entry: benzene, c-C6H6 (D6h, planar, 12 atoms). Standalone; needs only numpy.

Every number below is transcribed from one downloaded source; benzene.numbers.json (same folder)
gives each one with its table, row, column and the exact text line. Built in T-132 (D-249), then
re-read independently against the source's page images (no wrong number), and added to the
held-out set in T-133 (D-251).

Source (structure AND constants, ONE paper)
-------------------------------------------
Esselman, Zdanovskaia, Owen, Stanton, Woods & McMahon, "Precise Equilibrium Structure of
Benzene", J. Am. Chem. Soc. 145, 21785 (2023), doi 10.1021/jacs.3c03109. Open copy
https://par.nsf.gov/servlets/purl/10500792 (13 pages); every number was also read off 300 dpi
page renders (pages 3, 5, 6).

Structure (r_e^SE): Table 2, row "reSE this work" (11 isotopologues; vibration-rotation and
    electron-mass corrections at CCSD(T)/cc-pCVTZ): R C-C 1.39134 (2), R C-H 1.08093 (10) A.
    Table 2 footnote b: "The statistical uncertainty for the current work is reported at the
    2σ level." D6h: the two distances are the only parameters; every angle is 120 deg by
    symmetry (Fig. 1 caption), not a fitted or printed parameter. Not used: the row "reSE this
    work (recommended)", 1.3913 (1) / 1.0809 (1), whose "(quite conservative) error bars" are
    given no level (kept as BENZENE_RE_SE_RECOMMENDED for comparison).
Ground-state constants (SPECIES, scored): Table 3, "Determined in the Current Analysis and Used
    in the reSE Structure Determination": the authors' refit of all earlier microwave
    transitions of the seven C2v asymmetric tops, S reduction, III^r, A0/B0/C0 with printed
    uncertainties (level not stated). This is the set the structure was fitted to, as for the
    thiophene and pyridine entries. Table 1's values (the cited microwave papers' own fits,
    refs 37, 55, 56) are kept as SPECIES_TABLE1 for provenance; the two sets differ by at most
    0.160 MHz (m-C6H2D4 A0), and Table 3's reproduce the paper's Table 4 inertial defects within
    0.00006 u A^2 where Table 1's miss them by up to 0.008.

Species. Only the seven C2v asymmetric tops are entries (all have A0, B0 and C0):
    C6H5D, o-C6H4D2, m-C6H4D2, 1,2,3-C6H3D3, o-C6H2D4, m-C6H2D4, C6HD5.
    LEFT OUT (LEFT_OUT below, printed values kept): the four D6h symmetric tops C6H6, C6D6,
    13C6H6, 13C6D6 (Table 1 prints one constant each; the validation loader needs all three),
    and the 13C12C5H6 / 13C12C5D6 rows the paper itself calls unsuitable (footnotes b, c).

THE MASS PARENT IS C6H5D, NOT C6H6. dev/validation_references.reference_molecule requires the
    first species to be the parent (empty subs). C6H6 cannot be a species (one constant), so
    C6H5D defines ``masses`` (D on atom 6 = H1) and every other species' subs are relative to it.
    Each species' full mass vector puts D exactly where its name says ("d_atoms" records the
    absolute positions). NORMAL_MASSES is C6H6's. Because every species is a deuterium
    substitution, the heavy-atom isotope-shift tests do not apply; the placements are settled by
    test_benzene_deuterium_placements_and_parent (dev/tests/test_validation_references.py).

Atom order: 0-5 ring carbons C1..C6 in sequence (C_i bonded to C_i+1, C6 to C1), 6-11 H1..H6
    with H_i on C_i (atom 6+i on atom i). D positions (ring numbering -> absolute indices):
        C6H5D 1 -> 6; o-C6H4D2 1,2 -> 6,7; m-C6H4D2 1,3 -> 6,8; 1,2,3-C6H3D3 -> 6,7,8;
        o-C6H2D4 1,2,3,4 -> 6,7,8,9; m-C6H2D4 1,2,3,5 -> 6,7,8,10; C6HD5 1..5 -> 6..10.
    Settled from the numbers: with each assignment the observed/rigid ratios of A, B and C
    (r_e^SE geometry, species masses) agree within 0.00033 inside every species; every other
    placement of the same number of D scatters them by >= 0.0028 (the o <-> m swaps are the
    closest), or is a symmetric top, or misses A and B by 2-6 %. The ratios themselves are
    0.9925-0.9931 (B0 about 0.7 % below the rigid r_e constant), as for pyridine and pyrimidine.
Frame: Cartesian, Angstrom, the mass parent's (C6H5D's) principal-axis system: origin at its
    centre of mass, x along the C1...C4 axis (D on +x), y in the ring plane, z normal to it.

Doubts
    * Table 1 and Table 3 uncertainties: level not stated (footnote a for Table 1).
    * The paper notes a mass-dependent (DBOC) C-H/C-D difference that makes the r_e^SE C-H about
      0.00016 A shorter than C6H6's own; the reference stays the paper's isotopically invariant
      "reSE this work" row, as for every other entry.
"""

import numpy as np

# ── Masses (u) ───────────────────────────────────────────────────────────────
# Copied from dev/monofluoro_references.py (module constants):
M_H, M_D = 1.00782503207, 2.01410177812
M_C12, M_C13 = 12.0, 13.00335483507

ELEMS = ["C"] * 6 + ["H"] * 6
ATOM_LABELS = ["C1", "C2", "C3", "C4", "C5", "C6", "H1", "H2", "H3", "H4", "H5", "H6"]
#: The normal species, C6H6 (not a scored species: one constant only).
NORMAL_MASSES = [M_C12] * 6 + [M_H] * 6
#: The MASS PARENT, C6H5D (D on atom 6 = H1): the first species (see the module docstring).
PARENT_MASSES = [M_C12] * 6 + [M_D] + [M_H] * 5

# ── Equilibrium structure (Esselman et al. 2023, Table 2, "reSE this work") ───
#: (value, uncertainty AS PRINTED, 2σ). Å. The only two parameters (D6h).
BENZENE_RE_SE = {
    "C-C": (1.39134, 0.00002),       # RC−C (Å)   1.39134 (2)
    "C-H": (1.08093, 0.00010),       # RC−H (Å)   1.08093 (10)
}
BENZENE_RE_SE_SIGMA_LEVEL = "2sigma"   # Table 2 footnote b
#: The same, halved to 1σ (arithmetic on the printed 2σ, nothing else).
BENZENE_RE_SE_1SIGMA = {k: (v, u / 2.0) for k, (v, u) in BENZENE_RE_SE.items()}
#: Same table, row "reSE this work (recommended)": level NOT stated ("quite conservative").
#: Comparison only.
BENZENE_RE_SE_RECOMMENDED = {"C-C": (1.3913, 0.0001), "C-H": (1.0809, 0.0001)}
BENZENE_RE_SE_SOURCE = (
    "r_e^SE, Esselman, Zdanovskaia, Owen, Stanton, Woods & McMahon, J. Am. Chem. Soc. 145, "
    "21785 (2023), doi 10.1021/jacs.3c03109, Table 2 'reSE this work' (11 isotopologues, "
    "CCSD(T)/cc-pCVTZ vibration-rotation and electron-mass corrections): C-C 1.39134(2), "
    "C-H 1.08093(10) A, 2-sigma (footnote b); D6h, all angles 120 deg by symmetry")


def benzene_geometry_re(r_cc, r_ch, masses=None):
    """Planar D6h benzene in this file's atom order (C1..C6, H1..H6; H_i on C_i).

    C_i (i = 0..5) at angle 60*i deg on a circle of radius r_cc (a regular hexagon's
    circumradius equals its side), H_i radially outside it at r_cc + r_ch: Then translated so the centre of mass of ``masses`` (default:
    the mass parent, C6H5D) is the origin; x is then C6H5D's a axis, y its b axis, z = 0.
    """
    a = np.radians(60.0 * np.arange(6))
    ring = np.column_stack([r_cc * np.cos(a), r_cc * np.sin(a)])
    hs = np.column_stack([(r_cc + r_ch) * np.cos(a), (r_cc + r_ch) * np.sin(a)])
    xy = np.vstack([ring, hs])
    m = np.asarray(PARENT_MASSES if masses is None else masses, dtype=float)
    xy = xy - (m[:, None] * xy).sum(0) / m.sum()
    return np.column_stack([xy, np.zeros(len(xy))])


GEOMETRY_RE = benzene_geometry_re(BENZENE_RE_SE["C-C"][0], BENZENE_RE_SE["C-H"][0])

# ── Ground-state constants ───────────────────────────────────────────────────
CONSTANTS_REDUCTION = "S reduction, III^r (Table 3, the authors' refit)"
SIGMA_LEVEL_CONSTANTS = ("not stated by the source (footnote a: 'Values and statistical "
                         "uncertainties from the most recent reference')")
#: Table 1 (the cited microwave papers' own fits), as printed: provenance only, NOT scored.
#: label, subs {atom index: mass} RELATIVE TO THE MASS PARENT C6H5D, d_atoms (the absolute D
#: positions in the full mass vector), (A0, B0, C0) MHz, decimals and uncertainties as printed.
SPECIES_TABLE1 = [
    # Table 1 'C6H5D', C2v, microwave55, A0 | B0 | C0 (MHz): 5689.144 (6) | 5323.934 (6) | 2749.674 (6)
    {"label": 'C6H5D', "subs": {}, "d_atoms": (6,),
     "abc_mhz": (5689.144, 5323.934, 2749.674), "decimals": (3, 3, 3),
     "measured_sigma_mhz": (0.006, 0.006, 0.006),
     "source": 'Esselman et al. 2023 Table 1 (microwave, ref 55: Oldani & Bauder 1984)'},
    # Table 1 'o-C6H4D2', C2v, microwave37,56, A0 | B0 | C0 (MHz): 5498.062 (4)56 | 5164.242 (4) | 2662.496 (4)
    {"label": 'o-C6H4D2', "subs": {7: M_D}, "d_atoms": (6, 7),
     "abc_mhz": (5498.062, 5164.242, 2662.496), "decimals": (3, 3, 3),
     "measured_sigma_mhz": (0.004, 0.004, 0.004),
     "source": 'Esselman et al. 2023 Table 1 (microwave, A0 cell superscript 56: Oldani et al. 1988)'},
    # Table 1 'm-C6H4D2', C2v, microwave56, A0 | B0 | C0 (MHz): 5502.669 (7) | 5152.057 (6) | 2660.358 (6)
    {"label": 'm-C6H4D2', "subs": {8: M_D}, "d_atoms": (6, 8),
     "abc_mhz": (5502.669, 5152.057, 2660.358), "decimals": (3, 3, 3),
     "measured_sigma_mhz": (0.007, 0.006, 0.006),
     "source": 'Esselman et al. 2023 Table 1 (microwave, ref 56: Oldani et al. 1988)'},
    # Table 1 '1,2,3-C6H3D3', C2v, microwave37, A0 | B0 | C0 (MHz): 5168.017 (15) | 5151.933 (6) | 2579.579 (6)
    {"label": '1,2,3-C6H3D3', "subs": {7: M_D, 8: M_D}, "d_atoms": (6, 7, 8),
     "abc_mhz": (5168.017, 5151.933, 2579.579), "decimals": (3, 3, 3),
     "measured_sigma_mhz": (0.015, 0.006, 0.006),
     "source": 'Esselman et al. 2023 Table 1 (microwave, ref 37: Kunishige et al. 2015)'},
    # Table 1 'o-C6H2D4', C2v, microwave37, A0 | B0 | C0 (MHz): 5163.715 (6) | 4846.814 (6) | 2499.792 (3)
    {"label": 'o-C6H2D4', "subs": {7: M_D, 8: M_D, 9: M_D}, "d_atoms": (6, 7, 8, 9),
     "abc_mhz": (5163.715, 4846.814, 2499.792), "decimals": (3, 3, 3),
     "measured_sigma_mhz": (0.006, 0.006, 0.003),
     "source": 'Esselman et al. 2023 Table 1 (microwave, ref 37: Kunishige et al. 2015)'},
    # Table 1 'm-C6H2D4', C2v, microwave37, A0 | B0 | C0 (MHz): 5151.99 (12) | 4850.31 (12) | 2497.90 (3)
    {"label": 'm-C6H2D4', "subs": {7: M_D, 8: M_D, 10: M_D}, "d_atoms": (6, 7, 8, 10),
     "abc_mhz": (5151.99, 4850.31, 2497.90), "decimals": (2, 2, 2),
     "measured_sigma_mhz": (0.12, 0.12, 0.03),
     "source": 'Esselman et al. 2023 Table 1 (microwave, ref 37: Kunishige et al. 2015)'},
    # Table 1 'C6HD5', C2v, microwave37, A0 | B0 | C0 (MHz): 4998.17 (15) | 4707.22 (15) | 2423.97 (6)
    {"label": 'C6HD5', "subs": {7: M_D, 8: M_D, 9: M_D, 10: M_D}, "d_atoms": (6, 7, 8, 9, 10),
     "abc_mhz": (4998.17, 4707.22, 2423.97), "decimals": (2, 2, 2),
     "measured_sigma_mhz": (0.15, 0.15, 0.06),
     "source": 'Esselman et al. 2023 Table 1 (microwave, ref 37: Kunishige et al. 2015)'},
]
#: Every species in SPECIES is scored (so no SCORED_SPECIES entry is needed).
NOT_SCORED = ()

#: SCORED: Table 3, the authors' refit, S reduction, III^r, "Used in the reSE Structure
#: Determination". Same labels / subs / d_atoms as SPECIES_TABLE1. Uncertainty level not stated.
SPECIES = [
    # Table 3 'C6H5D' A0 | B0 | C0 (MHz): 5689.1388 (78) | 5323.9345 (75) | 2749.7028 (71)   (20 lines)
    {"label": 'C6H5D', "subs": {}, "d_atoms": (6,),
     "abc_mhz": (5689.1388, 5323.9345, 2749.7028), "decimals": (4, 4, 4),
     "measured_sigma_mhz": (0.0078, 0.0075, 0.0071),
     "source": 'Esselman et al. 2023 Table 3 (refit, S reduction, IIIr), 20 lines'},
    # Table 3 'o-C6H4D2' A0 | B0 | C0 (MHz): 5498.0596 (36) | 5164.2423 (32) | 2662.4989 (27)   (21 lines)
    {"label": 'o-C6H4D2', "subs": {7: M_D}, "d_atoms": (6, 7),
     "abc_mhz": (5498.0596, 5164.2423, 2662.4989), "decimals": (4, 4, 4),
     "measured_sigma_mhz": (0.0036, 0.0032, 0.0027),
     "source": 'Esselman et al. 2023 Table 3 (refit, S reduction, IIIr), 21 lines'},
    # Table 3 'm-C6H4D2' A0 | B0 | C0 (MHz): 5502.6763 (68) | 5152.0624 (67) | 2660.3604 (66)   (20 lines)
    {"label": 'm-C6H4D2', "subs": {8: M_D}, "d_atoms": (6, 8),
     "abc_mhz": (5502.6763, 5152.0624, 2660.3604), "decimals": (4, 4, 4),
     "measured_sigma_mhz": (0.0068, 0.0067, 0.0066),
     "source": 'Esselman et al. 2023 Table 3 (refit, S reduction, IIIr), 20 lines'},
    # Table 3 '1,2,3-C6H3D3' A0 | B0 | C0 (MHz): 5168.014 (14) | 5151.939 (44) | 2579.5784 (56)   (6 lines)
    {"label": '1,2,3-C6H3D3', "subs": {7: M_D, 8: M_D}, "d_atoms": (6, 7, 8),
     "abc_mhz": (5168.014, 5151.939, 2579.5784), "decimals": (3, 3, 4),
     "measured_sigma_mhz": (0.014, 0.044, 0.0056),
     "source": 'Esselman et al. 2023 Table 3 (refit, S reduction, IIIr), 6 lines'},
    # Table 3 'o-C6H2D4' A0 | B0 | C0 (MHz): 5163.7209 (41) | 4846.829 (12) | 2499.7901 (16)   (6 lines)
    {"label": 'o-C6H2D4', "subs": {7: M_D, 8: M_D, 9: M_D}, "d_atoms": (6, 7, 8, 9),
     "abc_mhz": (5163.7209, 4846.829, 2499.7901), "decimals": (4, 3, 4),
     "measured_sigma_mhz": (0.0041, 0.012, 0.0016),
     "source": 'Esselman et al. 2023 Table 3 (refit, S reduction, IIIr), 6 lines'},
    # Table 3 'm-C6H2D4' A0 | B0 | C0 (MHz): 5151.8302 (70) | 4850.2708 (66) | 2497.91678 (65)   (4 lines)
    {"label": 'm-C6H2D4', "subs": {7: M_D, 8: M_D, 10: M_D}, "d_atoms": (6, 7, 8, 10),
     "abc_mhz": (5151.8302, 4850.2708, 2497.91678), "decimals": (4, 4, 5),
     "measured_sigma_mhz": (0.0070, 0.0066, 0.00065),
     "source": 'Esselman et al. 2023 Table 3 (refit, S reduction, IIIr), 4 lines'},
    # Table 3 'C6HD5' A0 | B0 | C0 (MHz): 4998.2780 (54) | 4707.3430 (49) | 2423.93450 (87)   (4 lines)
    {"label": 'C6HD5', "subs": {7: M_D, 8: M_D, 9: M_D, 10: M_D}, "d_atoms": (6, 7, 8, 9, 10),
     "abc_mhz": (4998.2780, 4707.3430, 2423.93450), "decimals": (4, 4, 5),
     "measured_sigma_mhz": (0.0054, 0.0049, 0.00087),
     "source": 'Esselman et al. 2023 Table 3 (refit, S reduction, IIIr), 4 lines'},
]

#: Table 1 rows NOT made species, as printed (MHz), with the reason. Provenance only.
LEFT_OUT = {
    "C6H6": ("A0 5689.212 (9) [refs 62,63]; B0, C0 not printed", "D6h symmetric top: one constant"),
    "C6D6": ("A0 4707.125 (6) [ref 62]; B0, C0 not printed", "D6h symmetric top: one constant"),
    "13C6H6": ("A0 5337.92 (6) [ref 58]; B0, C0 not printed", "D6h symmetric top: one constant"),
    "13C6D6": ("A0 4464.37 (24); B0, C0 not printed", "D6h symmetric top: one constant"),
    "13C12C5H6 (IR, ref 59)": ("5689.31 | 5568.17 | 2814.03 (no uncertainties)",
                               "footnote b: not determined directly, not suitable"),
    "13C12C5H6 (Raman, ref 6)": ("5689.474 (18) | 5568.473 (23) | 2868.6 (73)",
                                 "footnote c: large uncertainties, deviant inertial defects"),
    "13C12C5D6 (Raman, ref 6)": ("4707.541 (36) | 4624.188 (31) | 2332.0 (16)",
                                 "footnote c: large uncertainties, deviant inertial defects"),
}

# ── Entry, in the shape of dev/validation_molecules/<name>.py ────────────────
ENTRY = {
    "key": "benzene",
    "name": "Benzene",
    "formula": "c-C6H6",
    "elems": ELEMS,
    "geometry": GEOMETRY_RE,
    # The MASS PARENT, C6H5D (the first species); see the module docstring.
    "masses": np.array(PARENT_MASSES),
    "species": SPECIES,
    "structure_source": BENZENE_RE_SE_SOURCE,
    "structure_type": "r_e",
    "geometry_re_source": BENZENE_RE_SE_SOURCE,
    # Largest BOND uncertainty as the source prints it (2σ): 0.10 mA, on C-H (C-C: 0.02).
    # Halved to 1σ: 0.05 mA (dev/validation_references.ONE_SIGMA_UNCERTAINTY_MA; D-155).
    "geometry_re_uncertainty_ma": 0.1,
    "constants_source": ("Esselman et al., J. Am. Chem. Soc. 145, 21785 (2023), Table 3: the authors' "
                         "refit A0, B0, C0 of the seven C2v isotopologues, S reduction, III^r; "
                         "uncertainty level not stated"),
    "bonds": {
        "C-C": [(i, (i + 1) % 6) for i in range(6)],
        "C-H": [(i, i + 6) for i in range(6)],
    },
    # Both 120 deg by D6h symmetry, not printed parameters of the source.
    "angles": {
        "C-C-C": [((i - 1) % 6, i, (i + 1) % 6) for i in range(6)],
        "C-C-H": ([((i - 1) % 6, i, i + 6) for i in range(6)]
                  + [((i + 1) % 6, i, i + 6) for i in range(6)]),
    },
}
