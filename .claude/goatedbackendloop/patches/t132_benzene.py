"""Validation-molecule entry (SCRATCH, T-132): benzene, c-C6H6 (D6h, planar, 12 atoms).

ENTRY needs only numpy; BENZENE (bottom of the file) needs dev.monofluoro_references, i.e.
/home/user/Quantize on sys.path. Every number below is transcribed from ONE downloaded source;
benzene.numbers.json (same folder) gives each one with its table, row, column and the exact
text line; check_benzene.py runs the checks and writes check_output.txt.

Source (structure AND constants, ONE paper)
-------------------------------------------
Esselman, Zdanovskaia, Owen, Stanton, Woods & McMahon, "Precise Equilibrium Structure of
Benzene", J. Am. Chem. Soc. 145, 21785 (2023), doi 10.1021/jacs.3c03109. Open copy
https://par.nsf.gov/servlets/purl/10500792 (local t129/src_A/par_10500792/paper.pdf, 13 pages;
text extract t129/check/paper.txt). Every number was also read off the 300 dpi page renders
(pdftoppm, pages 3, 5, 6): they print what the text layer says.

Structure (r_e^SE): Table 2, row "reSE this work" (11 isotopologues; vibration-rotation and
    electron-mass corrections at CCSD(T)/cc-pCVTZ): R C-C 1.39134 (2), R C-H 1.08093 (10) A.
    Table 2 footnote b: "The statistical uncertainty for the current work is reported at the
    2σ level." D6h: the two distances are the only parameters; every angle is 120 deg by
    symmetry (Fig. 1 caption), not a fitted or printed parameter.
    NOT used: the row "reSE this work (recommended)", 1.3913 (1) / 1.0809 (1), whose "(quite
    conservative) error bars" (conclusion) are not given a level and are "attributed in large
    part to systematic deficiencies of the reSE arising from neglect of the mass-dependent
    adiabatic correction" (the text puts that effect at "no more than about 0.000 2 Å" for
    C-H). The calibration-only reference t125/aroref2.py takes the same 1.39134 / 1.08093 but
    the recommended row's 0.1 mA as its uncertainty.
Ground-state constants: Table 1 'Benzene Isotopologues: Molecular Symmetry, Experimental
    Rotational Constants, and Method of Observation', columns A0, B0, C0 (MHz), the seven C2v
    rows, exactly as printed. Footnote a: "Values and statistical uncertainties from the most
    recent reference." The CONFIDENCE LEVEL of the parenthesised uncertainties is NOT STATED;
    they are stored as printed. Table 1 states no reduction or representation either (the
    values are the cited microwave papers' own: C6H5D ref 55, Oldani & Bauder 1984; o- and
    m-C6H4D2 ref 56, Oldani et al. 1988 (the o-C6H4D2 A0 cell carries superscript 56 although
    its method column cites 37,56); the four others ref 37, Kunishige et al. 2015).

    THE STRUCTURE DID NOT USE THESE: Table 2 footnote c, "All previously available microwave
    transitions for asymmetric-top isotopologues were refit (vide infra) to obtain more
    accurate rotational constants"; the refit S-reduced (III^r) A0, B0, C0 are Table 3
    ("Determined in the Current Analysis and Used in the reSE Structure Determination"),
    kept below as SPECIES_TABLE3_REFIT (same labels and subs). The two sets differ by at most
    0.160 MHz (m-C6H2D4 A0), 0.029 MHz on C6H5D C0 (about 5 of Table 1's printed units). The
    task named Table 1; the repository's thiophene/pyridine choice (the S-reduced constants
    the structure used, with printed uncertainties) would point to Table 3: swapping is
    ENTRY["species"] = SPECIES_TABLE3_REFIT.

Species. Only the seven C2v asymmetric tops are entries (all have A0, B0 and C0):
    C6H5D, o-C6H4D2, m-C6H4D2, 1,2,3-C6H3D3, o-C6H2D4, m-C6H2D4, C6HD5.
    LEFT OUT (LEFT_OUT below, printed values kept for provenance):
    * the four D6h symmetric tops C6H6, C6D6, 13C6H6, 13C6D6: Table 1 prints ONE constant each
      (in the A0 column; text: "only a single independent rotational constant (A0 = B0 ≈ 2C0)
      ... thus only a single constant (A0) is displayed"). No existing validation entry has a
      species with fewer than three constants, and dev/validation_references._isotopologue
      calls float() on every abc_mhz item, so a None constant cannot pass through it (the
      Isotopologue dataclass itself documents None for an undetermined constant and
      build_isotopologues honours component_indices, but the validation path does not).
    * 13C12C5H6 (IR, ref 59; footnote b: "not determined directly and are thus not suitable
      for inclusion in a structure determination") and 13C12C5H6 / 13C12C5D6 (Raman, ref 6;
      footnote c: "relatively large" uncertainties and inertial defects that "deviate
      substantially": "not suitable for inclusion in a structure determination").

THE MASS PARENT IS C6H5D, NOT C6H6. dev/validation_references.reference_molecule requires the
    first species to be the parent (empty subs), and ReferenceMolecule.b0_mhz / masses mean the
    first species. C6H6 cannot be a species (one constant), so the lightest species with all
    three constants, C6H5D, defines ``masses`` (D on atom 6 = H1) and every other species'
    subs are relative to it. The FULL mass vector of each species (sp.masses(parent)) puts D
    exactly where its name says; "d_atoms" in each species records those absolute positions.
    NORMAL_MASSES is C6H6's, for anything that needs the normal species' masses.

Atom order (= t125/aroref2.py geometry() and the cached theory minima
    t130/root/output/theory_geometries_*.json 'benzene'): 0-5 ring carbons C1..C6 in sequence
    (C_i bonded to C_i+1, C6 to C1), 6-11 H1..H6 with H_i on C_i (atom 6+i on atom i).
    D positions (ring numbering, absolute atom indices):
        C6H5D        D on 1           -> 6
        o-C6H4D2     D on 1,2         -> 6, 7
        m-C6H4D2     D on 1,3         -> 6, 8
        1,2,3-C6H3D3 D on 1,2,3       -> 6, 7, 8
        o-C6H2D4     D on 1,2,3,4 (H on 5,6)  -> 6, 7, 8, 9
        m-C6H2D4     D on 1,2,3,5 (H on 4,6)  -> 6, 7, 8, 10
        C6HD5        D on 1..5        -> 6, 7, 8, 9, 10
    Settled from the numbers (check_output.txt, section 4): with each assignment the
    observed/rigid ratios of A, B and C (r_e^SE geometry, species masses) agree within 0.00033
    inside every species, and C6H5D's ratios (its placement is unique) predict every other
    species' A, B, C within 1.9 MHz; every other placement of the same number of D on the ring
    scatters the three ratios by >= 0.0028 (8.6 x; the o <-> m swaps are the closest) and
    misses the prediction by >= 10.2 MHz (5.5 x), or is a symmetric top (1,3,5-D3), or misses
    A and B by 2-6% (placements with D across the ring). Table 3's constants give the same
    verdict. The ratios themselves are 0.9925-0.9931 (B0 about 0.7% below the rigid r_e
    constant), as for the pyridine and pyrimidine parents (0.9922-0.9929): ordinary
    ground-state vibrational averaging, drifting by <= 0.0005 from C6H5D to C6HD5.
Frame: Cartesian, Angstrom, the mass PARENT's (C6H5D's) principal-axis system: origin at its
    centre of mass, x along the C1...C4 axis (D on +x; the a axis of C6H5D), y in the ring
    plane (b), z normal to it (c). The ring centre is at x = -0.0315 A (t125/aroref2.py puts
    it at the origin; only a translation separates the two).

Doubts
    * Table 1 uncertainties: level not stated (footnote a). The C6H5D C0 of Table 1
      (2749.674 (6)) and of the authors' refit (Table 3: 2749.7028 (71)) differ by 0.029 MHz,
      4.8 x Table 1's printed uncertainty; o-C6H2D4 B0 differs by 2.5 x, the rest by <= 1.3 x.
    * Ground-state inertial defects Delta0 = Ic - Ia - Ib (check_output.txt, section 5): Table 3's
      constants reproduce Table 4's Delta_i0 column (0.0250-0.0360 u A^2, falling smoothly with
      deuteration) within 0.00006 for all seven; Table 1's give 0.0169-0.0379 and miss it by
      -0.0081 (C6HD5), +0.0052 (m-C6H2D4), +0.0019 (C6H5D, its C0), <= 0.0006 otherwise. For the
      two Kunishige species that is ~1.2 x what their printed uncertainties allow; for C6H5D
      ~4.6 x. Table 1 is what the task named; ENTRY now carries Table 3 (T-132 decision, below), the more
      self-consistent set (and the one the structure used). For the scoring the difference is
      immaterial (<= 0.16 MHz against a model sigma of 0.5-1% of each constant, SIGMA_REL).
    * The paper says (text after Table 4) that a mass-dependent (DBOC) C-H/C-D difference makes
      the r_e^SE C-H about 0.00016 A shorter than C6H6's own; the reference stays the paper's
      isotopically invariant "reSE this work" row, as for every other entry.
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
    circumradius equals its side), H_i radially outside it at r_cc + r_ch: exactly
    t125/aroref2.py geometry(). Then translated so the centre of mass of ``masses`` (default:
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

# ── Ground-state constants, Table 1 (the seven C2v rows, as printed) ─────────
CONSTANTS_REDUCTION = "not stated by Table 1 (the cited microwave papers' own fits)"
SIGMA_LEVEL_CONSTANTS = ("not stated by the source (footnote a: 'Values and statistical "
                         "uncertainties from the most recent reference')")
#: label (Table 1's), subs {atom index: mass} RELATIVE TO THE MASS PARENT C6H5D, d_atoms (the
#: absolute D positions in the full mass vector), (A0, B0, C0) MHz as printed, decimals as
#: printed, printed uncertainties (MHz), source. Table 1 row order; C6H5D (the parent) first.
SPECIES = [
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
#: Every transcribed species is scored (so no SCORED_SPECIES entry is needed).
NOT_SCORED = ()

#: Table 3: the authors' refit, S reduction, III^r, "Used in the reSE Structure Determination".
#: Same labels / subs / d_atoms as SPECIES. Uncertainty level not stated. ENTRY uses this (T-132).
SPECIES_TABLE3_REFIT = [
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
    # Halved to 1σ: 0.05 mA (ONE_SIGMA_UNCERTAINTY_MA below; the registry's convention).
    "geometry_re_uncertainty_ma": 0.1,
    "constants_source": ("Esselman et al., J. Am. Chem. Soc. 145, 21785 (2023), Table 1: A0, B0, "
                         "C0 of the seven C2v isotopologues, 'values and statistical "
                         "uncertainties from the most recent reference' (refs 37, 55, 56); "
                         "uncertainty level and reduction not stated"),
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

#: What dev/validation_references.ONE_SIGMA_UNCERTAINTY_MA["benzene"] would hold (D-155):
#: Table 2 r(C-H) 1.08093(10) A, 2-sigma (footnote b) -> 0.05 mA at 1-sigma.
ONE_SIGMA_UNCERTAINTY_MA = 0.05


# ── BENZENE: what dev/validation_references.reference_molecule(ENTRY) builds, with the
#    1-sigma figure above in place of the printed 2-sigma (as the registry would apply it).
#    Mirrors that function rather than importing it (no import of the other entries, no
#    circular import if this file is ever registered). check_benzene.py compares the two.
def _reference_molecule(entry, one_sigma_ma):
    from dev.monofluoro_references import Isotopologue, ReferenceMolecule

    species = list(entry["species"])
    if species[0]["subs"]:
        raise ValueError(f"{entry['key']}: the first species must be the parent")

    def iso(sp):
        sigma = sp.get("measured_sigma_mhz")
        return Isotopologue(
            label=str(sp["label"]),
            subs={int(i): float(m) for i, m in sp["subs"].items()},
            abc_mhz=tuple(float(v) for v in sp["abc_mhz"]),
            decimals=tuple(int(d) for d in sp["decimals"]),
            measured_sigma_mhz=None if sigma is None else tuple(float(s) for s in sigma),
        )

    return ReferenceMolecule(
        key=entry["key"],
        name=entry["name"],
        formula=entry["formula"],
        elems=list(entry["elems"]),
        geometry=np.asarray(entry["geometry"], dtype=float),
        masses=np.asarray(entry["masses"], dtype=float),
        species=[iso(sp) for sp in species],
        structure_source=entry["structure_source"],
        constants_source=entry["constants_source"],
        structure_type=entry["structure_type"],
        geometry_re_uncertainty_ma=one_sigma_ma,
        bonds={k: [tuple(p) for p in v] for k, v in entry["bonds"].items()},
        angles={k: [tuple(t) for t in v] for k, v in entry["angles"].items()},
    )


# T-132 decision (before any run): use the authors' refit constants (Table 3, S-reduced), the set
# their r_e^SE was fitted to; Table 1's printed values are kept in the entry's history above.
ENTRY["species"] = SPECIES_TABLE3_REFIT
ENTRY["constants_source"] = ("Esselman et al., J. Am. Chem. Soc. 145, 21785 (2023), Table 3: the authors' refit "
                           "A0, B0, C0 of the seven C2v isotopologues (S reduction, IIIr); uncertainty level not stated")
CONSTANTS_REDUCTION = "S reduction, IIIr (Table 3, the authors' refit)"
BENZENE = _reference_molecule(ENTRY, ONE_SIGMA_UNCERTAINTY_MA)
