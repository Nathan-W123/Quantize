"""Validation-molecule entry: pyruvic acid, CH3-C(=O)-C(=O)OH (Cs, 10 atoms). Standalone; needs only numpy.

Every number below is transcribed from a downloaded source; pyruvic_acid.numbers.json (same folder)
gives each one with its table and exact text line. The rows were read off the text by a parser (the
printed tokens are quoted above each species) and compared with page images.

Structure (r_e^SE): Ceselin, Barone & Tasinato, "Accurate biomolecular structures by the nano-LEGO approach:
    pick the bricks and build your geometry", J. Chem. Theory Comput. (2021), doi 10.1021/acs.jctc.1c00788,
    supporting information Table S1 ("Semi-experimental, rev-DSDPBEP86 and PW6B95 equilibrium geometries of the
    molecules contained in the SE100 database"), "C3H4O3 (Pyruvic Acid)", column "SE", pp. S-11/S-12; figshare
    article 16836699. NO UNCERTAINTIES ARE PRINTED.
    THE LEVEL BEHIND THIS STRUCTURE IS NOT STATED IN THE TABLE. The article says only, of the 69 molecules taken over from earlier
    work, that they "were obtained by using either B3LYP/SNSD (B3se database) or B2PLYP/cc-pVTZ (B2se
    database) vibrational contributions to correct ground-state rotational constants". Compared with the
    constants (json, "checks"), the structure matches the B2PLYP/VTZ-corrected set, not the B3LYP/SNSD one.
    The first source of the structure, the main text of Penocchio, Piccardo & Barone, J. Chem. Theory Comput. (2015),
    doi 10.1021/acs.jctc.5b00622, where uncertainties would be expected, could not be read: the PMC
    manuscript pages answered with a captcha (not worked around).
Ground-state constants: the supporting information of that 2015 paper, Table S4 (p. 27), figshare article
    2122879: 11 species. Parent: ref. b = 139 = Kisiel et al., J. Mol. Spectrosc. 241, 220-229 (2007); the ten
    others: ref. c = 140 = Dyllick-Brenzinger, Bauder & Guenthard, Chem. Phys. 23, 195-206 (1977); neither read.
    Reduction and confidence level are not stated in the SI.
Vibrational corrections: Table S4 prints B3LYP/SNSD and B2PLYP/VTZ corrections for all 11 species (json).
Electronic term: Table S4 prints dB_el at B3LYP/AVTZ (json). Whether it went into the "SE" column is not stated in
    the 2021 table.
Fixed or restrained structural parameters: no statement found in the documents read.
Semi-experimental equilibrium constants are not printed. The json computes them from the printed columns as
    B0 + (-dB_vib column) - (dB_el column), the sign convention the dimethyl_ether entry documents.

Atom order (the table's numbering, index = number - 1): 0 O1 (acid C=O), 1 O2 (acid O-H), 2 O3 (keto), 3 C4 (acid),
    4 C5 (keto), 5 C6 (methyl), 6 H7 (methyl, out of plane), 7 H8 (methyl, in plane), 8 H9 (acid), 9 H7' (mirror image
    of H7). C4 at the origin, C5 on +x, the heavy atoms in the xy plane.
Not printed in the table, set by symmetry and confirmed by the constants: the heavy atoms, H8 and H9 are coplanar; O3 is anti
    to O1 and syn to O2 (dihedral O1-C4-C5-O3 = 180); H9 points to O3 (C5-C4-O2-H9 = 0); H8 is
    syn to O3 (C4-C5-C6-H8 = 180); H7' is H7 at -57.8 deg.

Doubts
    * With the B2PLYP/VTZ corrections the structure returns the constants to 0.007 % except A or B of three deuterated species: B of
      CH2DoCOCOOH -0.035 %, CD3COCOOH -0.018 %, CH2DpCOCOOH -0.010 %. The numbers are as printed.
    * The 2021 article does not name pyruvic acid among the molecules taken over from earlier work, so its level of corrections is
      inferred from the constants alone.
    * The dihedral C4-C5-C6-H7 is printed with one decimal only (57.8; the computed columns have two).
    * The SI's label for the keto-18O species drops the keto carbon ("CH3 18OCOOH").
"""

import numpy as np

# ── Masses (u) ───────────────────────────────────────────────────────────────
# Copied from dev/monofluoro_references.py (module constants):
M_H, M_D = 1.00782503207, 2.01410177812
M_C12, M_C13 = 12.0, 13.00335483507
M_O16, M_O18 = 15.9949146196, 17.9991610

ELEMS = ["O", "O", "O", "C", "C", "C", "H", "H", "H", "H"]
ATOM_LABELS = ["O1 (acid C=O)", "O2 (acid O-H)", "O3 (keto)", "C4 (acid)", "C5 (keto)", "C6 (methyl)", "H7 (out of plane)",
               "H8 (in plane)", "H9 (acid)", "H7' (out of plane)"]
PARENT_MASSES = [M_O16, M_O16, M_O16, M_C12, M_C12, M_C12, M_H, M_H, M_H, M_H]

# ── Equilibrium structure (Ceselin et al. 2021, SI Table S1, column "SE") ─────────────────────────
#: (value, None): no uncertainty is printed. Å and degrees.
PYRUVIC_ACID_RE_SE = {
    "C4=O1": (1.1980, None),        # r(C4=O1)  1.1980
    "C5=O3": (1.2115, None),        # r(C5=O3)  1.2115
    "C4-O2": (1.3311, None),        # r(C4−O2)  1.3311
    "C4-C5": (1.5382, None),        # r(C4−C5)  1.5382
    "C5-C6": (1.4898, None),        # r(C5−C6)  1.4898
    "O2-H9": (0.9678, None),        # r(O2−H9)  0.9678
    "C6-H7": (1.0902, None),        # r(C6−H7)  1.0902
    "C6-H8": (1.0819, None),        # r(C6−H8)  1.0819
    "C4-C5=O3": (117.75, None),     # α(C4C5O3)  117.75
    "C5-C4=O1": (122.87, None),     # α(C5C4O1)  122.87
    "C5-C4-O2": (112.81, None),     # α(C5C4O2)  112.81
    "C4-C5-C6": (116.93, None),     # α(C4C5C6)  116.93
    "C4-O2-H9": (106.39, None),     # α(C4O2H9)  106.39
    "C5-C6-H7": (109.26, None),     # α(C5C6H7)  109.26
    "C5-C6-H8": (110.19, None),     # α(C5C6H8)  110.19
    "C4-C5-C6-H7": (57.8, None),    # δ(C4C5C6H7)  57.8
}
PYRUVIC_ACID_RE_SE_SIGMA_LEVEL = "no uncertainties printed"
PYRUVIC_ACID_RE_SE_SOURCE = (
    "r_e^SE, Ceselin, Barone & Tasinato, J. Chem. Theory Comput. (2021), doi 10.1021/acs.jctc.1c00788, SI Table S1 "
    "(SE100 database, pyruvic acid, column 'SE'; no uncertainties, correction level not stated in the table): "
    "C4=O1 = 1.1980, C5=O3 = 1.2115, C4-O2 = 1.3311, C4-C5 = 1.5382, C5-C6 = 1.4898, O2-H9 = 0.9678, "
    "C6-H7 = 1.0902, C6-H8 = 1.0819 A, C4-C5-O3 = 117.75, C5-C4-O1 = 122.87, C5-C4-O2 = 112.81, "
    "C4-C5-C6 = 116.93, C4-O2-H9 = 106.39, C5-C6-H7 = 109.26, C5-C6-H8 = 110.19, "
    "dihedral C4-C5-C6-H7 = 57.8 deg")
PARAM_ORDER = ("C4=O1", "C5=O3", "C4-O2", "C4-C5", "C5-C6", "O2-H9", "C6-H7", "C6-H8", "C4-C5=O3", "C5-C4=O1", "C5-C4-O2",
               "C4-C5-C6", "C4-O2-H9", "C5-C6-H7", "C5-C6-H8", "C4-C5-C6-H7")


def _zmat(a, b, c, r, ang, dih):
    """Atom d with |c-d| = r, angle b-c-d = ang and dihedral a-b-c-d = dih (deg)."""
    bc = (c - b) / np.linalg.norm(c - b)
    n = np.cross(b - a, bc)
    n /= np.linalg.norm(n)
    m = np.cross(n, bc)
    th, ph = np.radians(ang), np.radians(dih)
    return c + r * (-np.cos(th) * bc + np.sin(th) * (np.cos(ph) * m + np.sin(ph) * n))


def pyruvic_acid_geometry_re(r41, r53, r42, r45, r56, r29, r67, r68, a453, a541, a542, a456, a429, a567, a568, d4567):
    """Pyruvic acid (Cs; Å, deg) in the atom order O1, O2, O3, C4, C5, C6, H7, H8, H9, H7'."""
    c4 = np.zeros(3)
    c5 = np.array([r45, 0.0, 0.0])
    t1, t2 = np.radians(a541), -np.radians(a542)
    o1 = r41 * np.array([np.cos(t1), np.sin(t1), 0.0])
    o2 = r42 * np.array([np.cos(t2), np.sin(t2), 0.0])
    o3 = _zmat(o1, c4, c5, r53, a453, 180.0)
    c6 = _zmat(o1, c4, c5, r56, a456, 0.0)
    h9 = _zmat(c5, c4, o2, r29, a429, 0.0)
    h8 = _zmat(c4, c5, c6, r68, a568, 180.0)
    h7 = _zmat(c4, c5, c6, r67, a567, +d4567)
    h7m = _zmat(c4, c5, c6, r67, a567, -d4567)
    return np.array([o1, o2, o3, c4, c5, c6, h7, h8, h9, h7m])


#: Dihedrals the bond and angle lists cannot hold (name, atom indices), for the checks; only the first is printed.
CHECK_DIHEDRALS = [("C4-C5-C6-H7", (3, 4, 5, 6)), ("C4-C5-C6-H7'", (3, 4, 5, 9)), ("C4-C5-C6-H8", (3, 4, 5, 7)),
                   ("O1-C4-C5-O3", (0, 3, 4, 2)), ("C5-C4-O2-H9", (4, 3, 1, 8))]

GEOMETRY_RE = pyruvic_acid_geometry_re(*(PYRUVIC_ACID_RE_SE[k][0] for k in PARAM_ORDER))

# ── Ground-state constants (Penocchio et al. 2015, SI Table S4, p. 27) ───────────────────────────
CONSTANTS_KIND = "experimental ground-state A0, B0, C0 as compiled in the SI (reduction not given)"
SIGMA_LEVEL_CONSTANTS = "not stated by the source (printed parenthesised uncertainties)"
_S4B = "Penocchio et al. 2015, SI Table S4, p. 27, ref. b = 139 (Kisiel et al. 2007)"
_S4C = "Penocchio et al. 2015, SI Table S4, p. 27, ref. c = 140 (Dyllick-Brenzinger et al. 1977)"
#: label, subs {atom index: mass}, (A0, B0, C0) MHz as printed, decimals, printed uncertainty in MHz.
SPECIES = [
    # SI Table S4 'parent': 5536.05036(24)b | 3583.70727(13)b | 2204.854868(89)b
    {"label": "parent", "subs": {},
     "abc_mhz": (5536.05036, 3583.70727, 2204.854868), "decimals": (5, 5, 6),
     "measured_sigma_mhz": (0.00024, 0.00013, 0.000089),
     "source": _S4B,
     "note": ("SI Table S4, Ref. b = 139 (Kisiel et al. 2007). Not read. Reduction and "
              "uncertainty level not stated in the SI.")},
    # SI Table S4 'CH3 18 OCOOH': 5340.633(86)c | 3524.446(8)c | 2151.239(8)c
    {"label": "CH3C(18O)COOH", "subs": {2: M_O18},
     "abc_mhz": (5340.633, 3524.446, 2151.239), "decimals": (3, 3, 3),
     "measured_sigma_mhz": (0.086, 0.008, 0.008),
     "source": _S4C,
     "note": ("SI Table S4, ref. c = 140 (Dyllick-Brenzinger, Bauder & Guenthard 1977), not "
              "read. 18O on the keto carbonyl (O3); the SI prints this label as 'CH3 18OCOOH', "
              "without the keto carbon, and it is read as CH3C(18O)COOH. Reduction and "
              "uncertainty level not stated in the SI.")},
    # SI Table S4 'CH3 COC18 OOH': 5345.111(115)c | 3515.273(12)c | 2148.577(14)c
    {"label": "CH3COC(18O)OH", "subs": {0: M_O18},
     "abc_mhz": (5345.111, 3515.273, 2148.577), "decimals": (3, 3, 3),
     "measured_sigma_mhz": (0.115, 0.012, 0.014),
     "source": _S4C,
     "note": ("SI Table S4, ref. c = 140 (Dyllick-Brenzinger, Bauder & Guenthard 1977), not "
              "read. 18O on the acid carbonyl (O1). Reduction and uncertainty level not stated "
              "in the SI.")},
    # SI Table S4 'CH3 COCO18 OH': 5452.908(117)c | 3467.121(12)c | 2147.418(12)c
    {"label": "CH3COCO(18OH)", "subs": {1: M_O18},
     "abc_mhz": (5452.908, 3467.121, 2147.418), "decimals": (3, 3, 3),
     "measured_sigma_mhz": (0.117, 0.012, 0.012),
     "source": _S4C,
     "note": ("SI Table S4, ref. c = 140 (Dyllick-Brenzinger, Bauder & Guenthard 1977), not "
              "read. 18O on the acid O-H (O2). Reduction and uncertainty level not stated in "
              "the SI.")},
    # SI Table S4 'CH3 13 COCOOH': 5534.792(45)c | 3569.485(4)c | 2199.269(3)c
    {"label": "CH3(13C)OCOOH", "subs": {4: M_C13},
     "abc_mhz": (5534.792, 3569.485, 2199.269), "decimals": (3, 3, 3),
     "measured_sigma_mhz": (0.045, 0.004, 0.003),
     "source": _S4C,
     "note": ("SI Table S4, ref. c = 140 (Dyllick-Brenzinger, Bauder & Guenthard 1977), not "
              "read. 13C on the keto carbon (C5). Reduction and uncertainty level not stated in"
              " the SI.")},
    # SI Table S4 'CH3 CO13 COOH': 5534.105(40)c | 3570.081(4)c | 2199.386(3)c
    {"label": "CH3CO(13C)OOH", "subs": {3: M_C13},
     "abc_mhz": (5534.105, 3570.081, 2199.386), "decimals": (3, 3, 3),
     "measured_sigma_mhz": (0.040, 0.004, 0.003),
     "source": _S4C,
     "note": ("SI Table S4, ref. c = 140 (Dyllick-Brenzinger, Bauder & Guenthard 1977), not "
              "read. 13C on the acid carbon (C4). Reduction and uncertainty level not stated in"
              " the SI.")},
    # SI Table S4 '13 CH COCOOH': 5482.437(36)c | 3508.864(3)c | 2167.946(3)c
    {"label": "(13C)H3COCOOH", "subs": {5: M_C13},
     "abc_mhz": (5482.437, 3508.864, 2167.946), "decimals": (3, 3, 3),
     "measured_sigma_mhz": (0.036, 0.003, 0.003),
     "source": _S4C,
     "note": ("SI Table S4, ref. c = 140 (Dyllick-Brenzinger, Bauder & Guenthard 1977), not "
              "read. 13C on the methyl carbon (C6). Reduction and uncertainty level not stated "
              "in the SI.")},
    # SI Table S4 'CD3 COCOOH': 5181.898(55)c | 3255.022(5)c | 2049.608(4)c
    {"label": "CD3COCOOH", "subs": {6: M_D, 7: M_D, 9: M_D},
     "abc_mhz": (5181.898, 3255.022, 2049.608), "decimals": (3, 3, 3),
     "measured_sigma_mhz": (0.055, 0.005, 0.004),
     "source": _S4C,
     "note": ("SI Table S4, ref. c = 140 (Dyllick-Brenzinger, Bauder & Guenthard 1977), not "
              "read. D on all three methyl hydrogens. Reduction and uncertainty level not "
              "stated in the SI.")},
    # SI Table S4 'CH2 Dp COCOOH': 5515.109(62)c | 3402.324(5)c | 2132.279(4)c
    {"label": "CH2DpCOCOOH", "subs": {7: M_D},
     "abc_mhz": (5515.109, 3402.324, 2132.279), "decimals": (3, 3, 3),
     "measured_sigma_mhz": (0.062, 0.005, 0.004),
     "source": _S4C,
     "note": ("SI Table S4, ref. c = 140 (Dyllick-Brenzinger, Bauder & Guenthard 1977), not "
              "read. p = in plane: D on H8. Reduction and uncertainty level not stated in the "
              "SI.")},
    # SI Table S4 'CH2 Do COCOOH': 5347.164(64)c | 3505.045(6)c | 2157.937(5)c
    {"label": "CH2DoCOCOOH", "subs": {6: M_D},
     "abc_mhz": (5347.164, 3505.045, 2157.937), "decimals": (3, 3, 3),
     "measured_sigma_mhz": (0.064, 0.006, 0.005),
     "source": _S4C,
     "note": ("SI Table S4, ref. c = 140 (Dyllick-Brenzinger, Bauder & Guenthard 1977), not "
              "read. o = out of plane: D on H7 (its mirror image H7' gives the same constants)."
              " Reduction and uncertainty level not stated in the SI.")},
    # SI Table S4 'CH3 COCOOD': 5377.903(181)c | 3560.768(28)c | 2170.810(39)c
    {"label": "CH3COCOOD", "subs": {8: M_D},
     "abc_mhz": (5377.903, 3560.768, 2170.810), "decimals": (3, 3, 3),
     "measured_sigma_mhz": (0.181, 0.028, 0.039),
     "source": _S4C,
     "note": ("SI Table S4, ref. c = 140 (Dyllick-Brenzinger, Bauder & Guenthard 1977), not "
              "read. D on the acid oxygen (H9). Reduction and uncertainty level not stated in "
              "the SI.")},
]
#: All eleven printed species are kept.
NOT_SCORED = ()

NOTES = {
    "vibrational_corrections": ("level behind the structure NOT STATED in its table; SI Table S4 of the 2015 paper prints "
                                "B3LYP/SNSD and B2PLYP/VTZ corrections (json); the B2PLYP/VTZ set fits the structure"),
    "electronic_term": "dBel (B3LYP/AVTZ) printed in SI Table S4 of the 2015 paper; not stated whether the 2021 column includes it",
    "fixed_parameters": "no statement found in the documents read",
    "structure_sigma_level": PYRUVIC_ACID_RE_SE_SIGMA_LEVEL,
}

# ── Entry, in the shape of dev/monofluoro_references.py ──────────────────────
ENTRY = {
    "key": "pyruvic_acid",
    "name": "Pyruvic acid",
    "formula": "CH3C(=O)COOH",
    "elems": ELEMS,
    "atom_labels": ATOM_LABELS,
    "geometry": GEOMETRY_RE,
    "masses": np.array(PARENT_MASSES),
    "species": SPECIES,
    "structure_source": PYRUVIC_ACID_RE_SE_SOURCE,
    "structure_type": "r_e",
    "geometry_re_uncertainty_ma": None,      # none printed
    "constants_source": ("Penocchio, Piccardo & Barone, J. Chem. Theory Comput. (2015), doi 10.1021/acs.jctc.5b00622, SI "
                         "Table S4, compiled from Kisiel et al. (2007, parent) and Dyllick-Brenzinger et al. (1977, "
                         "ten others); reduction and uncertainty level not given"),
    "bonds": {
        "C4=O1": [(3, 0)],
        "C5=O3": [(4, 2)],
        "C4-O2": [(3, 1)],
        "C4-C5": [(3, 4)],
        "C5-C6": [(4, 5)],
        "O2-H9": [(1, 8)],
        "C6-H7": [(5, 6), (5, 9)],
        "C6-H8": [(5, 7)],
    },
    "angles": {
        "C4-C5=O3": [(3, 4, 2)],
        "C5-C4=O1": [(4, 3, 0)],
        "C5-C4-O2": [(4, 3, 1)],
        "C4-C5-C6": [(3, 4, 5)],
        "C4-O2-H9": [(3, 1, 8)],
        "C5-C6-H7": [(4, 5, 6), (4, 5, 9)],
        "C5-C6-H8": [(4, 5, 7)],
        "H7-C6-H7'": [(6, 5, 9)],      # dependent, not printed (stands for the dihedral)
    },
    "notes": NOTES,
}
