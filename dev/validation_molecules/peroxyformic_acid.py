"""Validation-molecule entry: peroxyformic acid, HC(=O)OOH (planar, Cs, 6 atoms). Standalone; needs only numpy.

Every number below is transcribed from a downloaded source; peroxyformic_acid.numbers.json (same folder)
gives each one with its table and exact text line. The rows were read off the text by a parser (the
printed tokens are quoted above each species) and compared with page images.

Source (structure AND constants, ONE paper's supporting information)
--------------------------------------------------------------------
Penocchio, Piccardo & Barone, "Semi-Experimental Equilibrium Structures for building blocks of organic
and biological molecules: the B2PLYP route", J. Chem. Theory Comput. (2015), doi
10.1021/acs.jctc.5b00622, supporting information ct5b00622_si_001.pdf from figshare article 2122879. The
main text was not read.

Structure (primary, r_e^SE): SI Table S2 (p. 12), "peroxyformic acid", B2PLYP/VTZ-corrected r_e^SE column.
Structure (second, alt_geometry_re): the same rows' B3LYP/SNSD-corrected r_e^SE column. The table also prints
    the computed B2PLYP/VTZ r_e (json only).
    Printed uncertainties are a FLOOR (Table S2 footnote a): "All fits have been performed on moments of
    inertia. The uncertainties on the geometrical parameters are reported within parentheses, rounded to
    1 · 10−4 Å for lengths and 1 · 10−2 degrees for angles if smaller than these values"; their confidence level
    is not stated.
    The three angles at C sum to 360.00 in both columns; the builder uses H-C-O and O=C-O, and H-C=O follows.
    No dihedral is printed: the molecule is built planar with the O-H bond folded back toward the carbonyl oxygen
    (O=C-O-O and C-O-O-H both 0), the form that reproduces the constants.
Ground-state constants: SI Table S4 (p. 27), 8 species, all from SI ref. 138 = Oldani, Ha & Bauder, J. Am. Chem.
    Soc. 105, 360-365 (1983), not read. Reduction and confidence level are not stated in the SI.
Vibrational corrections: B2PLYP/VTZ for the primary structure, B3LYP/SNSD for the second. Both printed in Table S4 (json).
Electronic term: INCLUDED in both columns: the dagger on r(C-H) "denotes the inclusion of" the
    electronic term dB_el (footnote a); dB_el at B3LYP/AVTZ is printed in Table S4 (json).
Fixed or restrained structural parameters: no statement found for this molecule in the SI.
Semi-experimental equilibrium constants are not printed. The json computes them from the printed columns as
    B0 + (-dB_vib column) - (dB_el column), the sign convention the dimethyl_ether entry documents.

Atom order: 0 C, 1 O (carbonyl), 2 O (bonded to C), 3 O (hydroxyl), 4 H (on C), 5 H (on O). C at the origin, the carbonyl
    O on +x, the molecule in the xy plane.
"""

import numpy as np

# ── Masses (u) ───────────────────────────────────────────────────────────────
# Copied from dev/monofluoro_references.py (module constants):
M_H, M_D = 1.00782503207, 2.01410177812
M_C12, M_C13 = 12.0, 13.00335483507
M_O16, M_O18 = 15.9949146196, 17.9991610

ELEMS = ["C", "O", "O", "O", "H", "H"]
ATOM_LABELS = ["C", "O (carbonyl)", "O (C-O)", "O (O-H)", "H (C)", "H (O)"]
PARENT_MASSES = [M_C12, M_O16, M_O16, M_O16, M_H, M_H]

# ── Equilibrium structures (SI Table S2, p. 12) ──────────────────────────────────────────────────
#: B2PLYP/VTZ-corrected r_e^SE: (value, uncertainty as printed). Å and degrees.
PEROXYFORMIC_ACID_RE_SE = {
    "C-H": (1.0905, 0.0001),        # r(C-H)  1.0905(1)
    "C=O": (1.2015, 0.0001),        # r(C=O)  1.2015(1)
    "C-O": (1.3368, 0.0001),        # r(C-O)  1.3368(1)
    "O-O": (1.4390, 0.0001),        # r(O-O)  1.4390(1)
    "O-H": (0.9720, 0.0003),        # r(O-H)  0.9720(3)
    "H-C-O": (108.72, 0.01),        # a(H-C-O)  108.72(1)
    "O=C-O": (124.32, 0.02),        # a(O=C-O)  124.32(2)
    "C-O-O": (110.31, 0.01),        # a(C-O-O)  110.31(1)
    "O-O-H": (100.78, 0.01),        # a(O-O-H)  100.78(1)
}
#: Printed too; follows from the two others at C (planar molecule).
PEROXYFORMIC_ACID_RE_SE_DEPENDENT = {
    "H-C=O": (126.96, 0.01),        # a(H-C=O)  126.96(1)
}
PEROXYFORMIC_ACID_RE_SE_SIGMA_LEVEL = "not stated by the source (printed values are floored at 1e-4 A / 1e-2 deg)"
#: B3LYP/SNSD-corrected r_e^SE.
PEROXYFORMIC_ACID_RE_SE_B3LYP = {
    "C-H": (1.0901, 0.0001),        # r(C-H)  1.0901(1)
    "C=O": (1.2018, 0.0001),        # r(C=O)  1.2018(1)
    "C-O": (1.3374, 0.0001),        # r(C-O)  1.3374(1)
    "O-O": (1.4389, 0.0001),        # r(O-O)  1.4389(1)
    "O-H": (0.9762, 0.0003),        # r(O-H)  0.9762(3)
    "H-C-O": (108.73, 0.01),        # a(H-C-O)  108.73(1)
    "O=C-O": (124.29, 0.02),        # a(O=C-O)  124.29(2)
    "C-O-O": (110.29, 0.01),        # a(C-O-O)  110.29(1)
    "O-O-H": (100.56, 0.01),        # a(O-O-H)  100.56(1)
}
PEROXYFORMIC_ACID_RE_SE_B3LYP_DEPENDENT = {
    "H-C=O": (126.98, 0.02),        # a(H-C=O)  126.98(2)
}
PEROXYFORMIC_ACID_RE_SE_SOURCE = (
    "r_e^SE (B2PLYP/VTZ vibrational, B3LYP/AVTZ electronic corrections), Penocchio, Piccardo & Barone, J. Chem. "
    "Theory Comput. (2015), doi 10.1021/acs.jctc.5b00622, SI Table S2 (peroxyformic acid): "
    "r(C-H) = 1.0905(1), r(C=O) = 1.2015(1), r(C-O) = 1.3368(1), r(O-O) = 1.4390(1), r(O-H) = 0.9720(3) A, "
    "H-C=O = 126.96(1), H-C-O = 108.72(1), O=C-O = 124.32(2), C-O-O = 110.31(1), O-O-H = 100.78(1) deg; "
    "confidence level not stated")
PEROXYFORMIC_ACID_RE_SE_B3LYP_SOURCE = (
    "r_e^SE (B3LYP/SNSD vibrational, B3LYP/AVTZ electronic corrections), the same SI Table S2: "
    "r(C-H) = 1.0901(1), r(C=O) = 1.2018(1), r(C-O) = 1.3374(1), r(O-O) = 1.4389(1), r(O-H) = 0.9762(3) A, "
    "H-C=O = 126.98(2), H-C-O = 108.73(1), O=C-O = 124.29(2), C-O-O = 110.29(1), O-O-H = 100.56(1) deg; "
    "confidence level not stated")
PARAM_ORDER = ("C-H", "C=O", "C-O", "O-O", "O-H", "H-C-O", "O=C-O", "C-O-O", "O-O-H")


def _turn(origin, back, r, angle_deg, sign):
    """In-plane atom at distance r from origin, angle back-origin-new = angle_deg, turned by sign."""
    u = (back - origin) / np.linalg.norm(back - origin)
    t = sign * np.radians(angle_deg)
    return origin + r * np.array([np.cos(t) * u[0] - np.sin(t) * u[1], np.sin(t) * u[0] + np.cos(t) * u[1], 0.0])


def peroxyformic_acid_geometry_re(r_ch, r_co1, r_co2, r_oo, r_oh, a_hco2, a_oco, a_coo, a_ooh):
    """Planar HC(=O)OOH (Å, deg) in the atom order C, O(=), O(C), O(H), H(C), H(O); O=C-O-O and C-O-O-H are 0."""
    c = np.zeros(3)
    o1 = np.array([r_co1, 0.0, 0.0])
    o2 = _turn(c, o1, r_co2, a_oco, +1.0)
    h4 = _turn(c, o2, r_ch, a_hco2, +1.0)
    o3 = _turn(o2, c, r_oo, a_coo, +1.0)
    h5 = _turn(o3, o2, r_oh, a_ooh, +1.0)
    return np.array([c, o1, o2, o3, h4, h5])


#: Dihedrals the bond and angle lists cannot hold (name, atom indices), for the checks; none is printed.
CHECK_DIHEDRALS = [("O=C-O-O", (1, 0, 2, 3)), ("C-O-O-H", (0, 2, 3, 5))]

GEOMETRY_RE = peroxyformic_acid_geometry_re(*(PEROXYFORMIC_ACID_RE_SE[k][0] for k in PARAM_ORDER))
GEOMETRY_RE_B3LYP = peroxyformic_acid_geometry_re(*(PEROXYFORMIC_ACID_RE_SE_B3LYP[k][0] for k in PARAM_ORDER))

# ── Ground-state constants (SI Table S4, p. 27) ──────────────────────────────────────────────────
CONSTANTS_KIND = "experimental ground-state A0, B0, C0 as compiled in the SI (reduction not given)"
SIGMA_LEVEL_CONSTANTS = "not stated by the source (printed parenthesised uncertainties)"
_S4 = "Penocchio et al. 2015, SI Table S4, p. 27, ref. a = 138 (Oldani, Ha & Bauder 1983)"
#: label, subs {atom index: mass}, (A0, B0, C0) MHz as printed, decimals, printed uncertainty in MHz.
SPECIES = [
    # SI Table S4 'parent': 20251.568(3)a | 7624.382(1)a | 5534.063(1)a
    {"label": "parent", "subs": {},
     "abc_mhz": (20251.568, 7624.382, 5534.063), "decimals": (3, 3, 3),
     "measured_sigma_mhz": (0.003, 0.001, 0.001),
     "source": _S4,
     "note": ("SI Table S4, all from Oldani, Ha & Bauder, J. Am. Chem. Soc. 105, 360 (1983), "
              "not read; reduction and uncertainty level not stated in the SI.")},
    # SI Table S4 'HC(=O)OOD': 19203.045(4)a | 7595.532(1)a | 5438.586(1)a
    {"label": "HC(=O)OOD", "subs": {5: M_D},
     "abc_mhz": (19203.045, 7595.532, 5438.586), "decimals": (3, 3, 3),
     "measured_sigma_mhz": (0.004, 0.001, 0.001),
     "source": _S4,
     "note": ("SI Table S4, all from Oldani, Ha & Bauder, J. Am. Chem. Soc. 105, 360 (1983), "
              "not read; reduction and uncertainty level not stated in the SI. D on the "
              "hydroxyl oxygen.")},
    # SI Table S4 'DC(=O)OOH': 18686.739(3)a | 7443.049(1)a | 5318.507(1)a
    {"label": "DC(=O)OOH", "subs": {4: M_D},
     "abc_mhz": (18686.739, 7443.049, 5318.507), "decimals": (3, 3, 3),
     "measured_sigma_mhz": (0.003, 0.001, 0.001),
     "source": _S4,
     "note": ("SI Table S4, all from Oldani, Ha & Bauder, J. Am. Chem. Soc. 105, 360 (1983), "
              "not read; reduction and uncertainty level not stated in the SI. D on carbon.")},
    # SI Table S4 'H13 C(=O)OOH': 20049.981(2)a | 7561.8883(8)a | 5486.0578(7)a
    {"label": "H13C(=O)OOH", "subs": {0: M_C13},
     "abc_mhz": (20049.981, 7561.8883, 5486.0578), "decimals": (3, 4, 4),
     "measured_sigma_mhz": (0.002, 0.0008, 0.0007),
     "source": _S4,
     "note": ("SI Table S4, all from Oldani, Ha & Bauder, J. Am. Chem. Soc. 105, 360 (1983), "
              "not read; reduction and uncertainty level not stated in the SI. 13C.")},
    # SI Table S4 'HC(=18 O)OOH': 19778.600(3)a | 7278.364(1)a | 5315.7569(9)a
    {"label": "HC(=18O)OOH", "subs": {1: M_O18},
     "abc_mhz": (19778.600, 7278.364, 5315.7569), "decimals": (3, 3, 4),
     "measured_sigma_mhz": (0.003, 0.001, 0.0009),
     "source": _S4,
     "note": ("SI Table S4, all from Oldani, Ha & Bauder, J. Am. Chem. Soc. 105, 360 (1983), "
              "not read; reduction and uncertainty level not stated in the SI. 18O in the "
              "carbonyl group.")},
    # SI Table S4 'HC(=O)18 OOH': 19489.021(8)a | 7548.988(3)a | 5436.370(2)a
    {"label": "HC(=O)18OOH", "subs": {2: M_O18},
     "abc_mhz": (19489.021, 7548.988, 5436.370), "decimals": (3, 3, 3),
     "measured_sigma_mhz": (0.008, 0.003, 0.002),
     "source": _S4,
     "note": ("SI Table S4, all from Oldani, Ha & Bauder, J. Am. Chem. Soc. 105, 360 (1983), "
              "not read; reduction and uncertainty level not stated in the SI. 18O on the "
              "oxygen bonded to carbon.")},
    # SI Table S4 'HC(=O)O18 OH': 19830.311(7)a | 7266.697(3)a | 5313.265(2)a
    {"label": "HC(=O)O18OH", "subs": {3: M_O18},
     "abc_mhz": (19830.311, 7266.697, 5313.265), "decimals": (3, 3, 3),
     "measured_sigma_mhz": (0.007, 0.003, 0.002),
     "source": _S4,
     "note": ("SI Table S4, all from Oldani, Ha & Bauder, J. Am. Chem. Soc. 105, 360 (1983), "
              "not read; reduction and uncertainty level not stated in the SI. 18O on the "
              "terminal (hydroxyl) oxygen.")},
    # SI Table S4 'HC(=O)18 O18 OH': 19027.801(7)a | 7212.332(2)a | 5225.258(2)a
    {"label": "HC(=O)18O18OH", "subs": {2: M_O18, 3: M_O18},
     "abc_mhz": (19027.801, 7212.332, 5225.258), "decimals": (3, 3, 3),
     "measured_sigma_mhz": (0.007, 0.002, 0.002),
     "source": _S4,
     "note": ("SI Table S4, all from Oldani, Ha & Bauder, J. Am. Chem. Soc. 105, 360 (1983), "
              "not read; reduction and uncertainty level not stated in the SI. 18O on both "
              "peroxy oxygens.")},
]
#: All eight printed species are kept.
NOT_SCORED = ()

NOTES = {
    "vibrational_corrections": "B2PLYP/VTZ (primary structure), B3LYP/SNSD (second structure); SI Table S4 (json)",
    "electronic_term": "included, B3LYP/AVTZ (dagger in SI Table S2, values in SI Table S4)",
    "fixed_parameters": "no statement found in the SI",
    "structure_sigma_level": PEROXYFORMIC_ACID_RE_SE_SIGMA_LEVEL,
}

# ── Entry, in the shape of dev/monofluoro_references.py ──────────────────────
ENTRY = {
    "key": "peroxyformic_acid",
    "name": "Peroxyformic acid",
    "formula": "HC(=O)OOH",
    "elems": ELEMS,
    "atom_labels": ATOM_LABELS,
    "geometry": GEOMETRY_RE,
    "masses": np.array(PARENT_MASSES),
    "species": SPECIES,
    "structure_source": PEROXYFORMIC_ACID_RE_SE_SOURCE,
    "structure_type": "r_e",
    # Largest bond uncertainty as printed: 0.3 mA (O-H); level not stated.
    "geometry_re_uncertainty_ma": 0.3,
    "constants_source": ("Penocchio, Piccardo & Barone, J. Chem. Theory Comput. (2015), doi 10.1021/acs.jctc.5b00622, SI "
                         "Table S4, compiled from Oldani, Ha & Bauder, J. Am. Chem. Soc. 105, 360 (1983); reduction and "
                         "uncertainty level not given"),
    "bonds": {"C-H": [(0, 4)], "C=O": [(0, 1)], "C-O": [(0, 2)], "O-O": [(2, 3)], "O-H": [(3, 5)]},
    "angles": {
        "H-C=O": [(4, 0, 1)],
        "H-C-O": [(4, 0, 2)],
        "O=C-O": [(1, 0, 2)],
        "C-O-O": [(0, 2, 3)],
        "O-O-H": [(2, 3, 5)],
    },
    "alt_geometry_re": GEOMETRY_RE_B3LYP,
    "alt_geometry_re_source": PEROXYFORMIC_ACID_RE_SE_B3LYP_SOURCE,
    "alt_geometry_re_uncertainty_ma": 0.3,
    "notes": NOTES,
}
