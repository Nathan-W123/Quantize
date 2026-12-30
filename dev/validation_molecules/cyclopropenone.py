"""Validation-molecule entry: cyclopropenone, c-H2C3O (C2v, planar, 6 atoms). Standalone; needs only numpy.

Every number below is transcribed from a downloaded source; cyclopropenone.numbers.json (same folder)
gives each one with its table, row and exact text line. The rows were read off the text by a parser
(the printed tokens are quoted above each species) and compared with page images.

Source (structure AND constants, ONE paper)
-------------------------------------------
Mueller, Brahmi M., Guillemin, Lewen & Schlemmer, "Rotational spectroscopy of isotopic cyclopropenone,
c-H2C3O, and determination of its equilibrium structure", Astron. Astrophys. (2021), doi
10.1051/0004-6361/202040088; read as arXiv 2102.03570v1, https://arxiv.org/pdf/2102.03570.

Structure (primary, r_e^SE): Table 5 (p. 8), row "r_e^SE (ae-MP2)" (also Table 6, "This work"). Printed
    in pm; stored in Å. Uncertainties are ONE STANDARD DEVIATION (table Notes). r(C=C) and
    angle(C3C1C2) carry footnote b, "Derived parameter in present calculations".
    The builder uses r(CO), r(C-C), r(C=C), r(CH) and angle(C1C2H); O-C1-C2 (151.93) and C3-C1-C2
    (56.14) then follow as 151.927 and 56.146, 0.003 and 0.006 deg from print. (Building from the rounded O-C1-C2 instead of
    r(C=C) would move r(C=C) by 0.013 pm.)
Structure (second, alt_geometry_re): row "r_e^SE (MP2)"; row "r_e^SE (B3LYP)" is kept as a dict and a
    geometry too.
Ground-state constants: Watson S reduction, I^r representation, one standard deviation: Table 1
    ("Present", S reduction) for the main isotopolog, Table 2 "Minimum" for 13C1, 13C2, 18O, Table 3
    "Minimum" for HD and D2 ("minimum parameter sets ... which are the preferred parameter sets").
    They round to the B_i,0 of Table 4, the input of the structure fit.
Vibrational corrections: first-order corrections from B3LYP, MP2 and ae-MP2 anharmonic force fields:
    "We used B3LYP, MP2, and ae-MP2 calculations with a triple zeta basis set to evaluate the
    first-order vibrational corrections" (p. 7). Table 4 prints them and the semi-experimental
    equilibrium constants for all six species and three levels (in the json). Fit with RU111J.
Electronic term: no statement found (searched the text for "electronic" and "g-tensor": no hit).
Fixed or restrained structural parameters: no statement found.

Atom order: 0 C1 (carbonyl), 1 C2, 2 C3, 3 O, 4 H2 (on C2), 5 H3 (on C3). C1 at the origin, O on -x, the
    ring on +x in the xy plane, C2/H2 on +y.

Doubts (printed oddities, kept as printed in the json, none used in the entry)
    * Table 1's A-reduction columns print A = 32240.68387(51) (Present) and 32240.734(25) (Previous)
      and C = 6287.684168(62) and 6287.68461(57). The S-reduction values are 32040.68588(49) and
      6280.728112(50). A and S constants of one molecule differ by far less than 200 and 7 MHz (B: 0.045
      MHz), and Table 4 uses the S values, so the A-reduction digits look misprinted.
    * Table 2 "Maximum" column: A(18O) = 32240.323(53) against the fixed 32040.339 of the "Minimum" column
      (200 MHz), and A(13C2) = 31173.391(6) against 31174.389(6) (1 MHz).
    * Table 2 uses a footnote mark "c" that its Notes do not define.
"""

import numpy as np

# ── Masses (u) ───────────────────────────────────────────────────────────────
# Copied from dev/monofluoro_references.py (module constants):
M_H, M_D = 1.00782503207, 2.01410177812
M_C12, M_C13 = 12.0, 13.00335483507
M_O16, M_O18 = 15.9949146196, 17.9991610

ELEMS = ["C", "C", "C", "O", "H", "H"]
ATOM_LABELS = ["C1 (carbonyl)", "C2", "C3", "O", "H2", "H3"]
PARENT_MASSES = [M_C12, M_C12, M_C12, M_O16, M_H, M_H]

# ── Equilibrium structures (Table 5, p. 8) ───────────────────────────────────────────────────────
#: "r_e^SE (ae-MP2)": (value, uncertainty as printed, 1σ). Å (printed in pm) and degrees.
CYCLOPROPENONE_RE_SE = {
    "r(CO)": (1.2005, 0.0012),          # r(CO)  120.05 (12) pm
    "r(C-C)": (1.4287, 0.0010),         # r(C−C)  142.87 (10) pm
    "r(C=C)": (1.34468, 0.00004),       # r(C=C) [footnote b]  134.468 (4) pm
    "r(CH)": (1.0785, 0.0002),          # r(CH)  107.85 (2) pm
    "C1-C2-H": (153.73, 0.03),          # ∠(C1C2H)  153.73 (3) deg
}
#: The two other printed columns of the same row; they follow from the five above.
CYCLOPROPENONE_RE_SE_DEPENDENT = {
    "O-C1-C2": (151.93, 0.02),          # ∠(OCC)  151.93 (2) deg
    "C3-C1-C2": (56.14, 0.04),          # ∠(C3C1C2) [footnote b]  56.14 (4) deg
}
CYCLOPROPENONE_RE_SE_SIGMA_LEVEL = "1sigma (Table 5 Notes: one standard deviation)"
#: "r_e^SE (MP2)".
CYCLOPROPENONE_RE_SE_MP2 = {
    "r(CO)": (1.2005, 0.0010),          # r(CO)  120.05 (10) pm
    "r(C-C)": (1.4288, 0.0008),         # r(C−C)  142.88 (8) pm
    "r(C=C)": (1.34480, 0.00004),       # r(C=C) [footnote b]  134.480 (4) pm
    "r(CH)": (1.0784, 0.0002),          # r(CH)  107.84 (2) pm
    "C1-C2-H": (153.73, 0.03),          # ∠(C1C2H)  153.73 (3) deg
}
CYCLOPROPENONE_RE_SE_MP2_DEPENDENT = {
    "O-C1-C2": (151.93, 0.02),          # ∠(OCC)  151.93 (2) deg
    "C3-C1-C2": (56.15, 0.03),          # ∠(C3C1C2) [footnote b]  56.15 (3) deg
}
#: "r_e^SE (B3LYP)".
CYCLOPROPENONE_RE_SE_B3LYP = {
    "r(CO)": (1.2004, 0.0021),          # r(CO)  120.04 (21) pm
    "r(C-C)": (1.4291, 0.0017),         # r(C−C)  142.91 (17) pm
    "r(C=C)": (1.34532, 0.00006),       # r(C=C) [footnote b]  134.532 (6) pm
    "r(CH)": (1.0777, 0.0004),          # r(CH)  107.77 (4) pm
    "C1-C2-H": (153.74, 0.06),          # ∠(C1C2H)  153.74 (6) deg
}
CYCLOPROPENONE_RE_SE_B3LYP_DEPENDENT = {
    "O-C1-C2": (151.92, 0.04),          # ∠(OCC)  151.92 (4) deg
    "C3-C1-C2": (56.16, 0.07),          # ∠(C3C1C2) [footnote b]  56.16 (7) deg
}
CYCLOPROPENONE_RE_SE_SOURCE = (
    "r_e^SE (ae-MP2 vibrational corrections), Mueller et al., Astron. Astrophys. (2021), doi "
    "10.1051/0004-6361/202040088 (arXiv 2102.03570), Table 5 (six isotopologs, RU111J): r(CO) = 120.05 (12), "
    "r(C-C) = 142.87 (10), r(C=C) = 134.468 (4), r(CH) = 107.85 (2) pm, O-C-C = 151.93 (2), "
    "C3-C1-C2 = 56.14 (4), C1-C2-H = 153.73 (3) deg, one standard deviation")
PARAM_ORDER = ("r(CO)", "r(C-C)", "r(C=C)", "r(CH)", "C1-C2-H")


def cyclopropenone_geometry_re(r_co, r_cc, r_c2c3, r_ch, a_c1c2h):
    """Planar C2v cyclopropenone (Å, deg) in the atom order C1, C2, C3, O, H2, H3.

    C1 at the origin, O at -x, C2 and C3 at y = +-r(C=C)/2 and distance r(C-C) from C1; H on the outer
    side of C2 (C3) at angle C1-C2-H (C1-C3-H).
    """
    y = r_c2c3 / 2.0
    c2 = np.array([np.sqrt(r_cc**2 - y**2), y, 0.0])
    u = -c2 / r_cc                                  # C2 -> C1
    t = -np.radians(a_c1c2h)
    h2 = c2 + r_ch * np.array([np.cos(t) * u[0] - np.sin(t) * u[1], np.sin(t) * u[0] + np.cos(t) * u[1], 0.0])
    mirror = np.array([1.0, -1.0, 1.0])
    return np.array([np.zeros(3), c2, c2 * mirror, [-r_co, 0.0, 0.0], h2, h2 * mirror])


GEOMETRY_RE = cyclopropenone_geometry_re(*(CYCLOPROPENONE_RE_SE[k][0] for k in PARAM_ORDER))
GEOMETRY_RE_MP2 = cyclopropenone_geometry_re(*(CYCLOPROPENONE_RE_SE_MP2[k][0] for k in PARAM_ORDER))
GEOMETRY_RE_B3LYP = cyclopropenone_geometry_re(*(CYCLOPROPENONE_RE_SE_B3LYP[k][0] for k in PARAM_ORDER))

# ── Ground-state constants ───────────────────────────────────────────────────────────────────────
CONSTANTS_REDUCTION = "Watson S reduction, I^r representation"
SIGMA_LEVEL_CONSTANTS = "1sigma (one standard deviation, Notes of Tables 1-3)"
_T1 = "Mueller et al. 2021 (arXiv 2102.03570), Table 1, S reduction, 'Present'"
_T2 = "Mueller et al. 2021 (arXiv 2102.03570), Table 2, 'Minimum' column"
_T3 = "Mueller et al. 2021 (arXiv 2102.03570), Table 3, 'Minimum' column"
#: label, subs {atom index: mass}, (A0, B0, C0) MHz as printed, decimals, printed uncertainty in MHz.
SPECIES = [
    # Table 1 (S reduction, Present) 'main': 32040.68588 (49) | 7825.000761 (53) | 6280.728112 (50)
    {"label": "main", "subs": {},
     "abc_mhz": (32040.68588, 7825.000761, 6280.728112), "decimals": (5, 6, 6),
     "measured_sigma_mhz": (0.00049, 0.000053, 0.000050),
     "source": _T1,
     "note": ("Table 1, S reduction, 'Present'. The same table's A-reduction columns print A = "
              "32240.68387(51) and C = 6287.684168(62), 200 and 7 MHz off the S-reduction "
              "values (B differs by 0.045); they look like misprints and are not used here.")},
    # Table 2 (Minimum) '13C1': 32040.141 (4) | 7816.5529 (2) | 6275.2893 (2)
    {"label": "13C1", "subs": {0: M_C13},
     "abc_mhz": (32040.141, 7816.5529, 6275.2893), "decimals": (3, 4, 4),
     "measured_sigma_mhz": (0.004, 0.0002, 0.0002),
     "source": _T2,
     "note": ("Table 2, 'Minimum' column, which the paper calls the preferred parameter sets. "
              "13C on the carbonyl carbon C1.")},
    # Table 2 (Minimum) '13C2': 31174.389 (6) | 7709.4761 (1) | 6172.7465 (1)
    {"label": "13C2", "subs": {1: M_C13},
     "abc_mhz": (31174.389, 7709.4761, 6172.7465), "decimals": (3, 4, 4),
     "measured_sigma_mhz": (0.006, 0.0001, 0.0001),
     "source": _T2,
     "note": ("Table 2, 'Minimum' column (preferred). 13C on one of the two CH carbons. The "
              "'Maximum' column prints A = 31173.391(6), 1 MHz lower, not used.")},
    # Table 2 (Minimum) '18O': 32040.339 | 7344.8771 (3) | 5967.5319 (3)
    {"label": "18O", "subs": {3: M_O18},
     "abc_mhz": (32040.339, 7344.8771, 5967.5319), "decimals": (3, 4, 4),
     "measured_sigma_mhz": None,
     "printed_sigma_mhz": (None, 0.0003, 0.0003),
     "source": _T2,
     "note": ("Table 2, 'Minimum' column (preferred). A0 has no printed uncertainty because it "
              "was HELD FIXED: 'Parameters without uncertainties were estimated and kept fixed "
              "in the analyses'. printed_sigma_mhz keeps the two printed uncertainties. The "
              "'Maximum' column prints A = 32240.323(53), 200 MHz higher (looks like a "
              "misprint), not used.")},
    # Table 3 (Minimum) 'HD': 28049.092 (3) | 7510.3156 (1) | 5916.1823 (1)
    {"label": "HD", "subs": {4: M_D},
     "abc_mhz": (28049.092, 7510.3156, 5916.1823), "decimals": (3, 4, 4),
     "measured_sigma_mhz": (0.003, 0.0001, 0.0001),
     "source": _T3,
     "note": "Table 3, 'Minimum' column (preferred). D on one of the two CH carbons."},
    # Table 3 (Minimum) 'D2': 24535.524 (1) | 7254.9417 (1) | 5591.7853 (1)
    {"label": "D2", "subs": {4: M_D, 5: M_D},
     "abc_mhz": (24535.524, 7254.9417, 5591.7853), "decimals": (3, 4, 4),
     "measured_sigma_mhz": (0.001, 0.0001, 0.0001),
     "source": _T3,
     "note": "Table 3, 'Minimum' column (preferred). D on both CH carbons."},
]
#: Every species was used in the published structure fit; none is left out.
NOT_SCORED = ()

NOTES = {
    "vibrational_corrections": "first order, ae-MP2 with a triple zeta basis (primary structure); MP2 and B3LYP also printed (Table 4, json)",
    "electronic_term": "no statement found",
    "fixed_parameters": "no statement found for the structure fit; A0 of 18O was fixed in the spectroscopic fit",
    "structure_sigma_level": CYCLOPROPENONE_RE_SE_SIGMA_LEVEL,
}

# ── Entry, in the shape of dev/monofluoro_references.py ──────────────────────
ENTRY = {
    "key": "cyclopropenone",
    "name": "Cyclopropenone",
    "formula": "c-H2C3O",
    "elems": ELEMS,
    "atom_labels": ATOM_LABELS,
    "geometry": GEOMETRY_RE,
    "masses": np.array(PARENT_MASSES),
    "species": SPECIES,
    "structure_source": CYCLOPROPENONE_RE_SE_SOURCE,
    "structure_type": "r_e",
    # Largest printed bond uncertainty: 0.12 pm = 1.2 mA on r(CO), one standard deviation.
    "geometry_re_uncertainty_ma": 1.2,
    "constants_source": ("Mueller et al., Astron. Astrophys. (2021), arXiv 2102.03570: Tables 1, 2 and 3, S reduction, "
                         "I^r, one standard deviation; A0 of 18O fixed at an estimated value"),
    "bonds": {
        "C1=O": [(0, 3)],
        "C1-C2": [(0, 1), (0, 2)],
        "C2=C3": [(1, 2)],
        "C2-H": [(1, 4), (2, 5)],
    },
    "angles": {
        "O-C1-C2": [(3, 0, 1), (3, 0, 2)],
        "C3-C1-C2": [(2, 0, 1)],
        "C1-C2-H": [(0, 1, 4), (0, 2, 5)],
    },
    "alt_geometry_re": GEOMETRY_RE_MP2,
    "alt_geometry_re_source": "the same paper's Table 5, row 'r_e^SE (MP2)', one standard deviation",
    "alt_geometry_re_uncertainty_ma": 1.0,
    "notes": NOTES,
}
