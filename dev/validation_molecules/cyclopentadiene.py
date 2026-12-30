"""Validation-molecule entry: cyclopentadiene, c-C5H6 (C2v, 11 atoms). Standalone; needs only numpy.

Every number below is transcribed from a downloaded source; cyclopentadiene.numbers.json (same folder)
gives each one with its table, row and exact text line. The rows were read off the text by a parser
(the printed tokens are quoted above each species) and compared with page images.

Source (structure AND constants, ONE paper)
-------------------------------------------
Bonah, Helmstaedter, Guillemin, Schlemmer & Thorwirth, "Extending the rotational spectrum of
cyclopentadiene towards higher frequencies and vibrational states", arXiv 2501.09678v1 (16 Jan 2025),
https://arxiv.org/pdf/2501.09678 (journal version not read).

Structure (r_e^SE): Appendix D, pp. 9-10, z-matrix with two dummy atoms and the values "fc-CCSD(T)/ANO0
    / ae-CCSD(T)/cc-pwCVQZ / r_e^SE"; the third column is used. The CONFIDENCE LEVEL of its
    parenthesised uncertainties is NOT STATED. Fitted with STRFIT to the constants of nine species.
    The angles at C1 are printed against the C2 axis: a1 = 51.541(15) (so C2-C1-C5 = 2 a1 = 103.082)
    and a5 = 126.710(12) (so H-C1-H = 360 - 2 a5 = 106.580). r(C3-C4) is not printed; it follows
    from the ten printed parameters.
Ground-state constants: Table 1 (p. 3) for the parent and the three 13C species: S reduction, III^l
    representation, SPFIT, "Standard errors are given in parentheses". Table D.4 (p. 9) for the five
    deuterated species: three decimals, no uncertainties, reduction not stated for them.
Vibrational corrections: fc-CCSD(T)/ANO0 zero-point corrections (Table D.4, all nine species; printed
    corrections and semi-experimental equilibrium constants are in the json): "All experimental isotopic
    A0, B0, and C0 rotational constants were then corrected for the effects of zero-point vibration
    calculated at the fc-CCSD(T)/ANO0 level (see Tab. D.4) and the r_e^SE structure was derived with the
    STRFIT software [28]."
Electronic term: no statement found (searched the text for "electronic" and "g-tensor": no hit).
Fixed or restrained structural parameters: no statement found; all ten printed parameters carry an
    uncertainty, only the dummy-atom values (rd, a90, d90, d180, d0) do not.

Atom order (the paper's ring numbering, C1 = CH2): 0 C1, 1 C2, 2 C3, 3 C4, 4 C5, 5 H2, 6 H3, 7 H4, 8 H5,
    9 H1, 10 H1'. C1 at the origin, the C2 axis along +x, the ring in the xy plane, H1/H1' at +z/-z.

Doubts
    * The deuterated labels 1-d1, 1-d2, 1-d3 are not explained in words. 1-d1 = D on C1, 1-d2 = D on C2,
      1-d3 = D on C3 is the reading that reproduces the printed equilibrium constants (json, "checks").
    * Table D.4 (the input of the structure fit) and Table 1 differ by more than rounding for 2-13C B0
      (8040.425 / 8040.4326(14)), 3-13C B0 (8108.714 / 8108.7105(12)) and 3-13C A0 (8345.132 /
      8345.13300(94)). Both are kept as printed; the entry carries Table 1, the json also Table D.4.
"""

import numpy as np

# ── Masses (u) ───────────────────────────────────────────────────────────────
# Copied from dev/monofluoro_references.py (module constants):
M_H, M_D = 1.00782503207, 2.01410177812
M_C12, M_C13 = 12.0, 13.00335483507

ELEMS = ["C", "C", "C", "C", "C", "H", "H", "H", "H", "H", "H"]
ATOM_LABELS = ["C1", "C2", "C3", "C4", "C5", "H2", "H3", "H4", "H5", "H1", "H1'"]
PARENT_MASSES = [M_C12] * 5 + [M_H] * 6

# ── Equilibrium structure (Appendix D, pp. 9-10) ─────────────────────────────────────────────────
#: r_e^SE column: (value, uncertainty as printed). Å and degrees.
CYCLOPENTADIENE_RE_SE = {
    "C1-C2": (1.49906, 0.00034),              # r1 = r(C1-C2)  1.49906(34)
    "axis-C1-C2": (51.541, 0.015),            # a1 = angle(C2 axis, C1-C2) = half of C2-C1-C5  51.541(15)
    "C2=C3": (1.34635, 0.00035),              # r2 = r(C2=C3)  1.34635(35)
    "C1-C2=C3": (109.330, 0.024),             # a2 = a(C1-C2=C3)  109.330(24)
    "C2-H": (1.07865, 0.00024),               # r3 = r(C2-H)  1.07865(24)
    "C1-C2-H": (124.01, 0.11),                # a3 = a(C1-C2-H)  124.01(11)
    "C3-H": (1.07907, 0.00022),               # r4 = r(C3-H)  1.07907(22)
    "C2=C3-H": (126.082, 0.060),              # a4 = a(C2=C3-H)  126.082(60)
    "C1-H": (1.09441, 0.00017),               # r5 = r(C1-H)  1.09441(17)
    "axis-C1-H": (126.710, 0.012),            # a5 = angle(C2 axis, C1-H); H-C1-H = 360 - 2 a5  126.710(12)
}
CYCLOPENTADIENE_RE_SE_SIGMA_LEVEL = "not stated by the source"
#: Same rows, computed columns; no uncertainties, NOT references. Comparison only.
CYCLOPENTADIENE_RE_ANO0 = {
    "C1-C2": (1.515110, None),                # r1 = r(C1-C2)  1.515110
    "axis-C1-C2": (51.526426, None),          # a1 = angle(C2 axis, C1-C2) = half of C2-C1-C5  51.526426
    "C2=C3": (1.361296, None),                # r2 = r(C2=C3)  1.361296
    "C1-C2=C3": (109.368447, None),           # a2 = a(C1-C2=C3)  109.368447
    "C2-H": (1.087290, None),                 # r3 = r(C2-H)  1.087290
    "C1-C2-H": (124.008184, None),            # a3 = a(C1-C2-H)  124.008184
    "C3-H": (1.087975, None),                 # r4 = r(C3-H)  1.087975
    "C2=C3-H": (126.235302, None),            # a4 = a(C2=C3-H)  126.235302
    "C1-H": (1.102197, None),                 # r5 = r(C1-H)  1.102197
    "axis-C1-H": (126.576616, None),          # a5 = angle(C2 axis, C1-H); H-C1-H = 360 - 2 a5  126.576616
}
CYCLOPENTADIENE_RE_PWCVQZ = {
    "C1-C2": (1.500253, None),                # r1 = r(C1-C2)  1.500253
    "axis-C1-C2": (51.537508, None),          # a1 = angle(C2 axis, C1-C2) = half of C2-C1-C5  51.537508
    "C2=C3": (1.346357, None),                # r2 = r(C2=C3)  1.346357
    "C1-C2=C3": (109.329183, None),           # a2 = a(C1-C2=C3)  109.329183
    "C2-H": (1.078491, None),                 # r3 = r(C2-H)  1.078491
    "C1-C2-H": (124.075312, None),            # a3 = a(C1-C2-H)  124.075312
    "C3-H": (1.079202, None),                 # r4 = r(C3-H)  1.079202
    "C2=C3-H": (126.127498, None),            # a4 = a(C2=C3-H)  126.127498
    "C1-H": (1.093823, None),                 # r5 = r(C1-H)  1.093823
    "axis-C1-H": (126.701234, None),          # a5 = angle(C2 axis, C1-H); H-C1-H = 360 - 2 a5  126.701234
}
CYCLOPENTADIENE_RE_SE_SOURCE = (
    "r_e^SE, Bonah, Helmstaedter, Guillemin, Schlemmer & Thorwirth, arXiv 2501.09678 (2025), Appendix D "
    "(nine species, fc-CCSD(T)/ANO0 vibrational corrections, STRFIT): r(C1-C2) = 1.49906(34), "
    "r(C2=C3) = 1.34635(35), r(C2-H) = 1.07865(24), r(C3-H) = 1.07907(22), r(C1-H) = "
    "1.09441(17) A, axis-C1-C2 = 51.541(15), C1-C2=C3 = 109.330(24), C1-C2-H = 124.01(11), "
    "C2=C3-H = 126.082(60), axis-C1-H = 126.710(12) deg; uncertainty level not stated")
PARAM_ORDER = ("C1-C2", "axis-C1-C2", "C2=C3", "C1-C2=C3", "C2-H", "C1-C2-H", "C3-H", "C2=C3-H", "C1-H", "axis-C1-H")


def _turn(origin, back, r, angle_deg, sign):
    """In-plane atom at distance r from origin, angle back-origin-new = angle_deg, turned by sign."""
    u = (back - origin) / np.linalg.norm(back - origin)
    t = sign * np.radians(angle_deg)
    return origin + r * np.array([np.cos(t) * u[0] - np.sin(t) * u[1], np.sin(t) * u[0] + np.cos(t) * u[1], 0.0])


def cyclopentadiene_geometry_re(r1, a1, r2, a2, r3, a3, r4, a4, r5, a5):
    """Planar C2v ring from the paper's z-matrix parameters (Å, deg), in this file's atom order.

    C1 at the origin; C2 and C5 at angle a1 on either side of +x (the C2 axis); C3 (C4) from C2 (C5) on
    the ring side; H2 (H5) on the outer side of C2 (C5); H3 (H4) on the outer side of C3 (C4); H1 and
    H1' in the xz plane at angle a5 from +x.
    """
    t = np.radians(a1)
    c1 = np.zeros(3)
    c2 = r1 * np.array([np.cos(t), np.sin(t), 0.0])
    c3 = _turn(c2, c1, r2, a2, +1.0)
    h2 = _turn(c2, c1, r3, a3, -1.0)
    h3 = _turn(c3, c2, r4, a4, -1.0)
    mirror = np.array([1.0, -1.0, 1.0])
    p = np.radians(a5)
    h1 = r5 * np.array([np.cos(p), 0.0, np.sin(p)])
    return np.array([c1, c2, c3, c3 * mirror, c2 * mirror, h2, h3, h3 * mirror, h2 * mirror,
                     h1, h1 * np.array([1.0, 1.0, -1.0])])


GEOMETRY_RE = cyclopentadiene_geometry_re(*(CYCLOPENTADIENE_RE_SE[k][0] for k in PARAM_ORDER))

# ── Ground-state constants ───────────────────────────────────────────────────────────────────────
CONSTANTS_REDUCTION = ("Table 1: Watson S reduction, III^l representation (SPFIT); Table D.4: not stated for the "
                       "deuterated species")
SIGMA_LEVEL_CONSTANTS = "standard errors (Table 1); none printed in Table D.4"
_T1 = "Bonah et al., arXiv 2501.09678, Table 1, p. 3 (S reduction, III^l)"
_D4 = "Bonah et al., arXiv 2501.09678, Table D.4, p. 9 (refit of Damiani et al.'s lines)"
#: label, subs {atom index: mass}, (A0, B0, C0) MHz as printed, decimals, printed uncertainty in MHz.
SPECIES = [
    # Table 1 'c-C5H6': 8426.108 825(35) | 8225.640 352(33) | 4271.437 296(30)
    {"label": "c-C5H6 (parent)", "subs": {},
     "abc_mhz": (8426.108825, 8225.640352, 4271.437296), "decimals": (6, 6, 6),
     "measured_sigma_mhz": (0.000035, 0.000033, 0.000030),
     "source": _T1,
     "note": ("Table 1, c-C5H6; the structure fit used the same constants rounded to 3 decimals"
              " (Table D.4).")},
    # Table 1 '1-13C': 8226.0534(18) | 8219.4832(18) | 4217.759 07(40)
    {"label": "1-13C", "subs": {0: M_C13},
     "abc_mhz": (8226.0534, 8219.4832, 4217.75907), "decimals": (4, 4, 5),
     "measured_sigma_mhz": (0.0018, 0.0018, 0.00040),
     "source": _T1,
     "note": ("Table 1, 1-13C (the CH2 carbon). The paper: 'When substituting the 1-C atom, the"
              " a- and b-axes are swapped.' A0 >= B0 >= C0 here as printed.")},
    # Table 1 '2-13C': 8420.043 51(98) | 8040.4326(14) | 4219.409 81(37)
    {"label": "2-13C", "subs": {1: M_C13},
     "abc_mhz": (8420.04351, 8040.4326, 4219.40981), "decimals": (5, 4, 5),
     "measured_sigma_mhz": (0.00098, 0.0014, 0.00037),
     "source": _T1,
     "note": ("Table 1, 2-13C (one of the two carbons bonded to CH2). Table D.4, the input of "
              "the structure fit, prints B0 = 8040.425, 7.6 kHz (5 standard errors) below Table"
              " 1's 8040.4326(14).")},
    # Table 1 '3-13C': 8345.133 00(94) | 8108.7105(12) | 4219.064 93(33)
    {"label": "3-13C", "subs": {2: M_C13},
     "abc_mhz": (8345.13300, 8108.7105, 4219.06493), "decimals": (5, 4, 5),
     "measured_sigma_mhz": (0.00094, 0.0012, 0.00033),
     "source": _T1,
     "note": ("Table 1, 3-13C. Table D.4 prints A0 = 8345.132 and B0 = 8108.714 against "
              "8345.13300(94) and 8108.7105(12) here.")},
    # Table D.4 '1-d1': 8129.952 | 7859.534 | 4145.090
    {"label": "1-d1", "subs": {9: M_D},
     "abc_mhz": (8129.952, 7859.534, 4145.090), "decimals": (3, 3, 3),
     "measured_sigma_mhz": None,
     "source": _D4,
     "note": ("Table D.4; no uncertainty printed for A0, B0, C0. Refit by this paper of Damiani"
              " et al.'s lines with the quartic centrifugal distortion constants fixed to "
              "fc-CCSD(T)/ANO0 values; reduction and representation not stated for the "
              "deuterated species. One D on the CH2 carbon C1, out of the ring plane.")},
    # Table D.4 '1-d2': 8414.045 | 7591.889 | 4091.154
    {"label": "1-d2", "subs": {5: M_D},
     "abc_mhz": (8414.045, 7591.889, 4091.154), "decimals": (3, 3, 3),
     "measured_sigma_mhz": None,
     "source": _D4,
     "note": ("Table D.4; no uncertainty printed for A0, B0, C0. Refit by this paper of Damiani"
              " et al.'s lines with the quartic centrifugal distortion constants fixed to "
              "fc-CCSD(T)/ANO0 values; reduction and representation not stated for the "
              "deuterated species. Printed label '1-d2'; it is read as one D on C2 (confirmed "
              "by the rigid-rotor check, not stated in words).")},
    # Table D.4 '1-d3': 8307.036 | 7678.126 | 4090.254
    {"label": "1-d3", "subs": {6: M_D},
     "abc_mhz": (8307.036, 7678.126, 4090.254), "decimals": (3, 3, 3),
     "measured_sigma_mhz": None,
     "source": _D4,
     "note": ("Table D.4; no uncertainty printed for A0, B0, C0. Refit by this paper of Damiani"
              " et al.'s lines with the quartic centrifugal distortion constants fixed to "
              "fc-CCSD(T)/ANO0 values; reduction and representation not stated for the "
              "deuterated species. Printed label '1-d3'; it is read as one D on C3 (confirmed "
              "by the rigid-rotor check, not stated in words).")},
    # Table D.4 '1,2,3,4,5-d5': 7007.858 | 6681.888 | 3529.302
    {"label": "1,2,3,4,5-d5", "subs": {5: M_D, 6: M_D, 7: M_D, 8: M_D, 9: M_D},
     "abc_mhz": (7007.858, 6681.888, 3529.302), "decimals": (3, 3, 3),
     "measured_sigma_mhz": None,
     "source": _D4,
     "note": ("Table D.4; no uncertainty printed for A0, B0, C0. Refit by this paper of Damiani"
              " et al.'s lines with the quartic centrifugal distortion constants fixed to "
              "fc-CCSD(T)/ANO0 values; reduction and representation not stated for the "
              "deuterated species. One D on every carbon, so C1 keeps one H. The text gives A0 "
              "= 7007.857(11) MHz for this fit, against 7007.858 in Table D.4, and calls the "
              "7707.857(5) of Damiani et al. a typo.")},
    # Table D.4 'd6': 6608.398 | 6607.340 | 3444.129
    {"label": "d6", "subs": {5: M_D, 6: M_D, 7: M_D, 8: M_D, 9: M_D, 10: M_D},
     "abc_mhz": (6608.398, 6607.340, 3444.129), "decimals": (3, 3, 3),
     "measured_sigma_mhz": None,
     "source": _D4,
     "note": ("Table D.4; no uncertainty printed for A0, B0, C0. Refit by this paper of Damiani"
              " et al.'s lines with the quartic centrifugal distortion constants fixed to "
              "fc-CCSD(T)/ANO0 values; reduction and representation not stated for the "
              "deuterated species. Fully deuterated.")},
]
#: Every species was used in the published structure fit; none is left out.
NOT_SCORED = ()

NOTES = {
    "vibrational_corrections": "fc-CCSD(T)/ANO0, Table D.4 of the same paper (values in the json)",
    "electronic_term": "no statement found",
    "fixed_parameters": "no statement found; all ten structural parameters carry an uncertainty",
    "structure_sigma_level": CYCLOPENTADIENE_RE_SE_SIGMA_LEVEL,
}

# ── Entry, in the shape of dev/monofluoro_references.py ──────────────────────
ENTRY = {
    "key": "cyclopentadiene",
    "name": "Cyclopentadiene",
    "formula": "c-C5H6",
    "elems": ELEMS,
    "atom_labels": ATOM_LABELS,
    "geometry": GEOMETRY_RE,
    "masses": np.array(PARENT_MASSES),
    "species": SPECIES,
    "structure_source": CYCLOPENTADIENE_RE_SE_SOURCE,
    "structure_type": "r_e",
    # Largest printed bond uncertainty: 0.35 mA (C2=C3); level not stated.
    "geometry_re_uncertainty_ma": 0.35,
    "constants_source": ("Bonah et al., arXiv 2501.09678 (2025): Table 1 (parent and 13C species, S reduction, "
                         "III^l, standard errors) and Table D.4 (deuterated species, no uncertainties)"),
    "bonds": {
        "C1-C2": [(0, 1), (0, 4)],
        "C2=C3": [(1, 2), (4, 3)],
        "C3-C4": [(2, 3)],             # dependent, not printed
        "C2-H": [(1, 5), (4, 8)],
        "C3-H": [(2, 6), (3, 7)],
        "C1-H": [(0, 9), (0, 10)],
    },
    # The paper prints axis-C1-C2 and axis-C1-H, half of C2-C1-C5 and (360 - H-C1-H) / 2.
    "angles": {
        "C2-C1-C5": [(1, 0, 4)],
        "C1-C2=C3": [(0, 1, 2), (0, 4, 3)],
        "C1-C2-H": [(0, 1, 5), (0, 4, 8)],
        "C2=C3-H": [(1, 2, 6), (4, 3, 7)],
        "H-C1-H": [(9, 0, 10)],
    },
    "notes": NOTES,
}
