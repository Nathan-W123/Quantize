"""Validation-molecule entry: methacrylonitrile, CH2=C(CH3)CN (Cs, 10 atoms). Standalone; needs only numpy.

Every number below is transcribed from a downloaded source; methacrylonitrile.numbers.json (same folder)
gives each one with its table and exact text line. The species rows were read off the text by a parser
(the printed tokens are quoted above each species).

Source (structure AND constants, ONE thesis)
--------------------------------------------
Houston H. Smith, "Rotational and Structural Analyses of Astrochemically Relevant Molecules", PhD
thesis, University of Wisconsin-Madison (2023), chapter 6 and Appendix A,
https://asset.library.wisc.edu/1711.dl/RKQVOF6DG6X3S8D/R/file-2c898.pdf (PDF page = thesis page + 24).

Structure (primary, r_e^SE): Table 6.4 (thesis p. 177), column "reSE CCSD(T)/cc-pCVTZ", N_iso = 32.
    Uncertainties are 2σ (Fig. 6.6 caption: "with 2σ statistical uncertainties"; text: "The 2σ
    statistical uncertainties for the bond distances are all <= 0.0008 Å"). Table S-V (thesis p. 236)
    prints the same fit with last-digit differences (e.g. C2-C4 1.4397(8), C3-C2-C1 124.577(53)).
Structure (second, alt_geometry_re): Table S-V, the column with footnote a, "All structural parameters
    were varied during the least-squares fit of xrefit" (C2-C4-N = 177.01(88)).
Ground-state constants: S reduction, I^r representation: Table S-I (thesis p. 194) for the parent and
    Table S-III (pp. 204-212) for the 33 others, S-reduced as in the other entries. The A-reduced
    constants (Table 6.1 for the parent, Tables 6.2 and S-II for the others) are kept per species as
    abc_a_reduction_mhz (B0 and C0 differ by about 0.02 MHz) and with uncertainties in the json.
    The confidence level of the parenthesised uncertainties is not stated.
What the structure fit used: the determinable constants averaged over the A and S reductions (Table S-IV,
    in the json), not the reduced constants themselves.
Vibrational corrections and electronic term: BOTH included, CCSD(T)/cc-pCVTZ: "The respective
    determinable rotational constants were averaged together and input into xrefit along with
    vibration-rotation interaction and electron-mass distribution corrections predicted at the
    CCSD(T)/cc-pCVTZ level of theory." The corrections and B_e themselves are NOT printed; Table 6.3
    prints only the inertial defects before and after correction (in the json).
Fixed structural parameter: C2-C4-N = 177.997 deg, "Parameter held fixed at BTE value": "an angle,
    C2-C4-N, was held fixed at the determined BTE value because the structure determined with all
    parameters varying resulted in statistical uncertainties significantly higher".

Atom order (the thesis' numbering, Fig. 6.1 and 6.6; N is atom 5): 0 C1 (=CH2), 1 C2, 2 C3 (methyl), 3 C4
    (nitrile), 4 N, 5 H6 (on C1, on the nitrile side), 6 H7 (on C1, on the methyl side), 7 H8 (methyl,
    in plane, anti to C4), 8 H9 and 9 H10 (methyl, out of plane, dihedral C4-C2-C3-H = +59.505 / -59.505).
    Labels: 1-2Hcis = D at H6, 1-2Htrans = D at H7, 3-2Hanti = D at H8, 3-2Hgauche = D at H9 or H10
    (mirror images); C2 at the origin, C1 on +x, the heavy atoms in the xy plane, C3 on +y.

Doubts
    * cis / trans are not defined in words. cis = H6 (nitrile side), trans = H7 is the reading that fits the
      constants; the opposite one misses A0 and B0 by 3.5 to 6 %.
    * The sense of the C2-C4-N bend is not stated. With N bent away from C1 (toward the methyl side; C1-C2-C4-N
      dihedral 180) (B0 - Be)/Be is nearly the same for all 34 species (A -0.76 to -0.66 %); with the opposite
      sense it is not (A -1.45 to -0.76 %, B -0.18 to +0.36 %).
    * Which two isotopologues were left out of the 32 is not named; Fig. 6.7's list lacks
      [1,1,3,3,3-2H, 4-13C] and [1,1,3,3,3-2H, 15N] ("the inability to precisely determine the rotational
      constants for two heavy-atom substituted isotopologues of the perdeuterio").
    * Table S-IV's [1-13C] and [3-13C] columns, and those of [1,1,3,3,3-2H, 1-13C] and [1,1,3,3,3-2H, 3-13C], are
      swapped against Tables 6.2, S-II and S-III (whose labels fit the structure), and its caption says "ketene
      isotopologues". Table S-IV is not used here.
    * Parent: Fit I (89 kHz rms) and Fit II (47 kHz) differ by up to 9 kHz (A0); Fit II is the one used in the
      structure determination, although the text calls Fit I "the more reliable determination".
"""

import numpy as np

# ── Masses (u) ───────────────────────────────────────────────────────────────
# Copied from dev/monofluoro_references.py (module constants):
M_H, M_D = 1.00782503207, 2.01410177812
M_C12, M_C13 = 12.0, 13.00335483507
M_N14 = 14.0030740048
# As in the pyrimidine and thiazole entries (NIST, read 2026-11-26): 15N 15.00010889888(64).
M_N15 = 15.00010889888

ELEMS = ["C", "C", "C", "C", "N", "H", "H", "H", "H", "H"]
ATOM_LABELS = ["C1 (=CH2)", "C2", "C3 (methyl)", "C4 (nitrile)", "N", "H6 (cis)", "H7 (trans)", "H8 (anti)",
               "H9 (gauche)", "H10 (gauche)"]
PARENT_MASSES = [M_C12, M_C12, M_C12, M_C12, M_N14, M_H, M_H, M_H, M_H, M_H]

# ── Equilibrium structures ───────────────────────────────────────────────────────────────────────
#: Table 6.4, r_e^SE: (value, uncertainty as printed, 2σ). Å and degrees; None = held fixed.
METHACRYLONITRILE_RE_SE = {
    "C1=C2": (1.3368, 0.0007),            # rC1-C2  1.3368 (7)
    "C2-C3": (1.5001, 0.0007),            # rC2-C3  1.5001 (7)
    "C2-C4": (1.4396, 0.0008),            # rC2-C4  1.4396 (8)
    "C4-N": (1.1576, 0.0006),             # rC4-N  1.1576 (6)
    "C1-H6": (1.0795, 0.0005),            # rC1-H6  1.0795 (5)
    "C1-H7": (1.0801, 0.0004),            # rC1-H7  1.0801 (4)
    "C3-H8": (1.0865, 0.0004),            # rC3-H8  1.0865 (4)
    "C3-H9/H10": (1.0888, 0.0002),        # rC3-H9/H10  1.0888 (2)
    "C3-C2=C1": (124.575, 0.053),         # C3-C2-C1  124.575 (53)
    "C1=C2-C4": (119.215, 0.044),         # C1-C2-C4  119.215 (44)
    "C2-C4-N": (177.997, None),           # C2-C4-N  [177.997]  held fixed at the BTE value
    "C2=C1-H6": (121.337, 0.053),         # C2-C1-H6  121.337 (53)
    "C2=C1-H7": (120.242, 0.048),         # C2-C1-H7  120.242 (48)
    "C2-C3-H8": (110.179, 0.037),         # C2-C3-H8  110.179 (37)
    "C2-C3-H9/H10": (110.581, 0.021),     # C2-C3-H9/H10  110.581 (21)
    "C4-C2-C3-H9": (59.505, 0.027),       # C4-C2-C3-H9  59.505 (27)
}
METHACRYLONITRILE_RE_SE_SIGMA_LEVEL = "2sigma"   # as stated by the source
#: The same, halved to 1σ (arithmetic on the printed 2σ, nothing else).
METHACRYLONITRILE_RE_SE_1SIGMA = {k: (v, None if u is None else u / 2.0)
                                  for k, (v, u) in METHACRYLONITRILE_RE_SE.items()}
#: Table S-V, first column: the same fit as Table 6.4 (C2-C4-N fixed), printed with small last-digit differences.
METHACRYLONITRILE_RE_SE_TABLE_SV = {
    "C1=C2": (1.3368, 0.0007),            # rC1-C2  1.3368 (7)
    "C2-C3": (1.5001, 0.0007),            # rC2-C3  1.5001 (7)
    "C2-C4": (1.4397, 0.0008),            # rC2-C4  1.4397 (8)
    "C4-N": (1.1576, 0.0006),             # rC4-N  1.1576 (6)
    "C1-H6": (1.0795, 0.0005),            # rC1-H6  1.0795 (5)
    "C1-H7": (1.0802, 0.0004),            # rC1-H7  1.0802 (4)
    "C3-H8": (1.0865, 0.0004),            # rC3-H8  1.0865 (4)
    "C3-H9/H10": (1.0888, 0.0002),        # rC3-H9/H10  1.0888 (2)
    "C3-C2=C1": (124.577, 0.053),         # C3-C2-C1  124.577 (53)
    "C1=C2-C4": (119.213, 0.045),         # C1-C2-C4  119.213 (45)
    "C2-C4-N": (177.997, None),           # C2-C4-N  [177.997]  held fixed at the BTE value
    "C2=C1-H6": (121.339, 0.053),         # C2-C1-H6  121.339 (53)
    "C2=C1-H7": (120.240, 0.048),         # C2-C1-H7  120.240 (48)
    "C2-C3-H8": (110.178, 0.037),         # C2-C3-H8  110.178 (37)
    "C2-C3-H9/H10": (110.582, 0.021),     # C2-C3-H9/H10  110.582 (21)
    "C4-C2-C3-H9": (59.505, 0.027),       # C4-C2-C3-H9  59.505 (27)
}
#: Table S-V, footnote a column: all structural parameters varied, 2σ.
METHACRYLONITRILE_RE_SE_ALL_VARIED = {
    "C1=C2": (1.340, 0.003),              # rC1-C2  1.340 (3)
    "C2-C3": (1.497, 0.003),              # rC2-C3  1.497 (3)
    "C2-C4": (1.4393, 0.0009),            # rC2-C4  1.4393 (9)
    "C4-N": (1.159, 0.001),               # rC4-N  1.159 (1)
    "C1-H6": (1.0796, 0.0005),            # rC1-H6  1.0796 (5)
    "C1-H7": (1.0802, 0.0004),            # rC1-H7  1.0802 (4)
    "C3-H8": (1.0865, 0.0004),            # rC3-H8  1.0865 (4)
    "C3-H9/H10": (1.0888, 0.0002),        # rC3-H9/H10  1.0888 (2)
    "C3-C2=C1": (124.578, 0.052),         # C3-C2-C1  124.578 (52)
    "C1=C2-C4": (118.71, 0.45),           # C1-C2-C4  118.71 (45)
    "C2-C4-N": (177.01, 0.88),            # C2-C4-N  177.01 (88)
    "C2=C1-H6": (121.406, 0.078),         # C2-C1-H6  121.406 (78)
    "C2=C1-H7": (120.182, 0.068),         # C2-C1-H7  120.182 (68)
    "C2-C3-H8": (110.246, 0.073),         # C2-C3-H8  110.246 (73)
    "C2-C3-H9/H10": (110.554, 0.033),     # C2-C3-H9/H10  110.554 (33)
    "C4-C2-C3-H9": (59.483, 0.034),       # C4-C2-C3-H9  59.483 (34)
}
METHACRYLONITRILE_RE_SE_SOURCE = (
    "r_e^SE, H. H. Smith, PhD thesis, University of Wisconsin-Madison (2023), Table 6.4 (32 isotopologues, "
    "CCSD(T)/cc-pCVTZ vibration-rotation and electron-mass corrections): C1-C2 = 1.3368 (7), C2-C3 = 1.5001 (7), "
    "C2-C4 = 1.4396 (8), C4-N = 1.1576 (6), C1-H6 = 1.0795 (5), C1-H7 = 1.0801 (4), C3-H8 = 1.0865 (4), "
    "C3-H9/H10 = 1.0888 (2) A, C3-C2-C1 = 124.575 (53), C1-C2-C4 = 119.215 (44), C2-C4-N = [177.997] fixed, "
    "C2-C1-H6 = 121.337 (53), C2-C1-H7 = 120.242 (48), C2-C3-H8 = 110.179 (37), C2-C3-H9/H10 = 110.581 (21), "
    "C4-C2-C3-H9/H10 = +-59.505 (27) deg, 2-sigma")
PARAM_ORDER = ("C1=C2", "C2-C3", "C2-C4", "C4-N", "C1-H6", "C1-H7", "C3-H8", "C3-H9/H10", "C3-C2=C1", "C1=C2-C4",
               "C2-C4-N", "C2=C1-H6", "C2=C1-H7", "C2-C3-H8", "C2-C3-H9/H10", "C4-C2-C3-H9")


def _zmat(a, b, c, r, ang, dih):
    """Atom d with |c-d| = r, angle b-c-d = ang and dihedral a-b-c-d = dih (deg)."""
    bc = (c - b) / np.linalg.norm(c - b)
    n = np.cross(b - a, bc)
    n /= np.linalg.norm(n)
    m = np.cross(n, bc)
    th, ph = np.radians(ang), np.radians(dih)
    return c + r * (-np.cos(th) * bc + np.sin(th) * (np.cos(ph) * m + np.sin(ph) * n))


def methacrylonitrile_geometry_re(r12, r23, r24, r4n, r16, r17, r38, r39, a321, a124, a24n, a216, a217, a238,
                                  a239, d4239):
    """Methacrylonitrile (Cs; Å, deg) in the atom order C1, C2, C3, C4, N, H6, H7, H8, H9, H10.

    C2 at the origin, C1 on +x, C3 and C4 in the xy plane on opposite sides. N: dihedral C1-C2-C4-N = 180
    (bent away from C1). H6: cis to C4; H7: cis to C3; H8: dihedral C4-C2-C3-H8 = 180; H9/H10: +-d4239.
    """
    c2 = np.zeros(3)
    c1 = np.array([r12, 0.0, 0.0])
    t3, t4 = np.radians(a321), -np.radians(a124)
    c3 = r23 * np.array([np.cos(t3), np.sin(t3), 0.0])
    c4 = r24 * np.array([np.cos(t4), np.sin(t4), 0.0])
    n5 = _zmat(c1, c2, c4, r4n, a24n, 180.0)
    h6 = _zmat(c4, c2, c1, r16, a216, 0.0)
    h7 = _zmat(c3, c2, c1, r17, a217, 0.0)
    h8 = _zmat(c4, c2, c3, r38, a238, 180.0)
    h9 = _zmat(c4, c2, c3, r39, a239, +d4239)
    h10 = _zmat(c4, c2, c3, r39, a239, -d4239)
    return np.array([c1, c2, c3, c4, n5, h6, h7, h8, h9, h10])


#: Dihedrals the bond and angle lists cannot hold (name, atom indices), for the checks.
CHECK_DIHEDRALS = [("C1-C2-C4-N", (0, 1, 3, 4)), ("C4-C2-C1-H6", (3, 1, 0, 5)), ("C3-C2-C1-H7", (2, 1, 0, 6)),
                   ("C4-C2-C3-H8", (3, 1, 2, 7)), ("C4-C2-C3-H9", (3, 1, 2, 8)), ("C4-C2-C3-H10", (3, 1, 2, 9))]

GEOMETRY_RE = methacrylonitrile_geometry_re(*(METHACRYLONITRILE_RE_SE[k][0] for k in PARAM_ORDER))
GEOMETRY_RE_ALL_VARIED = methacrylonitrile_geometry_re(
    *(METHACRYLONITRILE_RE_SE_ALL_VARIED[k][0] for k in PARAM_ORDER))

# ── Ground-state constants ───────────────────────────────────────────────────────────────────────
CONSTANTS_REDUCTION = "Watson S reduction, I^r representation (abc_a_reduction_mhz: A reduction, I^r)"
SIGMA_LEVEL_CONSTANTS = "not stated by the source (printed parenthesised uncertainties)"
#: Parent, A reduction, Table 6.1: (A0, B0, C0) MHz and the printed uncertainties.
PARENT_A_REDUCTION = {
    "Current Work Fit I": ((9291.31245, 4166.48697, 2924.60173), (0.00035, 0.00022, 0.00021)),
    "Current Work Fit II": ((9291.32169, 4166.48195, 2924.60355), (0.00066, 0.00041, 0.00039)),
}
_S1 = "H. H. Smith thesis (2023), Table S-I, p. 194 (S reduction, I^r, 'Version 2')"
_S3 = "H. H. Smith thesis (2023), Table S-III, pp. 204-212 (S reduction, I^r, 'Present Work')"
#: label, subs {atom index: mass}, (A0, B0, C0) MHz as printed, decimals, printed uncertainty in MHz.
SPECIES = [
    # Table S-I (S reduction, Version 2): 9291.31630 (57) | 4166.46243 (39) | 2924.62307 (37)
    {"label": "C4H5N (parent)", "subs": {},
     "abc_mhz": (9291.31630, 4166.46243, 2924.62307), "decimals": (5, 5, 5),
     "measured_sigma_mhz": (0.00057, 0.00039, 0.00037),
     "abc_a_reduction_mhz": (9291.32169, 4166.48195, 2924.60355),
     "source": _S1,
     "note": ("Table S-I, S reduction, 'Version 2' (Fit II, 2376 lines; XIAM with methyl "
              "internal rotation). The thesis: 'The rotational constants from Fit II will be "
              "used in the structure determination'. A-reduction Fit I and Fit II are kept in "
              "PARENT_A_REDUCTION.")},
    # Table S-III '[1-13C]': 9020.083 (15) | 4125.8424 (39) | 2877.50747 (20)
    {"label": "[1-13C]", "subs": {0: M_C13},
     "abc_mhz": (9020.083, 4125.8424, 2877.50747), "decimals": (3, 4, 5),
     "measured_sigma_mhz": (0.015, 0.0039, 0.00020),
     "abc_a_reduction_mhz": (9020.071, 4125.8648, 2877.49168),
     "source": _S3,
     "note": ("Table S-III (thesis p. 204), distorted-rotor (ASFIT) fit. Only lines without "
              "resolved A/E methyl-rotor splitting were measured. Table S-IV prints this "
              "species' determinable constants under the label of the other one ([1-13C] and "
              "[3-13C] columns swapped).")},
    # Table S-III '[2-13C]': 9290.38 (15) | 4158.383 (33) | 2920.61811 (34)
    {"label": "[2-13C]", "subs": {1: M_C13},
     "abc_mhz": (9290.38, 4158.383, 2920.61811), "decimals": (2, 3, 5),
     "measured_sigma_mhz": (0.15, 0.033, 0.00034),
     "abc_a_reduction_mhz": (9290.32, 4158.418, 2920.60185),
     "source": _S3,
     "note": ("Table S-III (thesis p. 204), distorted-rotor (ASFIT) fit. Only lines without "
              "resolved A/E methyl-rotor splitting were measured.")},
    # Table S-III '[3-13C]': 9053.0262 (44) | 4114.65224 (45) | 2875.38850 (23)
    {"label": "[3-13C]", "subs": {2: M_C13},
     "abc_mhz": (9053.0262, 4114.65224, 2875.38850), "decimals": (4, 5, 5),
     "measured_sigma_mhz": (0.0044, 0.00045, 0.00023),
     "abc_a_reduction_mhz": (9053.0230, 4114.67031, 2875.37323),
     "source": _S3,
     "note": ("Table S-III (thesis p. 204), distorted-rotor (ASFIT) fit. Only lines without "
              "resolved A/E methyl-rotor splitting were measured. Table S-IV prints this "
              "species' determinable constants under the label of the other one ([1-13C] and "
              "[3-13C] columns swapped).")},
    # Table S-III '[4-13C]': 9291.1635 (78) | 4136.4250 (13) | 2909.86401 (29)
    {"label": "[4-13C]", "subs": {3: M_C13},
     "abc_mhz": (9291.1635, 4136.4250, 2909.86401), "decimals": (4, 4, 5),
     "measured_sigma_mhz": (0.0078, 0.0013, 0.00029),
     "abc_a_reduction_mhz": (9291.1612, 4136.4437, 2909.84776),
     "source": _S3,
     "note": ("Table S-III (thesis p. 204), distorted-rotor (ASFIT) fit. Only lines without "
              "resolved A/E methyl-rotor splitting were measured.")},
    # Table S-III '[15N]': 9289.40 (12) | 4023.260 (24) | 2853.16809 (37)
    {"label": "[15N]", "subs": {4: M_N15},
     "abc_mhz": (9289.40, 4023.260, 2853.16809), "decimals": (2, 3, 5),
     "measured_sigma_mhz": (0.12, 0.024, 0.00037),
     "abc_a_reduction_mhz": (9289.46, 4023.271, 2853.15251),
     "source": _S3,
     "note": ("Table S-III (thesis p. 205), distorted-rotor (ASFIT) fit. Only lines without "
              "resolved A/E methyl-rotor splitting were measured.")},
    # Table S-III '[1-2Hcis]': 8535.431 (11) | 4157.5517 (38) | 2841.10356 (56)
    {"label": "[1-2Hcis]", "subs": {5: M_D},
     "abc_mhz": (8535.431, 4157.5517, 2841.10356), "decimals": (3, 4, 5),
     "measured_sigma_mhz": (0.011, 0.0038, 0.00056),
     "abc_a_reduction_mhz": (8535.428, 4157.5686, 2841.08838),
     "source": _S3,
     "note": ("Table S-III (thesis p. 205), distorted-rotor (ASFIT) fit. Only lines without "
              "resolved A/E methyl-rotor splitting were measured.")},
    # Table S-III '[1-2Htrans]': 9004.7012 (97) | 4007.94913 (91) | 2818.22159 (54)
    {"label": "[1-2Htrans]", "subs": {6: M_D},
     "abc_mhz": (9004.7012, 4007.94913, 2818.22159), "decimals": (4, 5, 5),
     "measured_sigma_mhz": (0.0097, 0.00091, 0.00054),
     "abc_a_reduction_mhz": (9004.6838, 4007.96416, 2818.20879),
     "source": _S3,
     "note": ("Table S-III (thesis p. 205), distorted-rotor (ASFIT) fit. Only lines without "
              "resolved A/E methyl-rotor splitting were measured.")},
    # Table S-III '[3-2Hanti]': 9121.4623 (78) | 3990.10201 (59) | 2821.10674 (47)
    {"label": "[3-2Hanti]", "subs": {7: M_D},
     "abc_mhz": (9121.4623, 3990.10201, 2821.10674), "decimals": (4, 5, 5),
     "measured_sigma_mhz": (0.0078, 0.00059, 0.00047),
     "abc_a_reduction_mhz": (9121.4543, 3990.11748, 2821.09365),
     "source": _S3,
     "note": "Table S-III (thesis p. 205), distorted-rotor (ASFIT) fit."},
    # Table S-III '[3-2Hgauche]': 8662.2963 (75) | 4109.79230 (54) | 2855.09844 (85)
    {"label": "[3-2Hgauche]", "subs": {8: M_D},
     "abc_mhz": (8662.2963, 4109.79230, 2855.09844), "decimals": (4, 5, 5),
     "measured_sigma_mhz": (0.0075, 0.00054, 0.00085),
     "abc_a_reduction_mhz": (8662.2956, 4109.80874, 2855.08247),
     "source": _S3,
     "note": "Table S-III (thesis p. 206), distorted-rotor (ASFIT) fit."},
    # Table S-III '[1,1-2H]': 8317.002 (10) | 3997.7138 (39) | 2742.23883 (51)
    {"label": "[1,1-2H]", "subs": {5: M_D, 6: M_D},
     "abc_mhz": (8317.002, 3997.7138, 2742.23883), "decimals": (3, 4, 5),
     "measured_sigma_mhz": (0.010, 0.0039, 0.00051),
     "abc_a_reduction_mhz": (8317.003, 3997.7284, 2742.22544),
     "source": _S3,
     "note": ("Table S-III (thesis p. 207), distorted-rotor (ASFIT) fit. Only lines without "
              "resolved A/E methyl-rotor splitting were measured.")},
    # Table S-III '[1-2Hcis, 3-2Hanti]': 8372.5638 (59) | 3985.15953 (57) | 2742.71271 (44)
    {"label": "[1-2Hcis, 3-2Hanti]", "subs": {5: M_D, 7: M_D},
     "abc_mhz": (8372.5638, 3985.15953, 2742.71271), "decimals": (4, 5, 5),
     "measured_sigma_mhz": (0.0059, 0.00057, 0.00044),
     "abc_a_reduction_mhz": (8372.5550, 3985.17468, 2742.7013),
     "source": _S3,
     "note": "Table S-III (thesis p. 207), distorted-rotor (ASFIT) fit."},
    # Table S-III '[1-2Hcis, 3-2Hgauche]': 7979.3479 (49) | 4103.41515 (53) | 2773.79952 (91)
    {"label": "[1-2Hcis, 3-2Hgauche]", "subs": {5: M_D, 8: M_D},
     "abc_mhz": (7979.3479, 4103.41515, 2773.79952), "decimals": (4, 5, 5),
     "measured_sigma_mhz": (0.0049, 0.00053, 0.00091),
     "abc_a_reduction_mhz": (7979.3456, 4103.43120, 2773.78490),
     "source": _S3,
     "note": "Table S-III (thesis p. 207), distorted-rotor (ASFIT) fit."},
    # Table S-III '[1-2Htrans, 3-2Hanti]': 8807.6456 (77) | 3854.65343 (68) | 2723.43244 (46)
    {"label": "[1-2Htrans, 3-2Hanti]", "subs": {6: M_D, 7: M_D},
     "abc_mhz": (8807.6456, 3854.65343, 2723.43244), "decimals": (4, 5, 5),
     "measured_sigma_mhz": (0.0077, 0.00068, 0.00046),
     "abc_a_reduction_mhz": (8807.6316, 3854.66817, 2723.42121),
     "source": _S3,
     "note": "Table S-III (thesis p. 207), distorted-rotor (ASFIT) fit."},
    # Table S-III '[1-2Htrans, 3-2Hgauche]': 8381.8630 (53) | 3961.90597 (46) | 2753.34444 (79)
    {"label": "[1-2Htrans, 3-2Hgauche]", "subs": {6: M_D, 8: M_D},
     "abc_mhz": (8381.8630, 3961.90597, 2753.34444), "decimals": (4, 5, 5),
     "measured_sigma_mhz": (0.0053, 0.00046, 0.00079),
     "abc_a_reduction_mhz": (8381.8612, 3961.92121, 2753.33029),
     "source": _S3,
     "note": "Table S-III (thesis p. 208), distorted-rotor (ASFIT) fit."},
    # Table S-III '[3-2Hanti, 3-2Hgauche]': 8538.1359 (58) | 3936.47757 (45) | 2758.10829 (86)
    {"label": "[3-2Hanti, 3-2Hgauche]", "subs": {7: M_D, 8: M_D},
     "abc_mhz": (8538.1359, 3936.47757, 2758.10829), "decimals": (4, 5, 5),
     "measured_sigma_mhz": (0.0058, 0.00045, 0.00086),
     "abc_a_reduction_mhz": (8538.1328, 3936.49164, 2758.09552),
     "source": _S3,
     "note": "Table S-III (thesis p. 208), distorted-rotor (ASFIT) fit."},
    # Table S-III '[3-2Hgauche, 3-2Hgauche]': 8133.5728 (68) | 4048.00634 (64) | 2792.2682 (10)
    {"label": "[3-2Hgauche, 3-2Hgauche]", "subs": {8: M_D, 9: M_D},
     "abc_mhz": (8133.5728, 4048.00634, 2792.2682), "decimals": (4, 5, 4),
     "measured_sigma_mhz": (0.0068, 0.00064, 0.0010),
     "abc_a_reduction_mhz": (8133.5658, 4048.02050, 2792.25657),
     "source": _S3,
     "note": "Table S-III (thesis p. 208), distorted-rotor (ASFIT) fit."},
    # Table S-III '[1,1-2H, 3-2Hanti]': 8128.2478 (49) | 3848.55980 (51) | 2651.85034 (33)
    {"label": "[1,1-2H, 3-2Hanti]", "subs": {5: M_D, 6: M_D, 7: M_D},
     "abc_mhz": (8128.2478, 3848.55980, 2651.85034), "decimals": (4, 5, 5),
     "measured_sigma_mhz": (0.0049, 0.00051, 0.00033),
     "abc_a_reduction_mhz": (8128.2452, 3848.57372, 2651.83802),
     "source": _S3,
     "note": "Table S-III (thesis p. 208), distorted-rotor (ASFIT) fit."},
    # Table S-III '[1,1-2H, 3-2Hgauche]': 7761.8518 (23) | 3953.96421 (33) | 2679.27762 (25)
    {"label": "[1,1-2H, 3-2Hgauche]", "subs": {5: M_D, 6: M_D, 8: M_D},
     "abc_mhz": (7761.8518, 3953.96421, 2679.27762), "decimals": (4, 5, 5),
     "measured_sigma_mhz": (0.0023, 0.00033, 0.00025),
     "abc_a_reduction_mhz": (7761.8471, 3953.97836, 2679.26496),
     "source": _S3,
     "note": "Table S-III (thesis p. 209), distorted-rotor (ASFIT) fit."},
    # Table S-III '[1-2Hcis, 3-2Hanti, 3-2Hgauche]': 7859.1820 (26) | 3933.16927 (31) | 2681.63589 (26)
    {"label": "[1-2Hcis, 3-2Hanti, 3-2Hgauche]", "subs": {5: M_D, 7: M_D, 8: M_D},
     "abc_mhz": (7859.1820, 3933.16927, 2681.63589), "decimals": (4, 5, 5),
     "measured_sigma_mhz": (0.0026, 0.00031, 0.00026),
     "abc_a_reduction_mhz": (7859.1776, 3933.18242, 2681.62402),
     "source": _S3,
     "note": "Table S-III (thesis p. 209), distorted-rotor (ASFIT) fit."},
    # Table S-III '[1-2Hcis, 3-2Hgauche, 3-2Hgauche]': 7509.9655 (46) | 4043.86144 (61) | 2712.89483 (33)
    {"label": "[1-2Hcis, 3-2Hgauche, 3-2Hgauche]", "subs": {5: M_D, 8: M_D, 9: M_D},
     "abc_mhz": (7509.9655, 4043.86144, 2712.89483), "decimals": (4, 5, 5),
     "measured_sigma_mhz": (0.0046, 0.00061, 0.00033),
     "abc_a_reduction_mhz": (7509.9623, 4043.87547, 2712.88299),
     "source": _S3,
     "note": "Table S-III (thesis p. 209), distorted-rotor (ASFIT) fit."},
    # Table S-III '[1-2Htrans, 3-2Hanti, 3-2Hgauche]': 8233.2777 (34) | 3810.32470 (36) | 2664.43064 (27)
    {"label": "[1-2Htrans, 3-2Hanti, 3-2Hgauche]", "subs": {6: M_D, 7: M_D, 8: M_D},
     "abc_mhz": (8233.2777, 3810.32470, 2664.43064), "decimals": (4, 5, 5),
     "measured_sigma_mhz": (0.0034, 0.00036, 0.00027),
     "abc_a_reduction_mhz": (8233.2754, 3810.33797, 2664.41880),
     "source": _S3,
     "note": "Table S-III (thesis p. 209), distorted-rotor (ASFIT) fit."},
    # Table S-III '[1-2Htrans, 3-2Hgauche, 3-2Hgauche]': 7857.5728 (48) | 3910.97798 (55) | 2694.64853 (33)
    {"label": "[1-2Htrans, 3-2Hgauche, 3-2Hgauche]", "subs": {6: M_D, 8: M_D, 9: M_D},
     "abc_mhz": (7857.5728, 3910.97798, 2694.64853), "decimals": (4, 5, 5),
     "measured_sigma_mhz": (0.0048, 0.00055, 0.00033),
     "abc_a_reduction_mhz": (7857.5701, 3910.99132, 2694.63682),
     "source": _S3,
     "note": "Table S-III (thesis p. 210), distorted-rotor (ASFIT) fit."},
    # Table S-III '[3,3,3-2H]': 8043.2271 (57) | 3878.60036 (54) | 2700.99062 (34)
    {"label": "[3,3,3-2H]", "subs": {7: M_D, 8: M_D, 9: M_D},
     "abc_mhz": (8043.2271, 3878.60036, 2700.99062), "decimals": (4, 5, 5),
     "measured_sigma_mhz": (0.0057, 0.00054, 0.00034),
     "abc_a_reduction_mhz": (8043.2251, 3878.61251, 2700.97991),
     "source": _S3,
     "note": "Table S-III (thesis p. 210), distorted-rotor (ASFIT) fit."},
    # Table S-III '[1,1-2H, 3-2Hanti, 3-2Hgauche]': 7618.2159 (18) | 3805.84809 (23) | 2594.48052 (19)
    {"label": "[1,1-2H, 3-2Hanti, 3-2Hgauche]", "subs": {5: M_D, 6: M_D, 7: M_D, 8: M_D},
     "abc_mhz": (7618.2159, 3805.84809, 2594.48052), "decimals": (4, 5, 5),
     "measured_sigma_mhz": (0.0018, 0.00023, 0.00019),
     "abc_a_reduction_mhz": (7618.2151, 3805.86045, 2594.46930),
     "source": _S3,
     "note": "Table S-III (thesis p. 210), distorted-rotor (ASFIT) fit."},
    # Table S-III '[1,1-2H, 3-2Hgauche, 3-2Hgauche]': 7292.4046 (19) | 3905.21835 (31) | 2622.20420 (23)
    {"label": "[1,1-2H, 3-2Hgauche, 3-2Hgauche]", "subs": {5: M_D, 6: M_D, 8: M_D, 9: M_D},
     "abc_mhz": (7292.4046, 3905.21835, 2622.20420), "decimals": (4, 5, 5),
     "measured_sigma_mhz": (0.0019, 0.00031, 0.00023),
     "abc_a_reduction_mhz": (7292.4000, 3905.23085, 2622.19322),
     "source": _S3,
     "note": "Table S-III (thesis p. 210), distorted-rotor (ASFIT) fit."},
    # Table S-III '[1-2Hcis, 3,3,3-2H]': 7421.9306 (20) | 3876.69826 (18) | 2626.15179 (20)
    {"label": "[1-2Hcis, 3,3,3-2H]", "subs": {5: M_D, 7: M_D, 8: M_D, 9: M_D},
     "abc_mhz": (7421.9306, 3876.69826, 2626.15179), "decimals": (4, 5, 5),
     "measured_sigma_mhz": (0.0020, 0.00018, 0.00020),
     "abc_a_reduction_mhz": (7421.9316, 3876.71022, 2626.14133),
     "source": _S3,
     "note": "Table S-III (thesis p. 211), distorted-rotor (ASFIT) fit."},
    # Table S-III '[1-2Htrans, 3,3,3-2H]': 7745.4801 (24) | 3761.85039 (18) | 2610.84628 (21)
    {"label": "[1-2Htrans, 3,3,3-2H]", "subs": {6: M_D, 7: M_D, 8: M_D, 9: M_D},
     "abc_mhz": (7745.4801, 3761.85039, 2610.84628), "decimals": (4, 5, 5),
     "measured_sigma_mhz": (0.0024, 0.00018, 0.00021),
     "abc_a_reduction_mhz": (7745.4763, 3761.86174, 2610.83600),
     "source": _S3,
     "note": "Table S-III (thesis p. 211), distorted-rotor (ASFIT) fit."},
    # Table S-III '[1,1,3,3,3-2H]': 7183.19528 (38) | 3758.866518 (98) | 2542.281042 (73)
    {"label": "[1,1,3,3,3-2H]", "subs": {5: M_D, 6: M_D, 7: M_D, 8: M_D, 9: M_D},
     "abc_mhz": (7183.19528, 3758.866518, 2542.281042), "decimals": (5, 6, 6),
     "measured_sigma_mhz": (0.00038, 0.000098, 0.000073),
     "abc_a_reduction_mhz": (7183.19513, 3758.87771, 2542.271244),
     "source": _S3,
     "note": "Table S-III (thesis p. 211), distorted-rotor (ASFIT) fit."},
    # Table S-III '[1,1,3,3,3-2H, 1-13C]': 7009.2875 (95) | 3733.1688 (25) | 2508.53813 (27)
    {"label": "[1,1,3,3,3-2H, 1-13C]", "subs": {0: M_C13, 5: M_D, 6: M_D, 7: M_D, 8: M_D, 9: M_D},
     "abc_mhz": (7009.2875, 3733.1688, 2508.53813), "decimals": (4, 4, 5),
     "measured_sigma_mhz": (0.0095, 0.0025, 0.00027),
     "abc_a_reduction_mhz": (7009.271, 3733.1798, 2508.52903),
     "source": _S3,
     "note": ("Table S-III (thesis p. 211), distorted-rotor (ASFIT) fit. Table S-IV prints this"
              " species' determinable constants under the label of the other one (1-13C and "
              "3-13C columns swapped).")},
    # Table S-III '[1,1,3,3,3-2H, 2-13C]': 7182.44(13) | 3754.723(41) | 2540.26821(51)
    {"label": "[1,1,3,3,3-2H, 2-13C]", "subs": {1: M_C13, 5: M_D, 6: M_D, 7: M_D, 8: M_D, 9: M_D},
     "abc_mhz": (7182.44, 3754.723, 2540.26821), "decimals": (2, 3, 5),
     "measured_sigma_mhz": (0.13, 0.041, 0.00051),
     "abc_a_reduction_mhz": (7182.482, 3754.717, 2540.25827),
     "source": _S3,
     "note": "Table S-III (thesis p. 212), distorted-rotor (ASFIT) fit."},
    # Table S-III '[1,1,3,3,3-2H, 3-13C]': 7050.323(14) | 3720.9148(67) | 2508.19745(34)
    {"label": "[1,1,3,3,3-2H, 3-13C]", "subs": {2: M_C13, 5: M_D, 6: M_D, 7: M_D, 8: M_D, 9: M_D},
     "abc_mhz": (7050.323, 3720.9148, 2508.19745), "decimals": (3, 4, 5),
     "measured_sigma_mhz": (0.014, 0.0067, 0.00034),
     "abc_a_reduction_mhz": (7050.341, 3720.9253, 2508.18775),
     "source": _S3,
     "note": ("Table S-III (thesis p. 212), distorted-rotor (ASFIT) fit. Table S-IV prints this"
              " species' determinable constants under the label of the other one (1-13C and "
              "3-13C columns swapped).")},
    # Table S-III '[1,1,3,3,3-2H, 4-13C]': 7182.79 (63) | 3729.26 (17) | 2528.69017 (77)
    {"label": "[1,1,3,3,3-2H, 4-13C]", "subs": {3: M_C13, 5: M_D, 6: M_D, 7: M_D, 8: M_D, 9: M_D},
     "abc_mhz": (7182.79, 3729.26, 2528.69017), "decimals": (2, 2, 5),
     "measured_sigma_mhz": (0.63, 0.17, 0.00077),
     "abc_a_reduction_mhz": (7182.98, 3729.21, 2528.68030),
     "source": _S3,
     "note": ("Table S-III (thesis p. 212), distorted-rotor (ASFIT) fit. NOT in the "
              "32-isotopologue structure fit: left out for 'the inability to precisely "
              "determine the rotational constants'.")},
    # Table S-III '[1,1,3,3,3-2H, 15N]': [7181.76] | 3631.3217 (60) | 2483.04381 (46)
    {"label": "[1,1,3,3,3-2H, 15N]", "subs": {4: M_N15, 5: M_D, 6: M_D, 7: M_D, 8: M_D, 9: M_D},
     "abc_mhz": (7181.76, 3631.3217, 2483.04381), "decimals": (2, 4, 5),
     "measured_sigma_mhz": None,
     "printed_sigma_mhz": (None, 0.0060, 0.00046),
     "abc_a_reduction_mhz": (7181.76, 3631.3134, 2483.03392),
     "source": _S3,
     "note": ("Table S-III (thesis p. 212), distorted-rotor (ASFIT) fit. NOT in the "
              "32-isotopologue structure fit: left out for 'the inability to precisely "
              "determine the rotational constants'. A0 is printed in brackets, [7181.76]: HELD "
              "FIXED, no uncertainty; printed_sigma_mhz keeps the other two.")},
]
#: Transcribed but left out of the authors' structure fit (see Doubts); kept in ENTRY["species"] with a note.
NOT_IN_STRUCTURE_FIT = ("[1,1,3,3,3-2H, 4-13C]", "[1,1,3,3,3-2H, 15N]")

NOTES = {
    "vibrational_corrections": "CCSD(T)/cc-pCVTZ vibration-rotation interaction; values not printed",
    "electronic_term": "included: electron-mass distribution corrections, CCSD(T)/cc-pCVTZ; values not printed",
    "fixed_parameters": "C2-C4-N held fixed at the BTE value 177.997 deg",
    "structure_sigma_level": METHACRYLONITRILE_RE_SE_SIGMA_LEVEL,
}

# ── Entry, in the shape of dev/monofluoro_references.py ──────────────────────
ENTRY = {
    "key": "methacrylonitrile",
    "name": "Methacrylonitrile",
    "formula": "CH2=C(CH3)CN",
    "elems": ELEMS,
    "atom_labels": ATOM_LABELS,
    "geometry": GEOMETRY_RE,
    "masses": np.array(PARENT_MASSES),
    "species": SPECIES,
    "structure_source": METHACRYLONITRILE_RE_SE_SOURCE,
    "structure_type": "r_e",
    # Largest bond uncertainty as the source quotes it: 0.8 mA (C2-C4), 2σ; 0.4 mA at 1σ.
    "geometry_re_uncertainty_ma": 0.8,
    "constants_source": ("H. H. Smith, PhD thesis, University of Wisconsin-Madison (2023), Tables S-I and S-III: A0, "
                         "B0, C0, S reduction, I^r; uncertainty level not stated"),
    "bonds": {
        "C1=C2": [(0, 1)],
        "C2-C3": [(1, 2)],
        "C2-C4": [(1, 3)],
        "C4-N": [(3, 4)],
        "C1-H6": [(0, 5)],
        "C1-H7": [(0, 6)],
        "C3-H8": [(2, 7)],
        "C3-H9/H10": [(2, 8), (2, 9)],
    },
    "angles": {
        "C3-C2=C1": [(2, 1, 0)],
        "C1=C2-C4": [(0, 1, 3)],
        "C2-C4-N": [(1, 3, 4)],
        "C2=C1-H6": [(1, 0, 5)],
        "C2=C1-H7": [(1, 0, 6)],
        "C2-C3-H8": [(1, 2, 7)],
        "C2-C3-H9/H10": [(1, 2, 8), (1, 2, 9)],
        "H9-C3-H10": [(8, 2, 9)],      # dependent, not printed (stands for the dihedral)
    },
    "alt_geometry_re": GEOMETRY_RE_ALL_VARIED,
    "alt_geometry_re_source": ("the same thesis' Table S-V, footnote a column (all structural parameters varied, "
                               "C2-C4-N = 177.01(88)), 2-sigma"),
    "alt_geometry_re_uncertainty_ma": 3.0,
    "notes": NOTES,
}
