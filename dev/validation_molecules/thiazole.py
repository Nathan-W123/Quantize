"""Validation-molecule entry: thiazole, c-C3H3NS (Cs, planar, 8 atoms). Standalone; needs only numpy.

Every number below is transcribed from a downloaded source; thiazole.numbers.json (same folder)
gives each one with its table, row, column and the exact text line. The species rows were read
off the text by a parser (each row's printed tokens are quoted above it) and checked by an
independent re-read; dev/tests/test_validation_references.py checks the geometry and the
constants' consistency.

Source (structure AND constants)
--------------------------------
Esselman, Zdanovskaia, Owen, Stanton, Woods & McMahon, "Precise equilibrium structure of
thiazole (c-C3H3NS) from twenty-four isotopologues", J. Chem. Phys. 155, 054302 (2021), doi
10.1063/5.0057221. Publisher PDF from https://par.nsf.gov/servlets/purl/10294459 (the PMC copy,
PMC8343519, returned a "Preparing to download" page).

Structure (primary, r_e^SE): Table IV, the column "re SE CCSD(T)/cc-pCVTZ" with N isotopologues
    = 24 (the third numeric column; the second is the same fit on 21 isotopologues). CCSD(T)/
    cc-pCVTZ vibration-rotation and electron-mass corrections. Uncertainties are 2σ statistical
    (text: "The resulting re SE bond distances have 2σ statistical uncertainties of ≤0.0009 Å";
    Fig. 4 caption: "with 2σ statistical uncertainties from least-squares fitting the
    isotopologue moments of inertia"). Thirteen independent parameters (text: "seven bond
    distances and six bond angles"); rows with footnote b (RC2-N3, the three cross-ring
    distances, the H...H distance, θS1-C2-N3, θC2-N3-C4, θN3-C4-H) are "Value and uncertainty
    determined from the re SE structure using the alternate Z-matrix", i.e. dependent. The
    builder takes the thirteen independent ones; the dependent ones are kept for the check.
Structure (comparison): the same table's 21-isotopologue column, kept below, and the computed
    CCSD(T) best theoretical estimate (no uncertainty, not a reference). The table's first
    column, an earlier B2PLYP-corrected r_e^SE (Ref. 18 of the paper, 9 isotopologues), is not
    kept.
Ground-state constants: Table I (normal species, S reduction column) and Table II (23 more,
    "S-reduced Hamiltonian, Ir representation"), A0, B0, C0 exactly as printed. The
    CONFIDENCE LEVEL of the parenthesised uncertainties is NOT STATED; they are stored as
    printed in measured_sigma_mhz. [2-2H] and [2,5-2H] carry "Ref. 29" (a combined IR and
    rotational study) and [4-2H] "Ref. 8" (Nygaard et al., older microwave work, three
    decimals); the paper uses all three in its 24-isotopologue structure (Table III lists
    them; [4-2H] was not re-measured: "did not lead to significant H/D exchange at the
    4-position"). The structure fit used DETERMINABLE constants B0'' (averaged over the A and S
    reductions, the paper's Table SII, not obtained); the S-reduced A0, B0, C0 here differ from
    them by distortion terms of a few kHz, far below the engine's model error.

Atom order (the paper's numbering, Fig. 4): 0 S1, 1 C2, 2 N3, 3 C4, 4 C5, 5 H2 (on C2), 6 H4
    (on C4), 7 H5 (on C5). [n-13C] -> C at position n; [n-2H] -> H on carbon n; [15N] -> N3;
    [33S], [34S] -> S1.

Doubts
    * Table I footnote a: the normal-species constants "vary slightly from those in Ref. 29 ...
      Deviations are much smaller than the statistical uncertainty of each value."
    * Seven species are fitted from few lines (96-231) with two quartic constants held at
      computed values (square brackets in Table II): [33S], [15N], [2-2H, 33S], [2-2H, 15N],
      [2,5-2H, 33S], [2,5-2H, 15N] and [2,4,5-2H]. Their A0 uncertainties are 14-95 kHz;
      [4-2H] (Ref. 8, three decimals) carries 8 kHz; the other sixteen are below 1 kHz.
    * The 21-isotopologue column leaves out [2,5-2H, 15N], [33S] and [2,5-2H, 33S] (p.9 text
      and Fig. 5, positions 22-24); the p.10 text names [2-2H, 33S] in place of [2,5-2H, 33S],
      which Fig. 5 places at position 21 -- a slip in the paper. The recommended column (24)
      keeps all of them, so the entry is not affected.
    * In the 24-isotopologue column, five footnote-b values are not those of the structure its
      own independent parameters define: RC2-C5 2.40870 printed vs 2.40838 built, RH(C2)-H(C4)
      4.1695 vs 4.16828, θS1-C2-N3 115.365 vs 115.386, θC2-N3-C4 109.941 vs 109.928, θN3-C4-H
      119.263 vs 119.275 (0.3-1.1 of the printed 2σ); as printed, the three angles round C4
      sum to 359.988 deg in a planar molecule. RC2-N3, RS1-N3 and RS1-C4 agree to 0.02 mA, and
      the 21-isotopologue column agrees with itself to rounding. Inside the paper: the entry
      builds from the independent parameters, so every scored bond is within 0.02 mA of print,
      and the three dependent angles it scores (S1-C2-N3, C2-N3-C4, N3-C4-H) are 0.021, 0.013
      and 0.012 deg from print.
"""

import numpy as np

# ── Masses (u) ───────────────────────────────────────────────────────────────
# Copied from dev/monofluoro_references.py (module constants):
M_H, M_D = 1.00782503207, 2.01410177812
M_C12, M_C13 = 12.0, 13.00335483507
M_N14 = 14.0030740048
# As in the thiophene and pyrimidine entries (NIST "Atomic Weights and Isotopic Compositions",
# read 2026-11-26): 32S 31.9720711744(14), 33S 32.9714589098(15), 34S 33.967867004(47),
# 15N 15.00010889888(64).
M_S32 = 31.9720711744
M_S33 = 32.9714589098
M_S34 = 33.967867004
M_N15 = 15.00010889888

ELEMS = ["S", "C", "N", "C", "C", "H", "H", "H"]
ATOM_LABELS = ["S1", "C2", "N3", "C4", "C5", "H2", "H4", "H5"]
PARENT_MASSES = [M_S32, M_C12, M_N14, M_C12, M_C12, M_H, M_H, M_H]

# ── Equilibrium structures (Table IV) ────────────────────────────────────────
#: "re SE CCSD(T)/cc-pCVTZ", N isotopologues = 24: (value, uncertainty AS PRINTED, 2σ). Å / deg.
#: The thirteen INDEPENDENT parameters (no footnote b).
THIAZOLE_RE_SE = {
    "C4-C5": (1.36182, 0.00048),      # RC4–C5 (Å)      1.361 82 (48)
    "S1-C5": (1.70977, 0.00028),      # RS1–C5 (Å)      1.709 77 (28)
    "C5-H": (1.07679, 0.00029),       # RC5–H (Å)       1.076 79 (29)
    "C4-H": (1.07778, 0.00020),       # RC4–H (Å)       1.077 78 (20)
    "N3-C4": (1.37334, 0.00031),      # RN3–C4 (Å)      1.373 34 (31)
    "S1-C2": (1.71963, 0.00036),      # RS1–C2 (Å)      1.719 63 (36)
    "C2-H": (1.07909, 0.00041),       # RC2–H (Å)       1.079 09 (41)
    "S1-C5-C4": (109.713, 0.017),     # θS1–C5–C4 (deg) 109.713 (17)
    "C4-C5-H": (128.793, 0.057),      # θC4–C5–H (deg)  128.793 (57)
    "C5-C4-H": (124.971, 0.037),      # θC5–C4–H (deg)  124.971 (37)
    "N3-C4-C5": (115.754, 0.019),     # θN3–C4–C5 (deg) 115.754 (19)
    "C2-S1-C5": (89.219, 0.014),      # θC2–S1–C5 (deg)  89.219 (14)
    "S1-C2-H": (120.65, 0.12),        # θS1–C2–H (deg)  120.65 (12)
}
#: Same column, footnote b ("determined from the re SE structure using the alternate Z-matrix"):
#: dependent, 2σ as printed.
THIAZOLE_RE_SE_DEPENDENT = {
    "C2-N3": (1.30062, 0.00090),      # RC2–N3 (Å)      1.300 62 (90)b
    "S1...N3": (2.56252, 0.00073),    # RS1–N3 (Å)b     2.562 52 (73)
    "S1...C4": (2.51963, 0.00046),    # RS1–C4 (Å)b     2.519 63 (46)
    "C2...C5": (2.40870, 0.00040),    # RC2–C5 (Å)b     2.408 70 (40)
    "H2...H4": (4.1695, 0.0011),      # RH(C2)–H(C4) (Å)b 4.169 5 (11)
    "S1-C2-N3": (115.365, 0.032),     # θS1–C2–N3 (deg)b 115.365 (32)
    "C2-N3-C4": (109.941, 0.036),     # θC2–N3–C4 (deg)b 109.941 (36)
    "N3-C4-H": (119.263, 0.038),      # θN3–C4–H (deg)b  119.263 (38)
}
THIAZOLE_RE_SE_SIGMA_LEVEL = "2sigma"     # text and Fig. 4 caption, as stated by the source
#: The same, halved to 1σ (arithmetic on the printed 2σ, nothing else).
THIAZOLE_RE_SE_1SIGMA = {k: (v, u / 2.0) for k, (v, u) in THIAZOLE_RE_SE.items()}
THIAZOLE_RE_SE_SOURCE = (
    "r_e^SE, Esselman, Zdanovskaia, Owen, Stanton, Woods & McMahon, J. Chem. Phys. 155, 054302 "
    "(2021), doi 10.1063/5.0057221, Table IV 're SE CCSD(T)/cc-pCVTZ' (24 isotopologues): "
    "r(C4-C5) = 1.36182(48), r(S1-C5) = 1.70977(28), r(C5-H) = 1.07679(29), r(C4-H) = "
    "1.07778(20), r(N3-C4) = 1.37334(31), r(S1-C2) = 1.71963(36), r(C2-H) = 1.07909(41) A, "
    "S1-C5-C4 = 109.713(17), C4-C5-H = 128.793(57), C5-C4-H = 124.971(37), N3-C4-C5 = "
    "115.754(19), C2-S1-C5 = 89.219(14), S1-C2-H = 120.65(12) deg; dependent r(C2-N3) = "
    "1.30062(90) A; 2-sigma")
#: Table IV, 21-isotopologue column (same fit without [2,5-2H, 15N], [33S], [2,5-2H, 33S]), 2σ.
THIAZOLE_RE_SE_21 = {
    "C4-C5": (1.36177, 0.00050), "S1-C5": (1.70980, 0.00028), "C5-H": (1.07677, 0.00031),
    "C4-H": (1.07778, 0.00019), "N3-C4": (1.37340, 0.00032), "S1-C2": (1.71967, 0.00037),
    "C2-H": (1.07919, 0.00041), "S1-C5-C4": (109.716, 0.016), "C4-C5-H": (128.778, 0.058),
    "C5-C4-H": (124.968, 0.037), "N3-C4-C5": (115.751, 0.019), "C2-S1-C5": (89.214, 0.014),
    "S1-C2-H": (120.63, 0.11),
}
#: Table IV "CCSD(T) BTE" column: COMPUTED best theoretical estimate r_e, no uncertainty.
#: Kept only to show the r_e^SE - r_e gap; NOT a reference.
THIAZOLE_RE_BTE = {
    "C4-C5": 1.3632, "S1-C5": 1.7094, "C5-H": 1.0757, "C4-H": 1.0780, "N3-C4": 1.3733,
    "S1-C2": 1.7197, "C2-H": 1.0783, "S1-C5-C4": 109.705, "C4-C5-H": 128.535,
    "C5-C4-H": 125.022, "N3-C4-C5": 115.750, "C2-S1-C5": 89.254, "S1-C2-H": 120.898,
}
PARAM_ORDER = ("C4-C5", "S1-C5", "C5-H", "C4-H", "N3-C4", "S1-C2", "C2-H",
               "S1-C5-C4", "C4-C5-H", "C5-C4-H", "N3-C4-C5", "C2-S1-C5", "S1-C2-H")


def thiazole_geometry_re(r_c4c5, r_s1c5, r_c5h, r_c4h, r_n3c4, r_s1c2, r_c2h,
                         a_s1c5c4, a_c4c5h, a_c5c4h, a_n3c4c5, a_c2s1c5, a_s1c2h):
    """Planar thiazole in this file's atom order (S1, C2, N3, C4, C5, H2, H4, H5) from the
    thirteen independent parameters of Table IV (Å, degrees), in the xy plane.

    S1 at the origin, C5 on +x, the ring on +y. C4 from C5 (r(C4-C5), S1-C5-C4); N3 from C4
    (r(N3-C4), N3-C4-C5, on S1's side of the C5-C4 line); C2 from S1 (r(S1-C2), C2-S1-C5, on
    +y). Each H leaves its carbon on the side away from the ring (its angle measured from the
    named ring bond). C2-N3 closes the ring and, like the three footnote-b angles, follows.
    """
    def rot(v, deg):
        t = np.radians(deg)
        return np.array([np.cos(t) * v[0] - np.sin(t) * v[1], np.sin(t) * v[0] + np.cos(t) * v[1]])

    def unit(v):
        return v / np.linalg.norm(v)

    def place(origin, toward, r, deg, pick):
        """Atom at distance r from origin, deg from the origin->toward direction; of the two
        mirror choices, the one pick() prefers."""
        u = unit(toward - origin)
        cands = [origin + r * rot(u, +deg), origin + r * rot(u, -deg)]
        return min(cands, key=pick)

    s1 = np.zeros(2)
    c5 = np.array([r_s1c5, 0.0])
    c4 = place(c5, s1, r_c4c5, a_s1c5c4, lambda p: -p[1])                 # ring on +y
    n3 = place(c4, c5, r_n3c4, a_n3c4c5, lambda p: np.linalg.norm(p - s1))  # towards S1
    c2 = place(s1, c5, r_s1c2, a_c2s1c5, lambda p: -p[1])
    ring = np.mean([s1, c2, n3, c4, c5], axis=0)
    away = lambda p: -np.linalg.norm(p - ring)                             # noqa: E731
    h5 = place(c5, c4, r_c5h, a_c4c5h, away)
    h4 = place(c4, c5, r_c4h, a_c5c4h, away)
    h2 = place(c2, s1, r_c2h, a_s1c2h, away)
    xy = [s1, c2, n3, c4, c5, h2, h4, h5]
    return np.array([[p[0], p[1], 0.0] for p in xy])


GEOMETRY_RE = thiazole_geometry_re(*(THIAZOLE_RE_SE[k][0] for k in PARAM_ORDER))
GEOMETRY_RE_21 = thiazole_geometry_re(*(THIAZOLE_RE_SE_21[k][0] for k in PARAM_ORDER))
GEOMETRY_BTE = thiazole_geometry_re(*(THIAZOLE_RE_BTE[k] for k in PARAM_ORDER))

# ── Ground-state constants ───────────────────────────────────────────────────
CONSTANTS_KIND = "A0, B0, C0, S reduction, I^r (Table I S column for the parent, Table II)"
SIGMA_LEVEL_CONSTANTS = "not stated by the source (printed parenthesised uncertainties)"
#: label, subs {atom index: mass}, (A0, B0, C0) MHz as printed, decimals as printed, the printed
#: parenthesised uncertainty converted to MHz (level not stated). The parent is first. All 24
#: are the isotopologues of the recommended (24-isotopologue) structure.
SPECIES = [
    # Table I, S reduction: 8 529.448 627(42) | 5 505.776 921(31) | 3 344.303 097(36)
    {"label": 'Thiazole', "subs": {},
     "abc_mhz": (8529.448627, 5505.776921, 3344.303097), "decimals": (6, 6, 6),
     "measured_sigma_mhz": (4.2e-05, 3.1e-05, 3.6e-05)},
    # Table II: 8 529.150 84(12) | 5 353.296 193(76) | 3 287.365 421(81)
    {"label": '[34S]', "subs": {0: M_S34},
     "abc_mhz": (8529.15084, 5353.296193, 3287.365421), "decimals": (5, 6, 6),
     "measured_sigma_mhz": (0.00012, 7.6e-05, 8.1e-05)},
    # Table II: 8 335.761 73(53) | 5 504.961 13(21) | 3 313.795 72(15)
    {"label": '[2-13C]', "subs": {1: M_C13},
     "abc_mhz": (8335.76173, 5504.96113, 3313.79572), "decimals": (5, 5, 5),
     "measured_sigma_mhz": (0.00053, 0.00021, 0.00015)},
    # Table II: 8 461.036 76(37) | 5 412.744 11(20) | 3 299.384 84(13)
    {"label": '[4-13C]', "subs": {3: M_C13},
     "abc_mhz": (8461.03676, 5412.74411, 3299.38484), "decimals": (5, 5, 5),
     "measured_sigma_mhz": (0.00037, 0.0002, 0.00013)},
    # Table II: 8 317.902 02(44) | 5 506.021 25(21) | 3 311.351 32(12)
    {"label": '[5-13C]', "subs": {4: M_C13},
     "abc_mhz": (8317.90202, 5506.02125, 3311.35132), "decimals": (5, 5, 5),
     "measured_sigma_mhz": (0.00044, 0.00021, 0.00012)},
    # Table II: 8 529.230(25) | 5 427.491(11) | 3 315.217 42(31)
    {"label": '[33S]', "subs": {0: M_S33},
     "abc_mhz": (8529.23, 5427.491, 3315.21742), "decimals": (3, 3, 5),
     "measured_sigma_mhz": (0.025, 0.011, 0.00031)},
    # Table II: 8 471.085(95) | 5 401.334(41) | 3 296.665 78(48)
    {"label": '[15N]', "subs": {2: M_N15},
     "abc_mhz": (8471.085, 5401.334, 3296.66578), "decimals": (3, 3, 5),
     "measured_sigma_mhz": (0.095, 0.041, 0.00048)},
    # Table II (Ref. 29 in the paper): 7 867.574 136(46) | 5 505.480 154(41) | 3 237.418 276(49)
    {"label": '[2-2H]', "subs": {5: M_D},
     "abc_mhz": (7867.574136, 5505.480154, 3237.418276), "decimals": (6, 6, 6),
     "measured_sigma_mhz": (4.6e-05, 4.1e-05, 4.9e-05)},
    # Table II (Ref. 8 in the paper): 8 325.228(8) | 5 229.035(6) | 3 210.280(5)
    {"label": '[4-2H]', "subs": {6: M_D},
     "abc_mhz": (8325.228, 5229.035, 3210.28), "decimals": (3, 3, 3),
     "measured_sigma_mhz": (0.008, 0.006, 0.005)},
    # Table II: 7 855.905 82(39) | 5 498.490 87(13) | 3 233.020 39(12)
    {"label": '[5-2H]', "subs": {7: M_D},
     "abc_mhz": (7855.90582, 5498.49087, 3233.02039), "decimals": (5, 5, 5),
     "measured_sigma_mhz": (0.00039, 0.00013, 0.00012)},
    # Table II: 7 867.677 06(17) | 5 353.149 076(99) | 3 184.137 237(93)
    {"label": '[2-2H, 34S]', "subs": {0: M_S34, 5: M_D},
     "abc_mhz": (7867.67706, 5353.149076, 3184.137237), "decimals": (5, 6, 6),
     "measured_sigma_mhz": (0.00017, 9.9e-05, 9.3e-05)},
    # Table II (Ref. 29 in the paper): 7 278.097 529(42) | 5 498.436 111(39) | 3 130.729 943(48)
    {"label": '[2,5-2H]', "subs": {5: M_D, 7: M_D},
     "abc_mhz": (7278.097529, 5498.436111, 3130.729943), "decimals": (6, 6, 6),
     "measured_sigma_mhz": (4.2e-05, 3.9e-05, 4.8e-05)},
    # Table II: 7 709.597 32(79) | 5 504.733 70(31) | 3 210.080 13(23)
    {"label": '[2-2H, 2-13C]', "subs": {1: M_C13, 5: M_D},
     "abc_mhz": (7709.59732, 5504.7337, 3210.08013), "decimals": (5, 5, 5),
     "measured_sigma_mhz": (0.00079, 0.00031, 0.00023)},
    # Table II: 7 806.550 53(73) | 5 411.488 92(24) | 3 194.503 23(24)
    {"label": '[2-2H, 4-13C]', "subs": {3: M_C13, 5: M_D},
     "abc_mhz": (7806.55053, 5411.48892, 3194.50323), "decimals": (5, 5, 5),
     "measured_sigma_mhz": (0.00073, 0.00024, 0.00024)},
    # Table II: 7 679.630 26(60) | 5 505.730 70(23) | 3 205.209 77(20)
    {"label": '[2-2H, 5-13C]', "subs": {4: M_C13, 5: M_D},
     "abc_mhz": (7679.63026, 5505.7307, 3205.20977), "decimals": (5, 5, 5),
     "measured_sigma_mhz": (0.0006, 0.00023, 0.0002)},
    # Table II: 7 867.527(26) | 5 427.312(13) | 3 210.210 80(27)
    {"label": '[2-2H, 33S]', "subs": {0: M_S33, 5: M_D},
     "abc_mhz": (7867.527, 5427.312, 3210.2108), "decimals": (3, 3, 5),
     "measured_sigma_mhz": (0.026, 0.013, 0.00027)},
    # Table II: 7 821.202(87) | 5 401.281(44) | 3 193.389 82(36)
    {"label": '[2-2H, 15N]', "subs": {2: M_N15, 5: M_D},
     "abc_mhz": (7821.202, 5401.281, 3193.38982), "decimals": (3, 3, 5),
     "measured_sigma_mhz": (0.087, 0.044, 0.00036)},
    # Table II: 7 277.296 19(17) | 5 347.685 929(85) | 3 081.112 250(78)
    {"label": '[2,5-2H, 34S]', "subs": {0: M_S34, 5: M_D, 7: M_D},
     "abc_mhz": (7277.29619, 5347.685929, 3081.11225), "decimals": (5, 6, 6),
     "measured_sigma_mhz": (0.00017, 8.5e-05, 7.8e-05)},
    # Table II: 7 137.702 07(69) | 5 496.921 08(49) | 3 103.967 03(11)
    {"label": '[2,5-2H, 2-13C]', "subs": {1: M_C13, 5: M_D, 7: M_D},
     "abc_mhz": (7137.70207, 5496.92108, 3103.96703), "decimals": (5, 5, 5),
     "measured_sigma_mhz": (0.00069, 0.00049, 0.00011)},
    # Table II: 7 224.702 94(51) | 5 406.990 39(24) | 3 091.125 251(98)
    {"label": '[2,5-2H, 4-13C]', "subs": {3: M_C13, 5: M_D, 7: M_D},
     "abc_mhz": (7224.70294, 5406.99039, 3091.125251), "decimals": (5, 5, 6),
     "measured_sigma_mhz": (0.00051, 0.00024, 9.8e-05)},
    # Table II: 7 123.865 25(46) | 5 498.578 43(32) | 3 101.874 495(96)
    {"label": '[2,5-2H, 5-13C]', "subs": {4: M_C13, 5: M_D, 7: M_D},
     "abc_mhz": (7123.86525, 5498.57843, 3101.874495), "decimals": (5, 5, 6),
     "measured_sigma_mhz": (0.00046, 0.00032, 9.6e-05)},
    # Table II: 7 277.719(14) | 5 421.027 8(86) | 3 105.404 52(16)
    {"label": '[2,5-2H, 33S]', "subs": {0: M_S33, 5: M_D, 7: M_D},
     "abc_mhz": (7277.719, 5421.0278, 3105.40452), "decimals": (3, 4, 5),
     "measured_sigma_mhz": (0.014, 0.0086, 0.00016)},
    # Table II: 7 240.976(23) | 5 390.551(14) | 3 088.712 34(19)
    {"label": '[2,5-2H, 15N]', "subs": {2: M_N15, 5: M_D, 7: M_D},
     "abc_mhz": (7240.976, 5390.551, 3088.71234), "decimals": (3, 3, 5),
     "measured_sigma_mhz": (0.023, 0.014, 0.00019)},
    # Table II: 7 124.736(23) | 5 223.602(14) | 3 012.615 79(26)
    {"label": '[2,4,5-2H]', "subs": {5: M_D, 6: M_D, 7: M_D},
     "abc_mhz": (7124.736, 5223.602, 3012.61579), "decimals": (3, 3, 5),
     "measured_sigma_mhz": (0.023, 0.014, 0.00026)},
]

# ── Entry, in the shape of dev/monofluoro_references.py ──────────────────────
ENTRY = {
    "key": "thiazole",
    "name": "Thiazole",
    "formula": "c-C3H3NS",
    "elems": ELEMS,
    "geometry": GEOMETRY_RE,
    "masses": np.array(PARENT_MASSES),
    "species": [{"label": s["label"], "subs": dict(s["subs"]), "abc_mhz": s["abc_mhz"],
                 "decimals": s["decimals"], "measured_sigma_mhz": s["measured_sigma_mhz"]}
                for s in SPECIES],
    "structure_source": THIAZOLE_RE_SE_SOURCE,
    "structure_type": "r_e",
    "geometry_re_source": THIAZOLE_RE_SE_SOURCE,
    # Largest bond uncertainty as the source prints it (2σ): 0.90 mA on RC2-N3, a dependent
    # parameter; the largest INDEPENDENT bond figure is 0.48 mA (RC4-C5). Halved to 1σ:
    # 0.45 / 0.24 mA, inside RE_REFERENCE_MAX_UNCERTAINTY_MA = 0.5 either way.
    "geometry_re_uncertainty_ma": 0.9,
    "constants_source": ("Esselman et al., J. Chem. Phys. 155, 054302 (2021), Table I (S "
                         "reduction) and Table II: A0, B0, C0, S reduction, I^r, the 24 "
                         "isotopologues of its structure; uncertainty level not stated"),
    "bonds": {
        "S1-C2": [(0, 1)],
        "C2-N3": [(1, 2)],
        "N3-C4": [(2, 3)],
        "C4-C5": [(3, 4)],
        "S1-C5": [(0, 4)],
        "C2-H": [(1, 5)],
        "C4-H": [(3, 6)],
        "C5-H": [(4, 7)],
    },
    "angles": {
        "C2-S1-C5": [(1, 0, 4)],
        "S1-C2-N3": [(0, 1, 2)],
        "C2-N3-C4": [(1, 2, 3)],
        "N3-C4-C5": [(2, 3, 4)],
        "S1-C5-C4": [(0, 4, 3)],
        "S1-C2-H": [(0, 1, 5)],
        "N3-C4-H": [(2, 3, 6)],
        "C5-C4-H": [(4, 3, 6)],
        "C4-C5-H": [(3, 4, 7)],
    },
    "alt_geometry_re": GEOMETRY_RE_21,
    "alt_geometry_re_source": ("the same paper's Table IV 21-isotopologue column (without "
                               "[2,5-2H, 15N], [33S], [2,5-2H, 33S]), 2-sigma"),
    "computed_geometry_re_bte": GEOMETRY_BTE,
}
