"""Validation-molecule entry: 1H-1,2,4-triazole, c-C2H3N3 (Cs, planar, 8 atoms). Needs only numpy.

Every number below is transcribed from a downloaded source; triazole_124.numbers.json (same
folder) gives each one with its table, row, column and the exact text line. The species rows were
read off the text by a parser (each row's printed tokens are quoted above it), checked against a
second text extraction (pdftotext -raw) and against 300-dpi page images read by eye.

Source (structure AND constants, ONE paper)
-------------------------------------------
Bunn, Esselman, Franke, Kougias, McMahon, Stanton, Widicus Weaver & Woods, "Millimeter/
Submillimeter-wave Spectroscopy and the Semi-experimental Equilibrium (reSE) Structure of
1H-1,2,4-Triazole (c-C2H3N3)", J. Phys. Chem. A 126, 8196-8210 (2022), doi 10.1021/
acs.jpca.2c06038. Publisher PDF (15 pages) from https://par.nsf.gov/servlets/purl/10433936. The
Supporting Information (determinable constants, eqs S.1-S.6, Fig. S1, fit outputs) was NOT
obtained. The same group's thiazole, pyrimidine and pyridine entries use the same method (xrefit,
CCSD(T)/cc-pCVTZ corrections, 2-sigma).

Structure (primary, r_e^SE): Table 6, the column "r_e^SE CCSD(T)/cc-pCVTZ", the only
    semi-experimental column (the other three, "CCSD(T) BTE", "CCSD(T)/cc-pCV5Z" and
    "CCSD(T)/cc-pCVQZ", are computed). It is the fit to 25 isotopologues (text: "The parameters of
    the reSE structure resulting from the final analysis involving 25 isotopologues of
    1H-1,2,4-triazole are presented in Table 6 and depicted in Figure 6"). Uncertainties are 2σ
    statistical, AS PRINTED (Fig. 6 caption: "Semi-experimental equilibrium structure (reSE) of
    1H-1,2,4-triazole with 2σ statistical uncertainties from least-squares fitting 25
    isotopologue moments of inertia"; text: "The 2σ statistical uncertainties for the bond
    distances and bond angles are ≤0.0009 Å and ≤0.09°, respectively"; abstract: "Structural
    parameters are provided with 2σ uncertainties within 0.0009 Å for bond distances and 0.09°
    for bond angles"). Table 6 itself carries no footnotes. Its thirteen rows (seven distances,
    six angles) are ALL the independent parameters: a planar 8-atom molecule has 2N-3 = 13, and
    the text says "1H-1,2,4-triazole has 13 independent structural parameters" (also "12 out of
    13 parameters", "all 13 structural parameters"). They define the ring N1-N2-C3-N4 with C5
    on N1 (four ring bonds, three ring angles) and each H by a bond and one angle. Nothing
    dependent is printed: the fifth ring bond R(N4-C5) and the angles C3-N4-C5, N1-C5-N4,
    N4-C3-H, N1-C5-H, C5-N1-H follow from the builder below (values in "Doubts").
Structure (comparison, NOT a reference): the same table's "CCSD(T) BTE" column (computed best
    theoretical estimate, no uncertainty), kept below. The cc-pCV5Z and cc-pCVQZ columns are not
    kept. The paper prints no second r_e^SE (the 26-isotopologue fit is only in SI Fig. S1, not
    obtained), so the ENTRY's alt_geometry_re is None.
Ground-state constants: Table 2 (normal species, S-reduction "exp." column), Table 3 (24 more,
    "S-reduced Hamiltonian, IIIr Representation", "exp." columns) and Table 4 ([1,3-2H],
    S-reduction "exp." column), A0, B0, C0 exactly as printed: 26 isotopologues (abstract: "we
    measured, assigned, and least-squares fit transitions for 26 isotopologues"). III^r only
    sets which axis is z in the Watson Hamiltonian; A0 > B0 > C0 are the usual a, b, c constants
    (a, b in the ring plane). The CONFIDENCE LEVEL of the parenthesised uncertainties is NOT
    STATED (no footnote or text says); they are stored as printed in measured_sigma_mhz. The
    structure fit used determinable constants A0'', B0'', C0'' averaged over the A and S
    reductions (text: "converted to determinable constants using eqs S.1−S.6 in the Supporting
    Information. The differences between the A- and S-reduction A0″, B0″, and C0″ determinable
    constants for all the isotopologues used in the structural determination were very small
    (<0.006 MHz)"), not obtained; the S-reduced A0, B0, C0 here differ from them by distortion
    terms of a few kHz (parent: A-reduction minus S-reduction A0, B0, C0 = +2.341, -2.322,
    +0.152 kHz), far below the engine's model error.

Atom order (the paper's numbering, Fig. 2 and Table 6): 0 N1, 1 N2, 2 C3, 3 N4, 4 C5, 5 H1 (on
    N1), 6 H3 (on C3), 7 H5 (on C5). Ring N1-N2-C3-N4-C5-N1; N1 carries the H of the
    1H-tautomer. Labels are kept AS PRINTED. [n-13C] -> C at position n (3 -> 2, 5 -> 4);
    [n-15N] -> N at position n (1 -> 0, 2 -> 1, 4 -> 3); [1-2H] -> the N-H (5). For the C-D
    positions the printed numbers 3 and 5 are SWAPPED relative to Table 6 and to the 13C/15N
    labels (first item of "Doubts"): [3-2H] -> the H on C5 (7), [5-2H] -> the H on C3 (6).
    A label with commas lists every substituted position, e.g. [1,3,5-2H, 2-15N] -> {5, 6, 7: D,
    1: 15N}; [1,5-2H] -> {5, 6: D}; [1,3-2H] -> {5, 7: D}. Only [3-2H], [5-2H], [1,5-2H] and
    the unscored [1,3-2H] are touched by the swap; every other D label is 1, 3,5 or 1,3,5.

NOT_SCORED: [1,3-2H], transcribed from Table 4 and kept, but left out of the authors' structure
    (text: "using all the moments of inertia from the available isotopologues (excluding
    [1,3-2H], vide infra)"; "In light of the A-reduction breakdown and poor fitting of the
    [1,3-2H] isotopologue, this isotopologue was excluded, and 25 isotopologues were used to
    determine the final reSE structure of 1H-1,2,4-triazole"; and on its S-reduction fit: "even
    the S-reduction was not adequate for fitting this isotopologue in the context of structure
    determination and did not provide A0″, B0″, and C0″ constants sufficiently free of
    centrifugal distortion"). It is a near-oblate top (Table 4 κ = 0.975). The other 25 are
    exactly the 25 of the structure (Table 5 lists the 26; no other species is excluded).

Doubts
    * C-D POSITIONS 3 AND 5 (settled by the data; the entry's one interpretive step). Read
      literally ([3-2H] = D on the H of C3), the Table 6 structure's rigid constants miss
      [3-2H], [5-2H], [1,5-2H] and [1,3-2H] by up to 2.46, 2.44, 5.59 and 5.79 %, while the 22
      others (parent included) sit at -0.77 to -0.91 %. With 3 and 5 swapped for the D
      positions only, all four sit at -0.77 to -0.89 %, within 0.10 percentage points of the
      parent's pattern (-0.875, -0.864, -0.910 %), like the rest. The authors' own computed
      constants say the same: the ratios CCSD(T)[n-2H] / CCSD(T)[parent] of Tables 2-4 match,
      at the Table 6 (or BTE) geometry, D on C5's H for "[3-2H]" (0.23 pp; on C3's H 1.36), on
      C3's H for "[5-2H]" (0.51; 2.04), N1-H + C3-H for "[1,5-2H]" (0.45; 4.41) and N1-H + C5-H
      for "[1,3-2H]" (0.46; 5.08). The 13C and 15N labels, in contrast, agree with Table 6 as
      printed in both columns (exp.: right sites <= 0.036 pp, wrong >= 0.23; CCSD(T): <= 0.051,
      >= 0.25). Of 16 readings of Table 6's three H parameters (which angle value, measured from
      which ring neighbour) times the two D mappings, the as-printed Table 6 with the swapped
      mapping fits the D species best (0.098 pp from the parent's offsets; next 0.32); every
      literal-mapping reading (>= 5.0 pp with [1,3-2H], >= 2.8 over the 19 scored D species) is worse than every swapped one (<= 2.4). So the
      constants printed as [3-2H] are those of D on the H bonded to C5 (the carbon bonded to N1
      and N4), and [5-2H] of D on C3's H. The subs below follow that; the labels stay as
      printed. No reading of Table 6's H labels fits the literal D labels, so the structure is
      kept as printed.
    * The authors doubt one of their own parameters: R(N4-C3) 1.3605(8) is the one value outside
      2σ of the BTE (1.3616; text: "Only one parameter, RN4−C3, is not in 2σ agreement at Niso =
      25 with the BTE, where the value exceeds 2σ by 0.0003 Å"; conclusions: "the discrepancy in
      the N4−C3 distance is an indicator that the inclusion of as many as 25 isotopologues may
      not be sufficient to determine all 13 structural parameters to the expected accuracy and
      precision or that some of the constants used are not adequately determined due to the low
      number of observed transitions"). Kept as printed; an engine error of ~1 mA on N4-C3 may
      partly be the reference's.
    * The dependent bond R(N4-C5) is not in Table 6, but Fig. 6 prints it, 1.3171(4) A, with
      C3-N4-C5 102.49(5) and N1-C5-N4 110.04(5) deg, 2σ (TRIAZOLE_124_RE_SE_DEPENDENT; found by
      the T-160 re-read, read off the figure); the builder
      gives 1.31708 A from the printed (rounded) parameters (the BTE parameters give 1.31715).
      Derived angles (deg): C3-N4-C5 102.495, N1-C5-N4 110.039, N4-C3-H 123.236, N1-C5-H
      123.395, C5-N1-H 129.495 (the last three are 360 minus the two printed angles at that
      atom). The ring sum is 540 by construction. Table 6 prints distances to 1e-4 A and angles
      to 1e-3 deg only; the geometry is built from those printed values, so R(N4-C5) carries
      their rounding (moving every input within half its last printed digit moved it by at
      most 0.104 mA in 2000 random draws).
    * Few-line species: [1,3,5-2H, 2-15N] (18 independent transitions), [1,3,5-2H, 1-15N] (24),
      [1,3,5-2H, 4-15N] (26), [3,5-2H, 2-15N] (27) and the other multiply substituted
      heavy-atom species (43-115), with d1, d2 and the sextic terms held at CCSD(T) values
      (square brackets in Table 3); their A0, B0 uncertainties are 0.010-0.89 MHz. The authors
      used all of them.
    * The text says Table 3 holds the constants "for all singly substituted isotopologues" and
      that the S-reduced fits "for all other isotopologues are presented in the Supporting
      Information"; Table 3 in fact prints all 24 non-parent species of the structure, singly
      and multiply substituted, with S-reduced exp. A0, B0, C0. Those are the ones used here.
    * Distortion columns not used here carry visible slips (e.g. Table 3 [1-15N] CCSD(T) HJ
      "0.0001357" beside exp. 0.001273(49); [1-15N] h3 CCSD(T) "0.00002" beside the "fixed at
      the CCSD(T) value" [0.000002]); none of these touches A0, B0, C0.
"""

import numpy as np

# ── Masses (u) ───────────────────────────────────────────────────────────────
# Copied from dev/monofluoro_references.py (module constants):
M_H, M_D = 1.00782503207, 2.01410177812
M_C12, M_C13 = 12.0, 13.00335483507
M_N14 = 14.0030740048
# As in the pyrimidine, thiazole, aziridine and pyridine entries (NIST "Atomic Weights and
# Isotopic Compositions", read 2026-11-26): 15N 15.00010889888(64).
M_N15 = 15.00010889888

ELEMS = ["N", "N", "C", "N", "C", "H", "H", "H"]
ATOM_LABELS = ["N1", "N2", "C3", "N4", "C5", "H1", "H3", "H5"]
PARENT_MASSES = [M_N14, M_N14, M_C12, M_N14, M_C12, M_H, M_H, M_H]

# ── Equilibrium structure (Table 6) ──────────────────────────────────────────
#: "r_e^SE CCSD(T)/cc-pCVTZ" (25 isotopologues): (value, uncertainty AS PRINTED, 2σ). Å / deg.
#: All thirteen rows; they are the thirteen INDEPENDENT parameters (no dependent row printed).
TRIAZOLE_124_RE_SE = {
    "C3-H": (1.0752, 0.0005),         # RC3−H (Å)        1.0752 (5)
    "C5-H": (1.0753, 0.0005),         # RC5−H (Å)        1.0753 (5)
    "N1-H": (1.0031, 0.0005),         # RN1−H (Å)        1.0031 (5)
    "C3-N2": (1.3208, 0.0009),        # RC3−N2 (Å)       1.3208 (9)
    "N1-C5": (1.3430, 0.0008),        # RN1−C5 (Å)       1.3430 (8)
    "N4-C3": (1.3605, 0.0008),        # RN4−C3 (Å)       1.3605 (8)
    "N1-N2": (1.3513, 0.0007),        # RN1−N2 (Å)       1.3513 (7)
    "N2-C3-H": (121.431, 0.086),      # θN2−C3−H (deg)   121.431 (86)
    "N4-C5-H": (126.566, 0.089),      # θN4−C5−H (deg)   126.566 (89)
    "N2-N1-H": (120.099, 0.082),      # θN2−N1−H (deg)   120.099 (82)
    "N1-N2-C3": (101.727, 0.050),     # θN1−N2−C3 (deg)  101.727 (50)
    "N2-N1-C5": (110.406, 0.059),     # θN2−N1−C5 (deg)  110.406 (59)
    "N2-C3-N4": (115.333, 0.052),     # θN2−C3−N4 (deg)  115.333 (52)
}
#: Dependent, not in Table 6: printed on Fig. 6 (p. 8205), 2σ as its caption states.
TRIAZOLE_124_RE_SE_DEPENDENT = {
    "N4-C5": (1.3171, 0.0004),        # Fig. 6: 1.3171 (4) Å
    "C3-N4-C5": (102.49, 0.05),       # Fig. 6: 102.49 (5)°
    "N1-C5-N4": (110.04, 0.05),       # Fig. 6: 110.04 (5)°
}
TRIAZOLE_124_RE_SE_SIGMA_LEVEL = "2sigma"   # Fig. 6 caption, text and abstract, as the source states
#: The same, halved to 1σ (arithmetic on the printed 2σ, nothing else).
TRIAZOLE_124_RE_SE_1SIGMA = {k: (v, u / 2.0) for k, (v, u) in TRIAZOLE_124_RE_SE.items()}
TRIAZOLE_124_RE_SE_SOURCE = (
    "r_e^SE, Bunn, Esselman, Franke, Kougias, McMahon, Stanton, Widicus Weaver & Woods, J. Phys. "
    "Chem. A 126, 8196 (2022), doi 10.1021/acs.jpca.2c06038, Table 6 'r_e^SE CCSD(T)/cc-pCVTZ' "
    "(25 isotopologues): r(C3-H) = 1.0752(5), r(C5-H) = 1.0753(5), r(N1-H) = 1.0031(5), "
    "r(C3-N2) = 1.3208(9), r(N1-C5) = 1.3430(8), r(N4-C3) = 1.3605(8), r(N1-N2) = 1.3513(7) A, "
    "N2-C3-H = 121.431(86), N4-C5-H = 126.566(89), N2-N1-H = 120.099(82), N1-N2-C3 = "
    "101.727(50), N2-N1-C5 = 110.406(59), N2-C3-N4 = 115.333(52) deg; r(N4-C5) dependent, not "
    "printed; 2-sigma")
#: Table 6 "CCSD(T) BTE" column: COMPUTED best theoretical estimate r_e, no uncertainty.
#: Kept only to show the r_e^SE - r_e gap; NOT a reference.
TRIAZOLE_124_RE_BTE = {
    "C3-H": 1.0752, "C5-H": 1.0756, "N1-H": 1.0031, "C3-N2": 1.3209, "N1-C5": 1.3433,
    "N4-C3": 1.3616, "N1-N2": 1.3516, "N2-C3-H": 121.480, "N4-C5-H": 126.572,
    "N2-N1-H": 120.080, "N1-N2-C3": 101.754, "N2-N1-C5": 110.388, "N2-C3-N4": 115.311,
}
PARAM_ORDER = ("C3-H", "C5-H", "N1-H", "C3-N2", "N1-C5", "N4-C3", "N1-N2",
               "N2-C3-H", "N4-C5-H", "N2-N1-H", "N1-N2-C3", "N2-N1-C5", "N2-C3-N4")


def triazole_124_geometry_re(r_c3h, r_c5h, r_n1h, r_c3n2, r_n1c5, r_n4c3, r_n1n2,
                             a_n2c3h, a_n4c5h, a_n2n1h, a_n1n2c3, a_n2n1c5, a_n2c3n4):
    """Planar 1H-1,2,4-triazole in this file's atom order (N1, N2, C3, N4, C5, H1, H3, H5) from
    the thirteen independent parameters of Table 6 (Å, degrees), in the xy plane.

    N1 at the origin, N2 on +x, the ring on +y. C5 from N1 (r(N1-C5), N2-N1-C5, on +y); C3 from
    N2 (r(C3-N2), N1-N2-C3, on +y); N4 from C3 (r(N4-C3), N2-C3-N4, on C5's side of the N2-C3
    line). Each H leaves its atom on the side away from the ring, its angle measured from the
    named ring bond (H1 from N1-N2, H3 from C3-N2, H5 from C5-N4). The fifth ring bond N4-C5
    closes the ring and, like the ring angles at N4 and C5 and the second angle at each
    H-bearing atom, follows.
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

    n1 = np.zeros(2)
    n2 = np.array([r_n1n2, 0.0])
    c5 = place(n1, n2, r_n1c5, a_n2n1c5, lambda p: -p[1])                   # ring on +y
    c3 = place(n2, n1, r_c3n2, a_n1n2c3, lambda p: -p[1])
    n4 = place(c3, n2, r_n4c3, a_n2c3n4, lambda p: np.linalg.norm(p - c5))   # towards C5
    ring = np.mean([n1, n2, c3, n4, c5], axis=0)
    away = lambda p: -np.linalg.norm(p - ring)                               # noqa: E731
    h1 = place(n1, n2, r_n1h, a_n2n1h, away)
    h3 = place(c3, n2, r_c3h, a_n2c3h, away)
    h5 = place(c5, n4, r_c5h, a_n4c5h, away)
    xy = [n1, n2, c3, n4, c5, h1, h3, h5]
    return np.array([[p[0], p[1], 0.0] for p in xy])


GEOMETRY_RE = triazole_124_geometry_re(*(TRIAZOLE_124_RE_SE[k][0] for k in PARAM_ORDER))
GEOMETRY_BTE = triazole_124_geometry_re(*(TRIAZOLE_124_RE_BTE[k] for k in PARAM_ORDER))

# ── Ground-state constants ───────────────────────────────────────────────────
CONSTANTS_KIND = ("A0, B0, C0, S reduction, III^r (Table 2 S-reduction exp. column for the "
                  "parent, Table 3, Table 4 S-reduction exp. column)")
SIGMA_LEVEL_CONSTANTS = "not stated by the source (printed parenthesised uncertainties)"
#: label, subs {atom index: mass}, (A0, B0, C0) MHz as printed, decimals as printed, the printed
#: parenthesised uncertainty converted to MHz (level not stated). The parent is first; then
#: Table 3 in its printed order; [1,3-2H] (Table 4, NOT_SCORED) last.
SPECIES = [
    # Table 2, S reduction, exp.: 10245.085359(43) | 9832.078475(40) | 5015.130260(45)
    {"label": '1H-1,2,4-Triazole', "subs": {},
     "abc_mhz": (10245.085359, 9832.078475, 5015.130260), "decimals": (6, 6, 6),
     "measured_sigma_mhz": (4.3e-05, 4.0e-05, 4.5e-05)},
    # Table 3 '[3-13C]' exp.: 10003.10721(21) | 9831.05887(21) | 4956.151562(95)
    {"label": '[3-13C]', "subs": {2: M_C13},
     "abc_mhz": (10003.10721, 9831.05887, 4956.151562), "decimals": (5, 5, 6),
     "measured_sigma_mhz": (0.00021, 0.00021, 9.5e-05)},
    # Table 3 '[5-13C]' exp.: 10116.58765(14) | 9716.44205(13) | 4954.227006(85)
    {"label": '[5-13C]', "subs": {4: M_C13},
     "abc_mhz": (10116.58765, 9716.44205, 4954.227006), "decimals": (5, 5, 6),
     "measured_sigma_mhz": (0.00014, 0.00013, 8.5e-05)},
    # Table 3 '[1-15N]' exp.: 10136.19906(32) | 9713.28028(36) | 4958.10645(12)
    {"label": '[1-15N]', "subs": {0: M_N15},
     "abc_mhz": (10136.19906, 9713.28028, 4958.10645), "decimals": (5, 5, 5),
     "measured_sigma_mhz": (0.00032, 0.00036, 0.00012)},
    # Table 3 '[2-15N]' exp.: 10219.2185(25) | 9597.8202(21) | 4947.38027(13)
    {"label": '[2-15N]', "subs": {1: M_N15},
     "abc_mhz": (10219.2185, 9597.8202, 4947.38027), "decimals": (4, 4, 5),
     "measured_sigma_mhz": (0.0025, 0.0021, 0.00013)},
    # Table 3 '[4-15N]' exp.: 10233.9235(18) | 9573.2825(14) | 4944.28272(11)
    {"label": '[4-15N]', "subs": {3: M_N15},
     "abc_mhz": (10233.9235, 9573.2825, 4944.28272), "decimals": (4, 4, 5),
     "measured_sigma_mhz": (0.0018, 0.0014, 0.00011)},
    # Table 3 '[1-2H]' exp.: 10055.12879(13) | 9226.49583(13) | 4809.86098(14)
    {"label": '[1-2H]', "subs": {5: M_D},
     "abc_mhz": (10055.12879, 9226.49583, 4809.86098), "decimals": (5, 5, 5),
     "measured_sigma_mhz": (0.00013, 0.00013, 0.00014)},
    # Table 3 '[3-2H]' exp.: 9995.23773(28) | 9197.88048(23) | 4788.16303(24)
    # D on the H of C5 (index 7), not C3: see Doubts (the printed 3/5 D labels are swapped).
    {"label": '[3-2H]', "subs": {7: M_D},
     "abc_mhz": (9995.23773, 9197.88048, 4788.16303), "decimals": (5, 5, 5),
     "measured_sigma_mhz": (0.00028, 0.00023, 0.00024)},
    # Table 3 '[5-2H]' exp.: 9834.16097(29) | 9350.76629(28) | 4791.33543(19)
    # D on the H of C3 (index 6), not C5: see Doubts.
    {"label": '[5-2H]', "subs": {6: M_D},
     "abc_mhz": (9834.16097, 9350.76629, 4791.33543), "decimals": (5, 5, 5),
     "measured_sigma_mhz": (0.00029, 0.00028, 0.00019)},
    # Table 3 '[3,5-2H]' exp.: 9700.13103(16) | 8679.60003(11) | 4579.10318(15)
    {"label": '[3,5-2H]', "subs": {6: M_D, 7: M_D},
     "abc_mhz": (9700.13103, 8679.60003, 4579.10318), "decimals": (5, 5, 5),
     "measured_sigma_mhz": (0.00016, 0.00011, 0.00015)},
    # Table 3 '[1,5-2H]' exp.: 9719.59497(35) | 8736.00399(25) | 4599.30603(22)
    # D on N1-H and on the H of C3 (indices 5, 6), not C5: see Doubts.
    {"label": '[1,5-2H]', "subs": {5: M_D, 6: M_D},
     "abc_mhz": (9719.59497, 8736.00399, 4599.30603), "decimals": (5, 5, 5),
     "measured_sigma_mhz": (0.00035, 0.00025, 0.00022)},
    # Table 3 '[1,3,5-2H]' exp.: 9233.86009(23) | 8427.46382(19) | 4404.78165(19)
    {"label": '[1,3,5-2H]', "subs": {5: M_D, 6: M_D, 7: M_D},
     "abc_mhz": (9233.86009, 8427.46382, 4404.78165), "decimals": (5, 5, 5),
     "measured_sigma_mhz": (0.00023, 0.00019, 0.00019)},
    # Table 3 '[1-2H, 3-13C]' exp.: 9925.960(44) | 9126.954(39) | 4753.22728(48)
    {"label": '[1-2H, 3-13C]', "subs": {2: M_C13, 5: M_D},
     "abc_mhz": (9925.960, 9126.954, 4753.22728), "decimals": (3, 3, 5),
     "measured_sigma_mhz": (0.044, 0.039, 0.00048)},
    # Table 3 '[1-2H, 5-13C]' exp.: 9815.766(10) | 9226.715(11) | 4754.44244(43)
    {"label": '[1-2H, 5-13C]', "subs": {4: M_C13, 5: M_D},
     "abc_mhz": (9815.766, 9226.715, 4754.44244), "decimals": (3, 3, 5),
     "measured_sigma_mhz": (0.010, 0.011, 0.00043)},
    # Table 3 '[1-2H, 1-15N]' exp.: 10043.662(74) | 9055.122(64) | 4760.2868(12)
    {"label": '[1-2H, 1-15N]', "subs": {0: M_N15, 5: M_D},
     "abc_mhz": (10043.662, 9055.122, 4760.2868), "decimals": (3, 3, 4),
     "measured_sigma_mhz": (0.074, 0.064, 0.0012)},
    # Table 3 '[1-2H, 2-15N]' exp.: 9874.25(12) | 9153.35(11) | 4748.4501(11)
    {"label": '[1-2H, 2-15N]', "subs": {1: M_N15, 5: M_D},
     "abc_mhz": (9874.25, 9153.35, 4748.4501), "decimals": (2, 2, 4),
     "measured_sigma_mhz": (0.12, 0.11, 0.0011)},
    # Table 3 '[1-2H, 4-15N]' exp.: 10028.23(11) | 9001.655(99) | 4741.9886(14)
    {"label": '[1-2H, 4-15N]', "subs": {3: M_N15, 5: M_D},
     "abc_mhz": (10028.23, 9001.655, 4741.9886), "decimals": (2, 3, 4),
     "measured_sigma_mhz": (0.11, 0.099, 0.0014)},
    # Table 3 '[3,5-2H, 3-13C]' exp.: 9672.736(82) | 8527.547(65) | 4530.4206(11)
    {"label": '[3,5-2H, 3-13C]', "subs": {2: M_C13, 6: M_D, 7: M_D},
     "abc_mhz": (9672.736, 8527.547, 4530.4206), "decimals": (3, 3, 4),
     "measured_sigma_mhz": (0.082, 0.065, 0.0011)},
    # Table 3 '[3,5-2H, 5-13C]' exp.: 9688.46(14) | 8510.11(11) | 4528.9155(12)
    {"label": '[3,5-2H, 5-13C]', "subs": {4: M_C13, 6: M_D, 7: M_D},
     "abc_mhz": (9688.46, 8510.11, 4528.9155), "decimals": (2, 2, 4),
     "measured_sigma_mhz": (0.14, 0.11, 0.0012)},
    # Table 3 '[3,5-2H, 2-15N]' exp.: 9574.56(35) | 8571.82(28) | 4521.0873(29)
    {"label": '[3,5-2H, 2-15N]', "subs": {1: M_N15, 6: M_D, 7: M_D},
     "abc_mhz": (9574.56, 8571.82, 4521.0873), "decimals": (2, 2, 4),
     "measured_sigma_mhz": (0.35, 0.28, 0.0029)},
    # Table 3 '[1,3,5-2H, 3-13C]' exp.: 9234.476(29) | 8256.767(29) | 4357.8117(12)
    {"label": '[1,3,5-2H, 3-13C]', "subs": {2: M_C13, 5: M_D, 6: M_D, 7: M_D},
     "abc_mhz": (9234.476, 8256.767, 4357.8117), "decimals": (3, 3, 4),
     "measured_sigma_mhz": (0.029, 0.029, 0.0012)},
    # Table 3 '[1,3,5-2H, 5-13C]' exp.: 9167.148(44) | 8315.129(40) | 4358.8692(11)
    {"label": '[1,3,5-2H, 5-13C]', "subs": {4: M_C13, 5: M_D, 6: M_D, 7: M_D},
     "abc_mhz": (9167.148, 8315.129, 4358.8692), "decimals": (3, 3, 4),
     "measured_sigma_mhz": (0.044, 0.040, 0.0011)},
    # Table 3 '[1,3,5-2H, 1-15N]' exp.: 9171.50(39) | 8322.66(34) | 4361.8725(38)
    {"label": '[1,3,5-2H, 1-15N]', "subs": {0: M_N15, 5: M_D, 6: M_D, 7: M_D},
     "abc_mhz": (9171.50, 8322.66, 4361.8725), "decimals": (2, 2, 4),
     "measured_sigma_mhz": (0.39, 0.34, 0.0038)},
    # Table 3 '[1,3,5-2H, 2-15N]' exp.: 9042.54(89) | 8394.41(83) | 4351.9015(52)
    {"label": '[1,3,5-2H, 2-15N]', "subs": {1: M_N15, 5: M_D, 6: M_D, 7: M_D},
     "abc_mhz": (9042.54, 8394.41, 4351.9015), "decimals": (2, 2, 4),
     "measured_sigma_mhz": (0.89, 0.83, 0.0052)},
    # Table 3 '[1,3,5-2H, 4-15N]' exp.: 9022.72(42) | 8402.85(38) | 4349.5435(22)
    {"label": '[1,3,5-2H, 4-15N]', "subs": {3: M_N15, 5: M_D, 6: M_D, 7: M_D},
     "abc_mhz": (9022.72, 8402.85, 4349.5435), "decimals": (2, 2, 4),
     "measured_sigma_mhz": (0.42, 0.38, 0.0022)},
    # Table 4, S reduction, exp.; NOT_SCORED: 9236.4197(11) | 9178.16473(86) | 4602.11180(22)
    # D on N1-H and on the H of C5 (indices 5, 7), not C3: see Doubts.
    {"label": '[1,3-2H]', "subs": {5: M_D, 7: M_D},
     "abc_mhz": (9236.4197, 9178.16473, 4602.11180), "decimals": (4, 5, 5),
     "measured_sigma_mhz": (0.0011, 0.00086, 0.00022)},
]
#: Kept as printed, not scored: the species the authors left out of their 25-isotopologue
#: structure ("this isotopologue was excluded"). See the module docstring.
NOT_SCORED = ("[1,3-2H]",)

# ── Entry, in the shape of dev/monofluoro_references.py ──────────────────────
ENTRY = {
    "key": "triazole_124",
    "name": "1H-1,2,4-Triazole",
    "formula": "c-C2H3N3",
    "elems": ELEMS,
    "geometry": GEOMETRY_RE,
    "masses": np.array(PARENT_MASSES),
    # All 26 transcribed species; NOT_SCORED ([1,3-2H]) is for the set to leave out, as
    # dev/validation_references.SCORED_SPECIES does for aziridine and pyridine.
    "species": [{"label": s["label"], "subs": dict(s["subs"]), "abc_mhz": s["abc_mhz"],
                 "decimals": s["decimals"], "measured_sigma_mhz": s["measured_sigma_mhz"]}
                for s in SPECIES],
    "structure_source": TRIAZOLE_124_RE_SE_SOURCE,
    "structure_type": "r_e",
    "geometry_re_source": TRIAZOLE_124_RE_SE_SOURCE,
    # Largest bond uncertainty as the source prints it (2σ): 0.9 mA on R(C3-N2) (an independent
    # parameter; the text: "≤0.0009 Å"). Halved to 1σ: 0.45 mA, inside
    # RE_REFERENCE_MAX_UNCERTAINTY_MA = 0.5. The dependent R(N4-C5) is (4) on Fig. 6.
    "geometry_re_uncertainty_ma": 0.9,
    "constants_source": ("Bunn et al., J. Phys. Chem. A 126, 8196 (2022), Table 2 (S reduction), "
                         "Table 3 and Table 4 (S reduction): A0, B0, C0, S reduction, III^r, 26 "
                         "isotopologues (the 25 of its structure, and [1,3-2H], not scored); "
                         "uncertainty level not stated"),
    "bonds": {
        "N1-N2": [(0, 1)],
        "C3-N2": [(1, 2)],
        "N4-C3": [(2, 3)],
        "N4-C5": [(3, 4)],      # dependent (closes the ring); not in Table 6, Fig. 6 1.3171(4)
        "N1-C5": [(0, 4)],
        "N1-H": [(0, 5)],
        "C3-H": [(2, 6)],
        "C5-H": [(4, 7)],
    },
    "angles": {
        "N2-N1-C5": [(1, 0, 4)],
        "N1-N2-C3": [(0, 1, 2)],
        "N2-C3-N4": [(1, 2, 3)],
        "N2-N1-H": [(1, 0, 5)],
        "N2-C3-H": [(1, 2, 6)],
        "N4-C5-H": [(3, 4, 7)],
    },
    "alt_geometry_re": None,
    "alt_geometry_re_source": ("none: Table 6 prints one r_e^SE (25 isotopologues); the "
                               "26-isotopologue fit is only in SI Fig. S1, not obtained"),
    "computed_geometry_re_bte": GEOMETRY_BTE,
}
