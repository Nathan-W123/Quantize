"""Validation-molecule entry: furan, c-C4H4O (C2v, planar, 9 atoms). Standalone; needs only numpy.

Every number below is transcribed from a downloaded source; furan.numbers.json (same folder)
gives each one with its table, row, column and the exact text line. The species rows were read
off the SI text by a parser (each row's printed tokens are quoted above it), cross-checked
against a second text extraction and read by eye on 300-dpi page images; the checks are
recorded in furan.numbers.json "checks".

Source (structure AND constants, ONE paper)
-------------------------------------------
Mehalko, Esselman, Franke, Holdren, Wenzel, Stewart, Burke, McGuire, Woods & McMahon, "Structure
of Furan from 44 Isotopologues - Resolving Differences in the Theoretical (re) and
Semi-Experimental Equilibrium (reSE) Structures", J. Phys. Chem. A 130, 7783-7800 (2026), doi
10.1021/acs.jpca.6c04036, CC-BY 4.0, PMC13637081. Main paper and SI (jp6c04036_si_001.pdf, 83
pages) from https://pmc-oa-opendata.s3.amazonaws.com/PMC13637081.1/ ; the SI zip
(jp6c04036_si_002.zip, downloaded with them: CFOUR xrefit outputs, SPFIT files) was used for
cross-checks only.

Structure (primary, r_e^SE): main-text Table 4, column "reSE(final)c(Recommended)" (N_iso = 44,
    N_I = 88): all three rotational constants of all 44 isotopologues, CCSD(T)/cc-pCVTZ
    vibration-rotation corrections re-evaluated at the reSE(initial) geometry (the paper's
    principal-axis-rotation fix) and CCSD(T)/cc-pCVTZ electron-mass corrections. Uncertainties
    are 2σ AS PRINTED: Table 4 footnote c ("Uncertainties reported are 2σ values."); Fig. 9
    caption ("along with 2σ statistical uncertainties for experimental parameters"); Fig. 10
    caption ("Uncertainties shown are 2σ."). Eight independent parameters (text: "the eight
    structural parameters of furan"), set in upright bold in the table; R C3-C4, θC3-C2-H,
    θC4-C3-H and θC2-C3-C4 are set in ITALICS (font ArnoPro-Italic, pdftohtml -xml; also read
    on a 600-dpi render) = footnote b, "a dependent parameter determined in an alternate
    Z-matrix or by mathematical relationships with propagated statistical uncertainty". (Bold
    is footnote a, "facilitate comparison", not independence.) The builder takes the eight
    independent ones; the four dependent ones are kept for the check. The authors' unrounded
    fit (furan_reSE_final.out "Rfinal") rounds to all eight printed values, and 2 x its "Stat.
    Uncert." rounds to all eight printed 2σ figures; its z-matrix parameters are exactly
    r(O-C2), half of θC2-O-C5, r(C2-C3), θO-C2-C3, r(C2-H), θO-C2-H, r(C3-H), θC2-C3-H.
Structure (comparison): the same table's "reSE(initial)" column (44 isotopologues, N_I = 84:
    A and B of [2-13C], [2,3-2H, 4-13C], [2,4-2H], [2,4-2H, 4-13C] left out, corrections at the
    CCSD(T)/cc-pCVTZ geometry), and the computed "CCSD(T) BTE" column (CCSD(T)/cc-pCV5Z +
    basis, correlation, relativistic and DBOC corrections; no uncertainty, NOT a reference).
    The table's first column (Ozer et al., 8 isotopologues) and its CCSD(T)/cc-pCV5Z column
    are not kept.
Ground-state constants: SI Table S4, "Spectroscopic constants of furan isotopologues
    (S-reduced Hamiltonian, IIIr representation)", A0, B0, C0 exactly as printed for all 44
    isotopologues (the parent's equal main-text Table 1's S-reduction column). S4 rather than
    S3 (A reduction, I^r) because it prints A0, B0, C0 with uncertainties for all 44 and the
    other entries score S-reduced constants. The paper fitted the S reduction in the III^r
    representation only ("only the A reduction, I representation and S reduction, III
    representation were utilized"; footnote a: left-handed SPFIT output converted to
    right-handed); A0 >= B0 >= C0 keep their usual meaning in every column. The CONFIDENCE
    LEVEL of the parenthesised uncertainties is NOT STATED (the SI, p. S3, calls them
    "statistical uncertainties" and gives no level); they are stored as printed in
    measured_sigma_mhz. The structure fit did not use these directly but the DETERMINABLE
    constants A0'', B0'', C0'' averaged over the A and S reductions (SI Eqs. S1-S6, Table S5,
    furan_reSE_final.out); the S-reduced A0, B0, C0 here differ from those averages by at most
    0.014 MHz, far below the engine's model error.

Atom order (the paper's ring numbering, O = 1, Fig. 1): 0 O1, 1 C2, 2 C3, 3 C4, 4 C5, 5 H2 (on
    C2), 6 H3 (on C3), 7 H4 (on C4), 8 H5 (on C5). O1 lies on the C2 axis; C2/C5, C3/C4, H2/H5,
    H3/H4 are mirror pairs. [18O] -> O1; [n-13C] -> 13C at Cn (index n-1); [n-2H] -> D on Cn
    (index n+3); so [2,3-2H, 5-13C] = {4: 13C, 5: D, 6: D}. Labels are the paper's (SI Table S2
    numbers them 001-052): [2,4-2H] is the same molecule as [3,5-2H], [2,3,4-2H] has the one
    H left on an alpha carbon (C5), [2,3,5-2H] on a beta carbon (C4). Every placement agrees
    with the isotopomer mass lines of the authors' own fit (furan_reSE_final.out, z-matrix
    order O, C2, C5, C3, C4, H2, H5, H3, H4), each species matched to its line by its
    determinable constants (furan.numbers.json "checks").
Frame: Cartesian, Angstrom: O1 at the origin, the C2 axis along x (the parent's a axis) with
    the ring on -x, the molecule in the xy plane; C2, C3, H2, H3 on +y.

Doubts
    * C3-C4 is OFF PRINT BY MORE THAN ROUNDING. Built from the eight printed independent values
      (the other entries' convention), θC3-C2-H and θC2-C3-C4 come out at print and θC4-C3-H at
      127.656 (printed 127.655; unrounded fit 127.6553), but R C3-C4 at 1.43324 Å against the
      printed 1.4331(3) (unrounded fit 1.43313): +0.14 mA, 0.47 of its printed 2σ. It is the
      inputs' rounding (+0.11 mA on the unrounded fit's value): r(O-C2) 1.3595 for 1.359455
      gives +0.072 mA (x 2 sin(θC2-O-C5 / 2) = 1.60), r(C2-C3) +0.019 and θO-C2-C3 +0.018 mA,
      the rest < 0.003 mA. GEOMETRY_RE_XREFIT, built from the
      unrounded fit, gives all twelve printed values to their rounding (C3-C4 1.43313); its
      rigid constants minus the authors' empirical Be reproduce SI Table S6's final residuals
      to 0.002 MHz (all <= 0.35 MHz), while GEOMETRY_RE's are up to 0.88 MHz off those Be.
    * SI Table S4's printed inertial defects agree with its own A0, B0, C0 (I = 505379.009 / B)
      to rounding for 42 species, not for two: [3,4-2H, 3-13C] prints 0.04934(15), its
      constants give 0.049536; [2,3,5-2H, 5-13C] prints 0.04618(39), its constants give
      0.045987. For both, the printed A0, B0, C0 map onto Table S5's S-reduction determinable
      constants (SI Eqs. S4-S6) like every other species, Table S3 prints 0.04955(15) and
      0.046001(30) (matching its own constants) and main Table 2 prints Δi0 0.04947 and
      0.04592 (= the fit's determinable constants, 0.049467 and 0.045923): the two S4 Δi
      entries are the slips. Constants kept as printed.
    * SI Table S5's S-reduction determinable constants of [2,3-2H, 3-13C], [2,3-2H, 4-13C]
      (up to 11 kHz) and [2,3,4-2H, 3-13C] (1.8 kHz), and the A-reduction ones of
      [2,3-2H, 3-13C] (8.9 kHz), are not what Tables S4/S3's printed constants give through
      SI Eqs. S1-S6 (every other species: S3 to 0.1 Hz, S4 to 14 Hz); the fit inputs
      (furan_reSE_final.out) follow S5. The determinable constants from S3 and from S4 differ
      by <= 9 kHz for these as for every species. Far below the engine's model error; S4 kept
      as printed.
    * SI Table S5 prints, for its third ([3-2H, n-13C], [2,3-2H]) and seventh ([2,3,4-2H] and
      its four 13C) blocks, "Mean" rows identical to the A-reduction rows instead of the A/S
      averages; furan_reSE_final.out uses the true averages (e.g. [3-2H, 2-13C] A0'' 9183.7453
      = mean of 9183.7429444 and 9183.7477115). A slip in the SI table; not used here.
    * In the reSE(initial) column the dependent θC2-C3-C4 105.990(25) and θC4-C3-H 127.660(17)
      are not those of that column's own independent parameters (105.993 and 127.657): the
      authors' alternate-z-matrix runs for it (furan_reSE_alt.out, _alt2.out) fit all 44 species
      with all three constants (88 moments), not the initial fit's 84, and give O-C2 1.35934,
      O-C2-H 115.874 against the column's 1.3594, 115.861. Comparison column only.
    * Abstract: "<=0.0003 Å uncertainties in bond distances and <=0.02° in bond angles"; Table 4
      prints 0.023 deg on θC3-C2-H (dependent; the text says so: "the largest uncertainty being
      0.023°"). Stored as printed.
    * 29 species (the 13C species of the partly deuterated furans and [2,3,4,5-2H, 18O]) are
      fitted from 30-181 lines with d1 and/or d2 (and most sextic constants) held at computed
      CCSD(T)/cc-pCVTZ values (square brackets in Table S4); their A0, B0 uncertainties are
      1.3-98 kHz ([2-2H, 4-13C]: 98 and 87 kHz). The other 15 are at most 1.5 kHz.
    * Four species ([2-13C], [2,3-2H, 4-13C], [2,4-2H], [2,4-2H, 4-13C]) had large residuals or
      axis-rotation differences with the corrections at the CCSD(T) geometry; the recommended
      fit uses all three of their constants ("No rotational constants were excluded from the
      new structure determination"; all 44 observed isotopologues have weight 1 in
      furan_reSE_final.out, whose 10 weight-0 slots are unobserved placeholders), so none is
      left out here.
    * [18O]'s A0 is 0.705 MHz above the parent's, although O1 lies on the a axis (rigid A
      unchanged): a vibrational difference, 0.0075 % of A; the isotope-shift check passes
      (0.038 percentage points, set by B).
    * SI Table S4 (p. S21) sets the mass number of "2H" in the [2,4-2H, 4-13C] heading on the
      line, not as a superscript (its "13" is superscripted); typography only.
NOT_SCORED: none. The recommended structure used every constant of all 44 species.
"""

import numpy as np

# ── Masses (u) ───────────────────────────────────────────────────────────────
# Copied from dev/monofluoro_references.py (module constants; M_O18 as decided in D-156):
M_H, M_D = 1.00782503207, 2.01410177812
M_C12, M_C13 = 12.0, 13.00335483507
M_O16, M_O18 = 15.9949146196, 17.9991610

ELEMS = ["O", "C", "C", "C", "C", "H", "H", "H", "H"]
ATOM_LABELS = ["O1", "C2", "C3", "C4", "C5", "H2", "H3", "H4", "H5"]
PARENT_MASSES = [M_O16, M_C12, M_C12, M_C12, M_C12, M_H, M_H, M_H, M_H]

# ── Equilibrium structures (main-text Table 4) ───────────────────────────────
#: "reSE(final) (Recommended)", 44 isotopologues: (value, uncertainty AS PRINTED, 2σ). Å / deg.
#: The eight INDEPENDENT parameters (upright in the table; the xrefit z-matrix variables).
FURAN_RE_SE = {
    "O-C2": (1.3595, 0.0002),         # RO−C2 (Å)       1.3595 (2)     xrefit R1
    "C2-C3": (1.3547, 0.0002),        # RC2−C3 (Å)      1.3547 (2)     xrefit R2
    "C2-H": (1.0736, 0.0001),         # RC2−H (Å)       1.0736 (1)     xrefit R3
    "C3-H": (1.0749, 0.0001),         # RC3−H (Å)       1.0749 (1)     xrefit R4
    "O-C2-C3": (110.720, 0.014),      # θO−C2−C3 (°)   110.720 (14)    xrefit A2
    "O-C2-H": (115.868, 0.019),       # θO−C2−H (°)    115.868 (19)    xrefit A3
    "C2-C3-H": (126.352, 0.018),      # θC2−C3−H (°)   126.352 (18)    xrefit A4
    "C2-O-C5": (106.576, 0.020),      # θC2−O−C5 (°)   106.576 (20)    xrefit 2 x A1
}
#: Same column, ITALIC (footnote b, "a dependent parameter ... with propagated statistical
#: uncertainty"): dependent, 2σ as printed.
FURAN_RE_SE_DEPENDENT = {
    "C3-C4": (1.4331, 0.0003),        # RC3−C4 (Å)      1.4331 (3)  (italic)
    "C3-C2-H": (133.412, 0.023),      # θC3−C2−H (°)   133.412 (23) (italic)
    "C4-C3-H": (127.655, 0.010),      # θC4−C3−H (°)   127.655 (10) (italic)
    "C2-C3-C4": (105.992, 0.021),     # θC2−C3−C4 (°)  105.992 (21) (italic)
}
FURAN_RE_SE_SIGMA_LEVEL = "2sigma"     # Table 4 footnote c, Fig. 9 and 10 captions, as stated
#: The same, halved to 1σ (arithmetic on the printed 2σ, nothing else).
FURAN_RE_SE_1SIGMA = {k: (v, u / 2.0) for k, (v, u) in FURAN_RE_SE.items()}
FURAN_RE_SE_SOURCE = (
    "r_e^SE, Mehalko, Esselman, Franke, Holdren, Wenzel, Stewart, Burke, McGuire, Woods & "
    "McMahon, J. Phys. Chem. A 130, 7783 (2026), doi 10.1021/acs.jpca.6c04036, Table 4 "
    "'reSE(final) (Recommended)' (44 isotopologues, CCSD(T)/cc-pCVTZ vibration-rotation "
    "corrections at the reSE(initial) geometry and electron-mass corrections): r(O-C2) = "
    "1.3595(2), r(C2-C3) = 1.3547(2), r(C2-H) = 1.0736(1), r(C3-H) = 1.0749(1) A, O-C2-C3 = "
    "110.720(14), O-C2-H = 115.868(19), C2-C3-H = 126.352(18), C2-O-C5 = 106.576(20) deg; "
    "dependent r(C3-C4) = 1.4331(3) A; 2-sigma")
#: The authors' unrounded fit (SI zip, furan_reSE_final.out, "Rfinal"; C2-O-C5 = 2 x A1).
#: Comparison only: rounds to every printed independent value above.
FURAN_RE_SE_XREFIT = {
    "O-C2": 1.3594548922, "C2-C3": 1.3547342035, "C2-H": 1.0735953581, "C3-H": 1.0749454642,
    "O-C2-C3": 110.7196139928, "O-C2-H": 115.8679079603, "C2-C3-H": 126.3523248758,
    "C2-O-C5": 2 * 53.2879635120,
}
#: Table 4 "reSE(initial)" (44 isotopologues, 84 moments; see the module docstring), 2σ.
FURAN_RE_SE_INITIAL = {
    "O-C2": (1.3594, 0.0002), "C2-C3": (1.3546, 0.0002), "C2-H": (1.0736, 0.0001),
    "C3-H": (1.0750, 0.0001), "O-C2-C3": (110.720, 0.014), "O-C2-H": (115.861, 0.019),
    "C2-C3-H": (126.349, 0.018), "C2-O-C5": (106.573, 0.020),
}
#: Same column, italic (dependent), as printed (see Doubts: not from the same fit).
FURAN_RE_SE_INITIAL_DEPENDENT = {
    "C3-C4": (1.4331, 0.0005), "C3-C2-H": (133.418, 0.023), "C4-C3-H": (127.660, 0.017),
    "C2-C3-C4": (105.990, 0.025),
}
#: Table 4 "CCSD(T) BTE" column: COMPUTED best theoretical estimate r_e, no uncertainty.
#: Kept only to show the r_e^SE - r_e gap; NOT a reference.
FURAN_RE_BTE = {
    "O-C2": 1.3600, "C2-C3": 1.3548, "C2-H": 1.0738, "C3-H": 1.0750,
    "O-C2-C3": 110.723, "O-C2-H": 115.862, "C2-C3-H": 126.340, "C2-O-C5": 106.553,
}
FURAN_RE_BTE_OTHER = {"C3-C4": 1.4333, "C3-C2-H": 133.415, "C4-C3-H": 127.660, "C2-C3-C4": 106.000}
PARAM_ORDER = ("O-C2", "C2-C3", "C2-H", "C3-H", "O-C2-C3", "O-C2-H", "C2-C3-H", "C2-O-C5")


def furan_geometry_re(r_oc2, r_c2c3, r_c2h, r_c3h, a_oc2c3, a_oc2h, a_c2c3h, a_c2oc5):
    """Planar C2v furan in this file's atom order (O1, C2, C3, C4, C5, H2, H3, H4, H5) from the
    eight independent parameters of Table 4 (Å, degrees), in the xy plane.

    O1 at the origin, the C2 axis along x with the ring on -x. C2 at r(O-C2) from O1, half of
    θC2-O-C5 off the -x axis, on +y. C3 from C2 by r(C2-C3) and θO-C2-C3 (of the two mirror
    choices about the C2-O1 line, the one into the ring, more negative x). H2 from C2 by r(C2-H)
    and θO-C2-H, H3 from C3 by r(C3-H) and θC2-C3-H, each on the side away from the ring
    centre. C5, C4, H5, H4 are the mirror images (y -> -y), so r(C3-C4), θC3-C2-H, θC4-C3-H and
    θC2-C3-C4 follow (the source's dependent parameters).
    """
    def rot(v, deg):
        t = np.radians(deg)
        return np.array([np.cos(t) * v[0] - np.sin(t) * v[1], np.sin(t) * v[0] + np.cos(t) * v[1]])

    def unit(v):
        return v / np.linalg.norm(v)

    def place(origin, toward, r, deg, pick):
        """Atom at distance r from origin, deg from the origin->toward direction; of the two
        mirror choices, the one pick() prefers (smallest)."""
        u = unit(toward - origin)
        cands = [origin + r * rot(u, +deg), origin + r * rot(u, -deg)]
        return min(cands, key=pick)

    def m(p):
        return np.array([p[0], -p[1]])

    half = np.radians(a_c2oc5 / 2.0)
    o1 = np.zeros(2)
    c2 = r_oc2 * np.array([-np.cos(half), np.sin(half)])
    c3 = place(c2, o1, r_c2c3, a_oc2c3, lambda p: p[0])                 # into the ring
    ring = np.mean([o1, c2, c3, m(c3), m(c2)], axis=0)
    away = lambda p: -np.linalg.norm(p - ring)                           # noqa: E731
    h2 = place(c2, o1, r_c2h, a_oc2h, away)
    h3 = place(c3, c2, r_c3h, a_c2c3h, away)
    xy = [o1, c2, c3, m(c3), m(c2), h2, h3, m(h3), m(h2)]
    return np.array([[p[0], p[1], 0.0] for p in xy])


GEOMETRY_RE = furan_geometry_re(*(FURAN_RE_SE[k][0] for k in PARAM_ORDER))
GEOMETRY_RE_INITIAL = furan_geometry_re(*(FURAN_RE_SE_INITIAL[k][0] for k in PARAM_ORDER))
GEOMETRY_RE_XREFIT = furan_geometry_re(*(FURAN_RE_SE_XREFIT[k] for k in PARAM_ORDER))
GEOMETRY_BTE = furan_geometry_re(*(FURAN_RE_BTE[k] for k in PARAM_ORDER))

# ── Ground-state constants ───────────────────────────────────────────────────
CONSTANTS_KIND = "A0, B0, C0, S reduction, III^r (SI Table S4), all 44 isotopologues"
SIGMA_LEVEL_CONSTANTS = "not stated by the source (printed parenthesised uncertainties)"
#: label, subs {atom index: mass}, (A0, B0, C0) MHz as printed, decimals as printed, the printed
#: parenthesised uncertainty converted to MHz (level not stated). The parent is first. All 44
#: are the isotopologues of the recommended (44-isotopologue) structure, in Table S4's order.
SPECIES = [
    # SI Table S4 (S reduction, III^r), p. S17: 9447.122 669 (29) | 9246.743 252 (28) | 4670.824 931 (30)
    {"label": 'Furan', "subs": {},
     "abc_mhz": (9447.122669, 9246.743252, 4670.824931), "decimals": (6, 6, 6),
     "measured_sigma_mhz": (2.9e-05, 2.8e-05, 3e-05)},
    # SI Table S4 (S reduction, III^r), p. S17: 9447.828 0 (15) | 8841.875 9 (12) | 4565.352 69 (16)
    {"label": '[18O]', "subs": {0: M_O18},
     "abc_mhz": (9447.8280, 8841.8759, 4565.35269), "decimals": (4, 4, 5),
     "measured_sigma_mhz": (0.0015, 0.0012, 0.00016)},
    # SI Table S4 (S reduction, III^r), p. S17: 9295.558 050 (81) | 9178.381 068 (81) | 4616.222 083 (70)
    {"label": '[2-13C]', "subs": {1: M_C13},
     "abc_mhz": (9295.558050, 9178.381068, 4616.222083), "decimals": (6, 6, 6),
     "measured_sigma_mhz": (8.1e-05, 8.1e-05, 7e-05)},
    # SI Table S4 (S reduction, III^r), p. S17: 9403.890 21 (11) | 9043.826 653 (95) | 4608.097 529 (72)
    {"label": '[3-13C]', "subs": {2: M_C13},
     "abc_mhz": (9403.89021, 9043.826653, 4608.097529), "decimals": (5, 6, 6),
     "measured_sigma_mhz": (0.00011, 9.5e-05, 7.2e-05)},
    # SI Table S4 (S reduction, III^r), p. S17: 9280.342 933 (77) | 8638.623 875 (62) | 4472.127 111 (52)
    {"label": '[2-2H]', "subs": {5: M_D},
     "abc_mhz": (9280.342933, 8638.623875, 4472.127111), "decimals": (6, 6, 6),
     "measured_sigma_mhz": (7.7e-05, 6.2e-05, 5.2e-05)},
    # SI Table S4 (S reduction, III^r), p. S18: 9274.729 (19) | 8468.625 (17) | 4424.839 10 (42)
    {"label": '[2-2H, 2-13C]', "subs": {1: M_C13, 5: M_D},
     "abc_mhz": (9274.729, 8468.625, 4424.83910), "decimals": (3, 3, 5),
     "measured_sigma_mhz": (0.019, 0.017, 0.00042)},
    # SI Table S4 (S reduction, III^r), p. S18: 9044.370 (24) | 8633.643 (24) | 4415.284 45 (59)
    {"label": '[2-2H, 3-13C]', "subs": {2: M_C13, 5: M_D},
     "abc_mhz": (9044.370, 8633.643, 4415.28445), "decimals": (3, 3, 5),
     "measured_sigma_mhz": (0.024, 0.024, 0.00059)},
    # SI Table S4 (S reduction, III^r), p. S18: 9242.976 (98) | 8448.151 (87) | 4412.016 15 (60)
    {"label": '[2-2H, 4-13C]', "subs": {3: M_C13, 5: M_D},
     "abc_mhz": (9242.976, 8448.151, 4412.01615), "decimals": (3, 3, 5),
     "measured_sigma_mhz": (0.098, 0.087, 0.0006)},
    # SI Table S4 (S reduction, III^r), p. S18: 9194.689 (20) | 8517.701 (19) | 4419.788 22 (53)
    {"label": '[2-2H, 5-13C]', "subs": {4: M_C13, 5: M_D},
     "abc_mhz": (9194.689, 8517.701, 4419.78822), "decimals": (3, 3, 5),
     "measured_sigma_mhz": (0.02, 0.019, 0.00053)},
    # SI Table S4 (S reduction, III^r), p. S18: 9383.707 896 (69) | 8490.523 008 (61) | 4455.482 759 (57)
    {"label": '[3-2H]', "subs": {6: M_D},
     "abc_mhz": (9383.707896, 8490.523008, 4455.482759), "decimals": (6, 6, 6),
     "measured_sigma_mhz": (6.9e-05, 6.1e-05, 5.7e-05)},
    # SI Table S4 (S reduction, III^r), p. S19: 9183.742 (23) | 8478.914 (20) | 4406.739 68 (46)
    {"label": '[3-2H, 2-13C]', "subs": {1: M_C13, 6: M_D},
     "abc_mhz": (9183.742, 8478.914, 4406.73968), "decimals": (3, 3, 5),
     "measured_sigma_mhz": (0.023, 0.02, 0.00046)},
    # SI Table S4 (S reduction, III^r), p. S19: 9382.620 (27) | 8297.390 (21) | 4401.465 10 (58)
    {"label": '[3-2H, 3-13C]', "subs": {2: M_C13, 6: M_D},
     "abc_mhz": (9382.620, 8297.390, 4401.46510), "decimals": (3, 3, 5),
     "measured_sigma_mhz": (0.027, 0.021, 0.00058)},
    # SI Table S4 (S reduction, III^r), p. S19: 9177.901 (17) | 8456.104 (15) | 4399.236 21 (45)
    {"label": '[3-2H, 4-13C]', "subs": {3: M_C13, 6: M_D},
     "abc_mhz": (9177.901, 8456.104, 4399.23621), "decimals": (3, 3, 5),
     "measured_sigma_mhz": (0.017, 0.015, 0.00045)},
    # SI Table S4 (S reduction, III^r), p. S19: 9294.813 (29) | 8374.314 (22) | 4403.407 93 (91)
    {"label": '[3-2H, 5-13C]', "subs": {4: M_C13, 6: M_D},
     "abc_mhz": (9294.813, 8374.314, 4403.40793), "decimals": (3, 3, 5),
     "measured_sigma_mhz": (0.029, 0.022, 0.00091)},
    # SI Table S4 (S reduction, III^r), p. S19: 8686.966 352 (64) | 8426.329 933 (61) | 4275.616 585 (55)
    {"label": '[2,3-2H]', "subs": {5: M_D, 6: M_D},
     "abc_mhz": (8686.966352, 8426.329933, 4275.616585), "decimals": (6, 6, 6),
     "measured_sigma_mhz": (6.4e-05, 6.1e-05, 5.5e-05)},
    # SI Table S4 (S reduction, III^r), p. S20: 8611.035 (15) | 8333.100 (14) | 4233.198 43 (35)
    {"label": '[2,3-2H, 2-13C]', "subs": {1: M_C13, 5: M_D, 6: M_D},
     "abc_mhz": (8611.035, 8333.100, 4233.19843), "decimals": (3, 3, 5),
     "measured_sigma_mhz": (0.015, 0.014, 0.00035)},
    # SI Table S4 (S reduction, III^r), p. S20: 8669.449 (10) | 8253.205 0 (96) | 4226.414 80 (30)
    {"label": '[2,3-2H, 3-13C]', "subs": {2: M_C13, 5: M_D, 6: M_D},
     "abc_mhz": (8669.449, 8253.2050, 4226.41480), "decimals": (3, 4, 5),
     "measured_sigma_mhz": (0.01, 0.0096, 0.0003)},
    # SI Table S4 (S reduction, III^r), p. S20: 8475.893 (16) | 8416.846 (17) | 4221.439 87 (35)
    {"label": '[2,3-2H, 4-13C]', "subs": {3: M_C13, 5: M_D, 6: M_D},
     "abc_mhz": (8475.893, 8416.846, 4221.43987), "decimals": (3, 3, 5),
     "measured_sigma_mhz": (0.016, 0.017, 0.00035)},
    # SI Table S4 (S reduction, III^r), p. S20: 8677.605 8 (65) | 8242.794 1 (62) | 4225.614 97 (30)
    {"label": '[2,3-2H, 5-13C]', "subs": {4: M_C13, 5: M_D, 6: M_D},
     "abc_mhz": (8677.6058, 8242.7941, 4225.61497), "decimals": (4, 4, 5),
     "measured_sigma_mhz": (0.0065, 0.0062, 0.0003)},
    # SI Table S4 (S reduction, III^r), p. S20: 9204.502 358 (65) | 7970.079 081 (52) | 4269.766 563 (46)
    {"label": '[2,4-2H]', "subs": {5: M_D, 7: M_D},
     "abc_mhz": (9204.502358, 7970.079081, 4269.766563), "decimals": (6, 6, 6),
     "measured_sigma_mhz": (6.5e-05, 5.2e-05, 4.6e-05)},
    # SI Table S4 (S reduction, III^r), p. S21: 9171.552 3 (32) | 7837.823 8 (29) | 4224.523 29 (34)
    {"label": '[2,4-2H, 2-13C]', "subs": {1: M_C13, 5: M_D, 7: M_D},
     "abc_mhz": (9171.5523, 7837.8238, 4224.52329), "decimals": (4, 4, 5),
     "measured_sigma_mhz": (0.0032, 0.0029, 0.00034)},
    # SI Table S4 (S reduction, III^r), p. S21: 8973.224 (18) | 7968.146 (15) | 4218.758 20 (38)
    {"label": '[2,4-2H, 3-13C]', "subs": {2: M_C13, 5: M_D, 7: M_D},
     "abc_mhz": (8973.224, 7968.146, 4218.75820), "decimals": (3, 3, 5),
     "measured_sigma_mhz": (0.018, 0.015, 0.00038)},
    # SI Table S4 (S reduction, III^r), p. S21: 9196.876 (18) | 7796.560 (14) | 4217.837 34 (40)
    {"label": '[2,4-2H, 4-13C]', "subs": {3: M_C13, 5: M_D, 7: M_D},
     "abc_mhz": (9196.876, 7796.560, 4217.83734), "decimals": (3, 3, 5),
     "measured_sigma_mhz": (0.018, 0.014, 0.0004)},
    # SI Table S4 (S reduction, III^r), p. S21: 9053.386 (17) | 7920.876 (14) | 4222.999 45 (40)
    {"label": '[2,4-2H, 5-13C]', "subs": {4: M_C13, 5: M_D, 7: M_D},
     "abc_mhz": (9053.386, 7920.876, 4222.99945), "decimals": (3, 3, 5),
     "measured_sigma_mhz": (0.017, 0.014, 0.0004)},
    # SI Table S4 (S reduction, III^r), p. S21: 9033.601 096 (82) | 8160.780 014 (71) | 4285.860 219 (74)
    {"label": '[2,5-2H]', "subs": {5: M_D, 8: M_D},
     "abc_mhz": (9033.601096, 8160.780014, 4285.860219), "decimals": (6, 6, 6),
     "measured_sigma_mhz": (8.2e-05, 7.1e-05, 7.4e-05)},
    # SI Table S4 (S reduction, III^r), p. S22: 9022.523 9 (32) | 8006.201 3 (31) | 4240.377 56 (32)
    {"label": '[2,5-2H, 2-13C]', "subs": {1: M_C13, 5: M_D, 8: M_D},
     "abc_mhz": (9022.5239, 8006.2013, 4240.37756), "decimals": (4, 4, 5),
     "measured_sigma_mhz": (0.0032, 0.0031, 0.00032)},
    # SI Table S4 (S reduction, III^r), p. S22: 8887.943 0 (16) | 8082.195 3 (17) | 4231.333 26 (30)
    {"label": '[2,5-2H, 3-13C]', "subs": {2: M_C13, 5: M_D, 8: M_D},
     "abc_mhz": (8887.9430, 8082.1953, 4231.33326), "decimals": (4, 4, 5),
     "measured_sigma_mhz": (0.0016, 0.0017, 0.0003)},
    # SI Table S4 (S reduction, III^r), p. S22: 8819.597 010 (75) | 8248.869 616 (69) | 4260.585 542 (58)
    {"label": '[3,4-2H]', "subs": {6: M_D, 7: M_D},
     "abc_mhz": (8819.597010, 8248.869616, 4260.585542), "decimals": (6, 6, 6),
     "measured_sigma_mhz": (7.5e-05, 6.9e-05, 5.8e-05)},
    # SI Table S4 (S reduction, III^r), p. S22: 8649.280 7 (37) | 8223.699 1 (33) | 4213.823 72 (29)
    {"label": '[3,4-2H, 2-13C]', "subs": {1: M_C13, 6: M_D, 7: M_D},
     "abc_mhz": (8649.2807, 8223.6991, 4213.82372), "decimals": (4, 4, 5),
     "measured_sigma_mhz": (0.0037, 0.0033, 0.00029)},
    # SI Table S4 (S reduction, III^r), p. S22: 8757.176 (15) | 8121.277 (14) | 4211.884 31 (33)
    {"label": '[3,4-2H, 3-13C]', "subs": {2: M_C13, 6: M_D, 7: M_D},
     "abc_mhz": (8757.176, 8121.277, 4211.88431), "decimals": (3, 3, 5),
     "measured_sigma_mhz": (0.015, 0.014, 0.00033)},
    # SI Table S4 (S reduction, III^r), p. S23: 8429.257 827 (46) | 7957.232 157 (41) | 4091.654 018 (41)
    {"label": '[2,3,4-2H]', "subs": {5: M_D, 6: M_D, 7: M_D},
     "abc_mhz": (8429.257827, 7957.232157, 4091.654018), "decimals": (6, 6, 6),
     "measured_sigma_mhz": (4.6e-05, 4.1e-05, 4.1e-05)},
    # SI Table S4 (S reduction, III^r), p. S23: 8393.786 3 (65) | 7835.020 5 (58) | 4050.843 01 (22)
    {"label": '[2,3,4-2H, 2-13C]', "subs": {1: M_C13, 5: M_D, 6: M_D, 7: M_D},
     "abc_mhz": (8393.7863, 7835.0205, 4050.84301), "decimals": (4, 4, 5),
     "measured_sigma_mhz": (0.0065, 0.0058, 0.00022)},
    # SI Table S4 (S reduction, III^r), p. S23: 8257.879 3 (94) | 7943.539 0 (92) | 4047.278 28 (22)
    {"label": '[2,3,4-2H, 3-13C]', "subs": {2: M_C13, 5: M_D, 6: M_D, 7: M_D},
     "abc_mhz": (8257.8793, 7943.5390, 4047.27828), "decimals": (4, 4, 5),
     "measured_sigma_mhz": (0.0094, 0.0092, 0.00022)},
    # SI Table S4 (S reduction, III^r), p. S23: 8429.345 (13) | 7781.203 (12) | 4044.612 22 (27)
    {"label": '[2,3,4-2H, 4-13C]', "subs": {3: M_C13, 5: M_D, 6: M_D, 7: M_D},
     "abc_mhz": (8429.345, 7781.203, 4044.61222), "decimals": (3, 3, 5),
     "measured_sigma_mhz": (0.013, 0.012, 0.00027)},
    # SI Table S4 (S reduction, III^r), p. S23: 8280.610 (12) | 7920.486 (12) | 4046.724 85 (22)
    {"label": '[2,3,4-2H, 5-13C]', "subs": {4: M_C13, 5: M_D, 6: M_D, 7: M_D},
     "abc_mhz": (8280.610, 7920.486, 4046.72485), "decimals": (3, 3, 5),
     "measured_sigma_mhz": (0.012, 0.012, 0.00022)},
    # SI Table S4 (S reduction, III^r), p. S24: 8679.375 824 (47) | 7779.606 811 (39) | 4100.930 682 (40)
    {"label": '[2,3,5-2H]', "subs": {5: M_D, 6: M_D, 8: M_D},
     "abc_mhz": (8679.375824, 7779.606811, 4100.930682), "decimals": (6, 6, 6),
     "measured_sigma_mhz": (4.7e-05, 3.9e-05, 4e-05)},
    # SI Table S4 (S reduction, III^r), p. S24: 8608.269 8 (49) | 7689.884 2 (44) | 4060.101 03 (26)
    {"label": '[2,3,5-2H, 2-13C]', "subs": {1: M_C13, 5: M_D, 6: M_D, 8: M_D},
     "abc_mhz": (8608.2698, 7689.8842, 4060.10103), "decimals": (4, 4, 5),
     "measured_sigma_mhz": (0.0049, 0.0044, 0.00026)},
    # SI Table S4 (S reduction, III^r), p. S24: 8633.561 (12) | 7646.631 (11) | 4053.593 64 (22)
    {"label": '[2,3,5-2H, 3-13C]', "subs": {2: M_C13, 5: M_D, 6: M_D, 8: M_D},
     "abc_mhz": (8633.561, 7646.631, 4053.59364), "decimals": (3, 3, 5),
     "measured_sigma_mhz": (0.012, 0.011, 0.00022)},
    # SI Table S4 (S reduction, III^r), p. S24: 8474.081 1 (48) | 7769.500 0 (40) | 4051.753 44 (21)
    {"label": '[2,3,5-2H, 4-13C]', "subs": {3: M_C13, 5: M_D, 6: M_D, 8: M_D},
     "abc_mhz": (8474.0811, 7769.5000, 4051.75344), "decimals": (4, 4, 5),
     "measured_sigma_mhz": (0.0048, 0.004, 0.00021)},
    # SI Table S4 (S reduction, III^r), p. S24: 8676.306 9 (28) | 7626.676 4 (26) | 4057.352 79 (24)
    {"label": '[2,3,5-2H, 5-13C]', "subs": {4: M_C13, 5: M_D, 6: M_D, 8: M_D},
     "abc_mhz": (8676.3069, 7626.6764, 4057.35279), "decimals": (4, 4, 5),
     "measured_sigma_mhz": (0.0028, 0.0026, 0.00024)},
    # SI Table S4 (S reduction, III^r), p. S25: 8056.504 961 (28) | 7688.057 555 (26) | 3932.587 224 (29)
    {"label": '[2,3,4,5-2H]', "subs": {5: M_D, 6: M_D, 7: M_D, 8: M_D},
     "abc_mhz": (8056.504961, 7688.057555, 3932.587224), "decimals": (6, 6, 6),
     "measured_sigma_mhz": (2.8e-05, 2.6e-05, 2.9e-05)},
    # SI Table S4 (S reduction, III^r), p. S25: 7731.764 6 (13) | 7688.611 3 (17) | 3853.694 60 (20)
    {"label": '[2,3,4,5-2H, 18O]', "subs": {0: M_O18, 5: M_D, 6: M_D, 7: M_D, 8: M_D},
     "abc_mhz": (7731.7646, 7688.6113, 3853.69460), "decimals": (4, 4, 5),
     "measured_sigma_mhz": (0.0013, 0.0017, 0.0002)},
    # SI Table S4 (S reduction, III^r), p. S25: 8046.052 67 (12) | 7548.377 56 (12) | 3893.257 013 (94)
    {"label": '[2,3,4,5-2H, 2-13C]', "subs": {1: M_C13, 5: M_D, 6: M_D, 7: M_D, 8: M_D},
     "abc_mhz": (8046.05267, 7548.37756, 3893.257013), "decimals": (5, 5, 6),
     "measured_sigma_mhz": (0.00012, 0.00012, 9.4e-05)},
    # SI Table S4 (S reduction, III^r), p. S25: 7962.541 15 (13) | 7609.734 17 (13) | 3889.689 563 (92)
    {"label": '[2,3,4,5-2H, 3-13C]', "subs": {2: M_C13, 5: M_D, 6: M_D, 7: M_D, 8: M_D},
     "abc_mhz": (7962.54115, 7609.73417, 3889.689563), "decimals": (5, 5, 6),
     "measured_sigma_mhz": (0.00013, 0.00013, 9.2e-05)},
]
#: Species kept as printed but not scored: none. The recommended structure used all three
#: constants of all 44 species (main text: "No rotational constants were excluded from the
#: new structure determination"; all 44 observed isotopologues have weight 1 in
#: furan_reSE_final.out, whose 10 weight-0 slots are unobserved placeholders).
NOT_SCORED = ()

# ── Entry, in the shape of dev/monofluoro_references.py ──────────────────────
ENTRY = {
    "key": "furan",
    "name": "Furan",
    "formula": "c-C4H4O",
    "elems": ELEMS,
    "geometry": GEOMETRY_RE,
    "masses": np.array(PARENT_MASSES),
    "species": [{"label": s["label"], "subs": dict(s["subs"]), "abc_mhz": s["abc_mhz"],
                 "decimals": s["decimals"], "measured_sigma_mhz": s["measured_sigma_mhz"]}
                for s in SPECIES if s["label"] not in NOT_SCORED],
    "structure_source": FURAN_RE_SE_SOURCE,
    "structure_type": "r_e",
    "geometry_re_source": FURAN_RE_SE_SOURCE,
    # Largest bond uncertainty as the source prints it (2σ): 0.3 mA on RC3-C4, a dependent
    # parameter; the largest INDEPENDENT bond figure is 0.2 mA (RO-C2, RC2-C3). Halved to 1σ:
    # 0.15 / 0.1 mA (the unrounded 1σ: at most 0.107 mA on the independent bonds, C2-C3,
    # furan_reSE_final.out; 0.143 mA on C3-C4, furan_reSE_alt_final.out 2 x R3), inside
    # RE_REFERENCE_MAX_UNCERTAINTY_MA = 0.5 either way.
    "geometry_re_uncertainty_ma": 0.3,
    "constants_source": ("Mehalko et al., J. Phys. Chem. A 130, 7783 (2026), SI Table S4: A0, "
                         "B0, C0, S reduction, III^r, the 44 isotopologues of its recommended "
                         "structure; uncertainty level not stated"),
    "bonds": {
        "O-C2": [(0, 1), (0, 4)],
        "C2-C3": [(1, 2), (4, 3)],
        "C3-C4": [(2, 3)],
        "C2-H": [(1, 5), (4, 8)],
        "C3-H": [(2, 6), (3, 7)],
    },
    # The four independent angles. The dependent ones, if wanted, are
    # "C3-C2-H": [(2, 1, 5), (3, 4, 8)], "C4-C3-H": [(3, 2, 6), (2, 3, 7)] and
    # "C2-C3-C4": [(1, 2, 3), (4, 3, 2)] (built: 133.412, 127.656, 105.992 deg).
    "angles": {
        "C2-O-C5": [(1, 0, 4)],
        "O-C2-C3": [(0, 1, 2), (0, 4, 3)],
        "O-C2-H": [(0, 1, 5), (0, 4, 8)],
        "C2-C3-H": [(1, 2, 6), (4, 3, 7)],
    },
    "alt_geometry_re": GEOMETRY_RE_INITIAL,
    "alt_geometry_re_source": ("the same paper's Table 4 'reSE(initial)' column (44 "
                               "isotopologues, A and B of four left out, corrections at the "
                               "CCSD(T)/cc-pCVTZ geometry), 2-sigma"),
    "computed_geometry_re_bte": GEOMETRY_BTE,
}
