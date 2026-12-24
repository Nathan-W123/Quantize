"""Validation-molecule entry: cyclopropanone, c-C3H4O (C2v, nonplanar, 8 atoms). Standalone; needs only numpy.

The held-out set's first strained carbonyl: a C=O on a three-membered ring, the long C2-C3 ring
bond (1.571 A) and sp3-like C-H bonds out of the ring plane. Every number below is transcribed
from a downloaded source; cyclopropanone.numbers.json (same folder) gives each one with its
table, row, column and the exact text line. The rows were read off the text by a parser (each
row's printed tokens are quoted above it) and checked against independent copies: the JATS XML
of the paper, the SI's own fit outputs (PIFORM-formatted SPFIT results) and the SI's structure
fit output (CFOUR xrefit), which carry the same numbers.

Source (structure AND constants)
--------------------------------
Styers, Esselman, Wood, Changala, Jones, McCarthy, Stanton, Woods & McMahon, "Cyclopropanone:
Preparation, Rotational Spectroscopy, and Semi-Experimental Equilibrium (reSE) Structure",
J. Am. Chem. Soc. 148, 14072-14085 (2026), doi 10.1021/jacs.5c23052, CC-BY, PMC13067281.
Publisher PDF https://pmc-oa-opendata.s3.amazonaws.com/PMC13067281.1/PMC13067281.1.pdf, SI PDF
.../ja5c23052_si_001.pdf, SI zip .../ja5c23052_si_002.zip, Europe PMC JATS XML.

Structure (primary, r_e^SE): Table 3, column "reSE current work" (10 isotopologues, "30 moments
    of inertia", CCSD(T)/cc-pCVTZ vibration-rotation and electron-mass corrections). Uncertainties
    are 2σ as printed (Table 3 footnote a: "Values in parentheses represent 2σ experimental
    uncertainties"; Fig. 7 caption: "2σ statistical uncertainties in parentheses"). Confirmed: the
    SI's xrefit output prints 1σ "Stat. Uncert." that are exactly half of Table 3's figures (e.g.
    R1 = r(C1-O) 1.1962984535 +- 0.0001746560 -> 1.196 30 (35)). The text: "six independent
    structural parameters". They are r(C1-O), r(C1-C2), r(C2-H), θC2-C1-O, θC1-C2-H and the
    dihedral θH-C2-C1-O: the six varied in the xrefit Z-matrix (R1 R2 A1 R3 A2 D1), the six of SI
    Table S1, and the six values NOT italicised in Fig. 7 (Fig. 7: "Italicized value indicates
    that the parameter was determined in an alternate Z-matrix or by mathematical relationships").
    Dependent (italic in Fig. 7 or not in the Z-matrix): r(C2-C3), θC1-C2-C3, θC2-C1-C3,
    θC3-C2-H, θH-C2-H. The builder takes the six independent values; the dependent ones are kept
    for the check.
Structure (comparison): the same table's "reSE recommended" column (bonds rounded to 1e-4 A,
    angles to 1e-3 deg, because "the accuracy of any reSE bond distance measurement (involving H)
    is limited to the fourth decimal place"), kept and built as alt_geometry_re; and the computed
    "CCSD(T) BTE" column (no uncertainty, NOT a reference). The r_s column (Pochan et al., 4
    isotopologues) and the CCSD(T)/cc-pCV6Z column are not kept.
Ground-state constants: SI Table S2 + "Table S2 cont.", "Spectroscopic Constants of
    Cyclopropanone Isotopologues (S reduction, I^r representation)": A0, B0, C0 for all ten
    isotopologues with parenthesised uncertainties, exactly as printed; S reduction as for the
    other entries. The paper's main-text Table 1 (A reduction) is kept as SPECIES_TABLE1_A, not
    scored. The structure fit itself used the determinable constants B0'' averaged over the A and
    S reductions (SI Table S5, kept as DETERMINABLE_AVG_TABLE_S5; the xrefit input lists the same
    numbers); the S-reduced A0, B0, C0 differ from them by -7 to +2 kHz (A; +60 kHz for [1-13C],
    whose A- and S-reduced A0 differ by 0.105 MHz), 15-21 kHz (B) and 17-23 kHz (C), far below
    the engine's model error. Uncertainty level: see SIGMA_LEVEL_CONSTANTS and Doubts.

Atom order (the paper's numbering: C1 = carbonyl carbon, C2 and C3 = the CH2 carbons):
    0 C1, 1 C2, 2 C3, 3 O, 4 H2a, 5 H2b (on C2), 6 H3a, 7 H3b (on C3). The heavy atoms lie in
    the xy plane; "a" hydrogens are on the +z side of that plane, "b" on the -z side. So H2a/H3a
    (and H2b/H3b) are the cis vicinal pairs, H2a/H3b the trans ones (Table 2 footnote: "'HCCH,
    cis' refers to vicinal hydrogen atoms on the same side of the heavy-atom plane"). The four H
    are equivalent in C2v, as are C2 and C3.
    [1-13C] -> C1; [2-13C] -> C2; [18O] -> O; [2-2H] -> H2a; [2,2-2H] -> H2a, H2b (one carbon);
    trans-[2,3-2H] -> H2a, H3b; cis-[2,3-2H] -> H2a, H3a; [2,2,3-2H] -> H2a, H2b, H3a;
    [2,2,3,3-2H] -> all four.

Doubts (each settled from the numbers or the source files, not assumed)
    * Dependent parameters: Table 3's footnote c says "Values in italics are dependent
      parameters", but no value in Table 3 is set in italics (checked in the PDF's fonts: every
      current-work value is ArnoPro-Regular), and the XML has none either. The dependent set
      above is taken from Fig. 7's italics, SI Table S1 and the xrefit Z-matrix, which agree.
    * Constants' uncertainty level. Table 1 (A reduction) footnote a: "Values in parentheses
      represent 2σ experimental uncertainties." Table S2 (S reduction, used here) states no
      level. The SI's fit outputs (ISOMASS##_{A,S}_I.res, "SPFIT output reformatted with PIFORM")
      print exactly these numbers, every A0, B0, C0 of Table 1 and Table S2 to the last digit, as
      "PARAMETERS IN FIT WITH STANDARD ERRORS ... (values rounded and degrees of freedom,
      Ndegf=Nlines-Nconst, statistics)", i.e. the fits' standard errors, NOT doubled (whereas the
      structure's xrefit 1σ IS doubled into Table 3). So the "2σ" label of Table 1 is not borne
      out by the authors' own fit files. The independent re-read (T-160) showed, for all 60
      Table 1 and Table S2 figures, printed = a-priori error x weighted rms x sqrt(N/(N-p)) to
      the printed rounding (parent A0 0.0045 x 0.668 -> (30)), a 1-sigma standard error, and
      SI p. S4 treats them as 1x ("well within two times the statistical uncertainties"). They
      are read as 1-sigma, and stored as printed.
    * cis/trans: the labels follow Table 2's definition (same / opposite side of the heavy-atom
      plane), and the xrefit input agrees: its trans species (iso007, constants 16808.415 ...) puts
      D on two H that are 3.14362 A apart, its cis species (iso008, 16887.0019 ...) on two H
      2.55790 A apart (as the fit output prints them; its distance printouts disagree with each
      other at 1e-4 A, and this geometry gives 3.14343 / 2.55759); vicinal H on the same side
      are the closer pair. The rigid constants at
      GEOMETRY_RE say the same (cyclopropanone.numbers.json, checks): the observed cis - trans
      differences in A0, B0, C0 (+78.59, -21.64, +11.97 MHz) match the rigid ones for this
      mapping (+77.96, -21.39, +11.95 MHz), and the swapped mapping reverses every sign. Against
      the authors' semi-experimental Be (xrefit "Empirical rotational Constants (Be Values)") each
      D species is within about 0.2 MHz (every component; 0.202 at most) of the rigid constants of its assigned
      placement, and every other placement is off by 78-194 MHz in A (21-48 in B, 11-23 in C).
      The builder, fed the xrefit's unrounded parameters and mass vectors, reproduces its "Values
      calculated from refined structure" for all 13 mass sets to <= 0.0026 MHz, cis and trans
      included. NB a cis/trans swap would still pass a 1.5 % rigid-offset test (cis constants on
      the trans placement: -0.63/-0.60/-0.39 %); only the pattern across species shows it.
    * Two thin fits. [18O]: 5 transitions (Table S2 "Nlines"), A0, B0, C0 and DJ fitted, DJK, DK,
      d1, d2 and the sextics fixed at CCSD(T)/cc-pCVTZ values; [1-13C]: 30 transitions, DK and the
      sextics fixed. Their A0 uncertainties are 0.079 and 0.19 MHz; the other eight are below 0.01
      MHz. [1-13C]'s S- and A-reduced A0 (20152.55, 20152.655) differ by -0.105 MHz, against
      +0.001 to +0.020 MHz for the other nine: its A0 is poorly determined. All ten are in the
      r_e^SE fit (xrefit weights 1 for iso001-iso010; iso011-iso013 carry placeholder constants
      with weight 0), so all ten are scored.
    * Table S5 labels the oxygen species "[1-18O]" where Tables 1, 4 and S2 print "[18O]"; there
      is one oxygen, and the xrefit mass vector puts 18O on it.
    * Theory vs experiment, in the paper's words: "None of the BTE values for the two bond angles
      and the dihedral angle falls within the 2σ statistical uncertainty of the corresponding reSE
      parameter"; RC1-O and RC1-C2 do; RC2-H does not (Table 3 obs.-calc., r_e^SE - BTE: +0.04,
      -0.25, -0.27, +0.34 mA on C1-O, C1-C2, C2-H, C2-C3; +0.045 deg on the dihedral). It suggests
      that the applied corrections "could introduce systematic errors in the structural parameters
      that would not be reflected in their 2σ statistical uncertainties", with "a strong candidate"
      the "omission of higher-order vibration-rotation interaction terms". The 0.041 mA (2σ) on
      r(C2-H) is a statistical figure only: "the accuracy of any reSE bond distance measurement
      (involving H) is limited to the fourth decimal place (i.e., 0.0001 Å)" (hence the rounded
      recommended column).
    * The BTE column's dependent values are not those of the structure its six independent BTE
      values define: GEOMETRY_BTE gives r(C2-C3) 1.570559 against the printed 1.57073 (-0.17 mA)
      and C3-C2-H 117.1862 against 117.183 deg (SI Table S1 lists BTE corrections for the six
      independent parameters only). The r_e^SE columns agree with themselves to rounding. The
      BTE is a comparison, not a reference, so nothing scored depends on it.
    * M_O18 below is the monofluoro module's value 17.9991610 (the xrefit fit used 17.9991603;
      NIST now gives 17.99915961286): a 1.4e-6 u difference, no effect at this precision.
"""

import numpy as np

# ── Masses (u) ───────────────────────────────────────────────────────────────
# Copied from dev/monofluoro_references.py (module constants):
M_H, M_D = 1.00782503207, 2.01410177812
M_C12, M_C13 = 12.0, 13.00335483507
M_O16, M_O18 = 15.9949146196, 17.9991610

ELEMS = ["C", "C", "C", "O", "H", "H", "H", "H"]
ATOM_LABELS = ["C1", "C2", "C3", "O", "H2a (on C2, +z)", "H2b (on C2, -z)", "H3a (on C3, +z)",
               "H3b (on C3, -z)"]
PARENT_MASSES = [M_C12, M_C12, M_C12, M_O16, M_H, M_H, M_H, M_H]

# ── Equilibrium structures (Table 3) ─────────────────────────────────────────
#: "reSE current work" (10 isotopologues): (value, uncertainty AS PRINTED, 2σ). Å / deg.
#: The six INDEPENDENT parameters (the xrefit Z-matrix; upright in Fig. 7).
CYCLOPROPANONE_RE_SE = {
    "C1-O": (1.19630, 0.00035),       # RC1−O        1.196 30 (35)
    "C1-C2": (1.46566, 0.00027),      # RC1−C2       1.465 66 (27)
    "C2-H": (1.080539, 0.000041),     # RC2−H        1.080 539 (41)
    "C2-C1-O": (147.5910, 0.0068),    # θC2−C1−O   147.5910 (68)
    "C1-C2-H": (118.5637, 0.0059),    # θC1−C2−H   118.5637 (59)
    "H-C2-C1-O": (74.3331, 0.0085),   # θH−C2−C1−O  74.3331 (85)   dihedral
}
#: Same column, dependent (italic in Fig. 7, or not in the Z-matrix), 2σ as printed.
CYCLOPROPANONE_RE_SE_DEPENDENT = {
    "C2-C3": (1.571070, 0.000044),    # RC2−C3       1.571070 (44)
    "C1-C2-C3": (57.5910, 0.0068),    # θC1−C2−C3   57.5910 (68)
    "C2-C1-C3": (64.818, 0.014),      # θC2−C1−C3   64.818 (14)
    "C3-C2-H": (117.1612, 0.0042),    # θC3−C2−H   117.1612 (42)
    "H-C2-H": (115.484, 0.018),       # θH−C2−H    115.484 (18)
}
CYCLOPROPANONE_RE_SE_SIGMA_LEVEL = "2sigma"   # as the source states it: Table 3 fn. a, Fig. 7
#: The same, halved to 1σ (arithmetic on the printed 2σ, nothing else).
CYCLOPROPANONE_RE_SE_1SIGMA = {k: (v, u / 2.0) for k, (v, u) in CYCLOPROPANONE_RE_SE.items()}
CYCLOPROPANONE_RE_SE_SOURCE = (
    "r_e^SE, Styers, Esselman, Wood, Changala, Jones, McCarthy, Stanton, Woods & McMahon, J. Am. "
    "Chem. Soc. 148, 14072 (2026), doi 10.1021/jacs.5c23052, Table 3 'reSE current work' (10 "
    "isotopologues): r(C1-O) = 1.19630(35), r(C1-C2) = 1.46566(27), r(C2-H) = 1.080539(41) A, "
    "C2-C1-O = 147.5910(68), C1-C2-H = 118.5637(59), dihedral H-C2-C1-O = 74.3331(85) deg; "
    "dependent r(C2-C3) = 1.571070(44) A, H-C2-H = 115.484(18) deg; 2-sigma")
#: Table 3 "reSE recommended" (rounded by the authors; bold), 2σ as printed.
CYCLOPROPANONE_RE_SE_RECOMMENDED = {
    "C1-O": (1.1963, 0.0003), "C1-C2": (1.4657, 0.0003), "C2-H": (1.0805, 0.0001),
    "C2-C1-O": (147.591, 0.007), "C1-C2-H": (118.564, 0.006), "H-C2-C1-O": (74.333, 0.008),
}
CYCLOPROPANONE_RE_SE_RECOMMENDED_DEPENDENT = {
    "C2-C3": (1.5711, 0.0001), "C1-C2-C3": (57.591, 0.007), "C2-C1-C3": (64.818, 0.014),
    "C3-C2-H": (117.161, 0.004), "H-C2-H": (115.484, 0.018),
}
#: Table 3 "CCSD(T) BTE value" column: COMPUTED best theoretical estimate r_e, no uncertainty.
#: Kept only to show the r_e^SE - r_e gap; NOT a reference.
CYCLOPROPANONE_RE_BTE = {
    "C1-O": 1.19626, "C1-C2": 1.46591, "C2-H": 1.08081, "C2-C1-O": 147.609, "C1-C2-H": 118.550,
    "H-C2-C1-O": 74.288,
}
CYCLOPROPANONE_RE_BTE_DEPENDENT = {
    "C2-C3": 1.57073, "C1-C2-C3": 57.609, "C2-C1-C3": 64.781, "C3-C2-H": 117.183,
    "H-C2-H": 115.468,
}
PARAM_ORDER = ("C1-O", "C1-C2", "C2-H", "C2-C1-O", "C1-C2-H", "H-C2-C1-O")


def cyclopropanone_geometry_re(r_c1o, r_c1c2, r_c2h, a_c2c1o, a_c1c2h, d_hc2c1o):
    """C2v cyclopropanone in this file's atom order (C1, C2, C3, O, H2a, H2b, H3a, H3b) from the
    six independent parameters of Table 3 (Å, degrees), the xrefit Z-matrix's own set.

    Heavy atoms in the xy plane (the ring plane, a mirror plane): C1 at the origin, O on +y,
    C2 at r(C1-C2) and C2-C1-O from the C1->O direction on -x, C3 its mirror image on +x (so
    C2-C1-C3 = 360 - 2 C2-C1-O, and r(C2-C3) follows). Each H on C2 is placed as a Z-matrix
    atom: r(C2-H), angle C1-C2-H, dihedral O-C1-C2-H = +-d (the printed θH-C2-C1-O is the same
    dihedral read the other way); of the two, H2a is the one on +z. The C3 hydrogens are the
    C2 ones mirrored through x = 0 (the second mirror plane), so H3a is on +z with H2a (cis).
    C2-C3, C1-C2-C3, C2-C1-C3, C3-C2-H and H-C2-H follow.
    """
    t = np.radians(a_c2c1o)
    c1 = np.zeros(3)
    o = np.array([0.0, r_c1o, 0.0])
    c2 = r_c1c2 * np.array([-np.sin(t), np.cos(t), 0.0])
    mirror_x = np.array([-1.0, 1.0, 1.0])
    c3 = c2 * mirror_x

    def zmat(a, b, c, r, ang, dih):
        """Atom d with |c-d| = r, angle b-c-d = ang and dihedral a-b-c-d = dih (deg)."""
        bc = (c - b) / np.linalg.norm(c - b)
        n = np.cross(b - a, bc)
        n /= np.linalg.norm(n)
        m = np.cross(n, bc)
        th, ph = np.radians(ang), np.radians(dih)
        return c + r * (-np.cos(th) * bc
                        + np.sin(th) * (np.cos(ph) * m + np.sin(ph) * n))

    h_pm = [zmat(o, c1, c2, r_c2h, a_c1c2h, s * d_hc2c1o) for s in (+1.0, -1.0)]
    h2a, h2b = sorted(h_pm, key=lambda p: -p[2])          # +z first
    return np.array([c1, c2, c3, o, h2a, h2b, h2a * mirror_x, h2b * mirror_x])


GEOMETRY_RE = cyclopropanone_geometry_re(*(CYCLOPROPANONE_RE_SE[k][0] for k in PARAM_ORDER))
GEOMETRY_RE_RECOMMENDED = cyclopropanone_geometry_re(
    *(CYCLOPROPANONE_RE_SE_RECOMMENDED[k][0] for k in PARAM_ORDER))
GEOMETRY_BTE = cyclopropanone_geometry_re(*(CYCLOPROPANONE_RE_BTE[k] for k in PARAM_ORDER))

# ── Ground-state constants ───────────────────────────────────────────────────
CONSTANTS_KIND = "A0, B0, C0, S reduction, I^r (SI Table S2 and Table S2 cont.)"
SIGMA_LEVEL_CONSTANTS = (
    "not stated for Table S2; the main-text Table 1 (A reduction, same fits) says 'Values in "
    "parentheses represent 2σ experimental uncertainties', but the SI's PIFORM fit outputs print "
    "these same figures as the fits' standard errors (not doubled), and the re-read (T-160) "
    "reproduced all 60 as 1-sigma standard errors: read as 1-sigma, stored as printed")
#: label, subs {atom index: mass}, (A0, B0, C0) MHz as printed, decimals as printed, the printed
#: parenthesised uncertainty converted to MHz (level: SIGMA_LEVEL_CONSTANTS). The parent is first;
#: then the order of Table S2. All ten are the isotopologues of the r_e^SE structure.
SPECIES = [
    # SI Table S2 (S reduction) 'normal isotopologue': 20153.3672(30) | 7466.60986(14) | 5871.88315(12)
    {"label": 'Cyclopropanone', "subs": {},
     "abc_mhz": (20153.3672, 7466.60986, 5871.88315), "decimals": (4, 5, 5),
     "measured_sigma_mhz": (0.003, 0.00014, 0.00012)},
    # SI Table S2 (S reduction) '[1-13C]': 20152.55(19) | 7457.51865(83) | 5866.2871(10)
    {"label": '[1-13C]', "subs": {0: M_C13},
     "abc_mhz": (20152.55, 7457.51865, 5866.2871), "decimals": (2, 5, 4),
     "measured_sigma_mhz": (0.19, 0.00083, 0.001)},
    # SI Table S2 (S reduction) '[2-13C]': 19682.2192(84) | 7370.71287(47) | 5772.38481(39)
    {"label": '[2-13C]', "subs": {1: M_C13},
     "abc_mhz": (19682.2192, 7370.71287, 5772.38481), "decimals": (4, 5, 5),
     "measured_sigma_mhz": (0.0084, 0.00047, 0.00039)},
    # SI Table S2 (S reduction) '[18O]': 20153.322(79) | 7017.37636(32) | 5590.32576(32)
    {"label": '[18O]', "subs": {3: M_O18},
     "abc_mhz": (20153.322, 7017.37636, 5590.32576), "decimals": (3, 5, 5),
     "measured_sigma_mhz": (0.079, 0.00032, 0.00032)},
    # SI Table S2 (S reduction) '[2-2H]': 18412.8593(36) | 7216.19663(24) | 5659.31199(21)
    {"label": '[2-2H]', "subs": {4: M_D},
     "abc_mhz": (18412.8593, 7216.19663, 5659.31199), "decimals": (4, 5, 5),
     "measured_sigma_mhz": (0.0036, 0.00024, 0.00021)},
    # SI Table S2 (S reduction) '[2,2-2H]': 17000.0102(64) | 6960.84572(32) | 5478.09498(27)
    # both D on C2 (geminal)
    {"label": '[2,2-2H]', "subs": {4: M_D, 5: M_D},
     "abc_mhz": (17000.0102, 6960.84572, 5478.09498), "decimals": (4, 5, 5),
     "measured_sigma_mhz": (0.0064, 0.00032, 0.00027)},
    # SI Table S2 (S reduction) 'trans-[2,3-2H]': 16808.4184(41) | 7009.92870(33) | 5455.11859(28)
    # D on C2 (+z) and C3 (-z): opposite sides of the ring plane
    {"label": 'trans-[2,3-2H]', "subs": {4: M_D, 7: M_D},
     "abc_mhz": (16808.4184, 7009.9287, 5455.11859), "decimals": (4, 5, 5),
     "measured_sigma_mhz": (0.0041, 0.00033, 0.00028)},
    # SI Table S2 (S reduction) 'cis-[2,3-2H]': 16887.0044(40) | 6988.28844(34) | 5467.09068(27)
    # D on C2 and C3 on the same (+z) side of the ring plane
    {"label": 'cis-[2,3-2H]', "subs": {4: M_D, 6: M_D},
     "abc_mhz": (16887.0044, 6988.28844, 5467.09068), "decimals": (4, 5, 5),
     "measured_sigma_mhz": (0.004, 0.00034, 0.00027)},
    # SI Table S2 (S reduction) '[2,2,3-2H]': 15575.7580(32) | 6773.40355(29) | 5291.66784(43)
    {"label": '[2,2,3-2H]', "subs": {4: M_D, 5: M_D, 6: M_D},
     "abc_mhz": (15575.758, 6773.40355, 5291.66784), "decimals": (4, 5, 5),
     "measured_sigma_mhz": (0.0032, 0.00029, 0.00043)},
    # SI Table S2 (S reduction) '[2,2,3,3-2H]': 14415.9449(47) | 6574.49867(29) | 5132.23726(26)
    {"label": '[2,2,3,3-2H]', "subs": {4: M_D, 5: M_D, 6: M_D, 7: M_D},
     "abc_mhz": (14415.9449, 6574.49867, 5132.23726), "decimals": (4, 5, 5),
     "measured_sigma_mhz": (0.0047, 0.00029, 0.00026)},
]
#: Every species is in the r_e^SE fit, so none is left out of the score.
NOT_SCORED = ()

#: Main-text Table 1 (A reduction, I^r), the same ten fits: provenance and comparison only, NOT
#: scored. Same layout as SPECIES; footnote a calls the parenthesised figures 2σ (see Doubts).
SPECIES_TABLE1_A = [
    # Table 1 (A reduction) 'normal isotopologue', column 'Current Work':
    #   20153.365 8 (30) | 7466.628 73 (14) | 5871.865 29 (12)
    {"label": 'Cyclopropanone', "subs": {},
     "abc_mhz": (20153.3658, 7466.62873, 5871.86529), "decimals": (4, 5, 5),
     "measured_sigma_mhz": (0.003, 0.00014, 0.00012)},
    # Table 1 (A reduction) '[1-13C]': 20152.655 (76) | 7457.536 42 (71) | 5866.269 76 (65)
    {"label": '[1-13C]', "subs": {0: M_C13},
     "abc_mhz": (20152.655, 7457.53642, 5866.26976), "decimals": (3, 5, 5),
     "measured_sigma_mhz": (0.076, 0.00071, 0.00065)},
    # Table 1 (A reduction) '[2-13C]': 19682.209 5 (84) | 7370.731 17 (47) | 5772.367 49 (39)
    {"label": '[2-13C]', "subs": {1: M_C13},
     "abc_mhz": (19682.2095, 7370.73117, 5772.36749), "decimals": (4, 5, 5),
     "measured_sigma_mhz": (0.0084, 0.00047, 0.00039)},
    # Table 1 (A reduction) '[18O]': 20153.302 (79) | 7017.393 17 (32) | 5590.309 77 (32)
    {"label": '[18O]', "subs": {3: M_O18},
     "abc_mhz": (20153.302, 7017.39317, 5590.30977), "decimals": (3, 5, 5),
     "measured_sigma_mhz": (0.079, 0.00032, 0.00032)},
    # Table 1 (A reduction) '[2-2H]': 18412.848 2 (37) | 7216.211 81 (23) | 5659.297 39 (21)
    {"label": '[2-2H]', "subs": {4: M_D},
     "abc_mhz": (18412.8482, 7216.21181, 5659.29739), "decimals": (4, 5, 5),
     "measured_sigma_mhz": (0.0037, 0.00023, 0.00021)},
    # Table 1 (A reduction) '[2,2-2H]': 17000.008 2 (64) | 6960.856 95 (31) | 5478.084 46 (27)
    {"label": '[2,2-2H]', "subs": {4: M_D, 5: M_D},
     "abc_mhz": (17000.0082, 6960.85695, 5478.08446), "decimals": (4, 5, 5),
     "measured_sigma_mhz": (0.0064, 0.00031, 0.00027)},
    # Table 1 (A reduction) 'trans-[2,3-2H]': 16808.405 6 (41) | 7009.942 62 (33) | 5455.105 42 (28)
    {"label": 'trans-[2,3-2H]', "subs": {4: M_D, 7: M_D},
     "abc_mhz": (16808.4056, 7009.94262, 5455.10542), "decimals": (4, 5, 5),
     "measured_sigma_mhz": (0.0041, 0.00033, 0.00028)},
    # Table 1 (A reduction) 'cis-[2,3-2H]': 16886.993 7 (41) | 6988.301 08 (34) | 5467.078 71 (27)
    {"label": 'cis-[2,3-2H]', "subs": {4: M_D, 6: M_D},
     "abc_mhz": (16886.9937, 6988.30108, 5467.07871), "decimals": (4, 5, 5),
     "measured_sigma_mhz": (0.0041, 0.00034, 0.00027)},
    # Table 1 (A reduction) '[2,2,3-2H]': 15575.747 3 (32) | 6773.413 65 (29) | 5291.658 57 (43)
    {"label": '[2,2,3-2H]', "subs": {4: M_D, 5: M_D, 6: M_D},
     "abc_mhz": (15575.7473, 6773.41365, 5291.65857), "decimals": (4, 5, 5),
     "measured_sigma_mhz": (0.0032, 0.00029, 0.00043)},
    # Table 1 (A reduction) '[2,2,3,3-2H]': 14415.943 4 (47) | 6574.506 83 (29) | 5132.229 75 (26)
    {"label": '[2,2,3,3-2H]', "subs": {4: M_D, 5: M_D, 6: M_D, 7: M_D},
     "abc_mhz": (14415.9434, 6574.50683, 5132.22975), "decimals": (4, 5, 5),
     "measured_sigma_mhz": (0.0047, 0.00029, 0.00026)},
]

#: SI Table S5 "A''(Avg)", "B''(Avg)", "C''(Avg)" (MHz, as printed, no uncertainties): the
#: determinable constants, averaged over the A and S reductions, that the r_e^SE fit used (the
#: xrefit input lists the same values). Provenance only, NOT scored.
DETERMINABLE_AVG_TABLE_S5 = {
    'Cyclopropanone': (20153.369584, 7466.630431, 5871.905515),
    '[1-13C]': (20152.61, 7457.53980, 5866.30978),
    '[2-13C]': (19682.2173, 7370.73264, 5772.40650),
    '[18O]': (20153.315, 7017.3949311, 5590.34574333),      # Table S5 header: '[1-18O]'
    '[2-2H]': (18412.8567, 7216.21538, 5659.33279),
    '[2,2-2H]': (17000.0120, 6960.862796, 5478.113666),
    'trans-[2,3-2H]': (16808.415, 7009.94700, 5455.13883),
    'cis-[2,3-2H]': (16887.0019, 6988.30573, 5467.10984),
    '[2,2,3-2H]': (15575.7553, 6773.41987, 5291.68596),
    '[2,2,3,3-2H]': (14415.94658, 6574.513924, 5132.253876),
}

# ── Entry, in the shape of dev/monofluoro_references.py ──────────────────────
ENTRY = {
    "key": "cyclopropanone",
    "name": "Cyclopropanone",
    "formula": "c-C3H4O",
    "elems": ELEMS,
    "geometry": GEOMETRY_RE,
    "masses": np.array(PARENT_MASSES),
    "species": [{"label": s["label"], "subs": dict(s["subs"]), "abc_mhz": s["abc_mhz"],
                 "decimals": s["decimals"], "measured_sigma_mhz": s["measured_sigma_mhz"]}
                for s in SPECIES],
    "structure_source": CYCLOPROPANONE_RE_SE_SOURCE,
    "structure_type": "r_e",
    "geometry_re_source": CYCLOPROPANONE_RE_SE_SOURCE,
    # Largest bond uncertainty as the source prints it (2σ): 0.35 mA on r(C1-O), an independent
    # parameter. Halved to 1σ: 0.175 mA, inside RE_REFERENCE_MAX_UNCERTAINTY_MA = 0.5 either way.
    "geometry_re_uncertainty_ma": 0.35,
    "constants_source": ("Styers et al., J. Am. Chem. Soc. 148, 14072 (2026), SI Table S2: A0, "
                         "B0, C0, S reduction, I^r, the 10 isotopologues of its structure; "
                         "uncertainty level not stated there (Table 1, A reduction, says 2σ; the "
                         "SI fit files give the same figures as standard errors)"),
    "bonds": {
        "C1-O": [(0, 3)],
        "C1-C2": [(0, 1), (0, 2)],
        "C2-C3": [(1, 2)],
        "C2-H": [(1, 4), (1, 5), (2, 6), (2, 7)],
    },
    # The two independent bond angles, and H-C2-H (dependent, printed 115.484(18)) in place of
    # the independent dihedral H-C2-C1-O, which a bond-angle list cannot hold: with the bonds
    # and C1-C2-H it fixes the out-of-plane position of the hydrogens. The other dependent
    # angles are in CYCLOPROPANONE_RE_SE_DEPENDENT (C1-C2-C3 (0, 1, 2), (0, 2, 1); C2-C1-C3
    # (1, 0, 2); C3-C2-H (2, 1, 4), (2, 1, 5), (1, 2, 6), (1, 2, 7)).
    "angles": {
        "C2-C1-O": [(1, 0, 3), (2, 0, 3)],
        "C1-C2-H": [(0, 1, 4), (0, 1, 5), (0, 2, 6), (0, 2, 7)],
        "H-C2-H": [(4, 1, 5), (6, 2, 7)],
    },
    "alt_geometry_re": GEOMETRY_RE_RECOMMENDED,
    "alt_geometry_re_source": ("the same paper's Table 3 'reSE recommended' column (the same fit "
                               "rounded by the authors to 1e-4 A and 1e-3 deg), 2-sigma"),
    "computed_geometry_re_bte": GEOMETRY_BTE,
}
