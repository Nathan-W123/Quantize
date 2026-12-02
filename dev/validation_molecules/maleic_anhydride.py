"""Validation-molecule entry: maleic anhydride (furan-2,5-dione), c-C4H2O3 (C2v, planar, 9 atoms). Standalone; numpy only.

Adds an anhydride ring: a ring C-O bond between two carbonyls, conjugated C-C single bonds and a
ring C=C. Every number below is transcribed from a downloaded source;
maleic_anhydride.numbers.json (same folder) gives each one with its table, row, column and exact
text line. The rows were read off the text by a parser (each row's printed tokens are quoted
above it), cross-checked against a second text extraction and the page images;
check_maleic_anhydride.py checks the geometry, the labels and the constants' consistency.

Source (structure AND constants, ONE paper)
-------------------------------------------
Piccardo, Penocchio, Puzzarini, Biczysko & Barone, J. Phys. Chem. A 119, 2058-2082 (2015), doi
10.1021/jp511432m: accepted manuscript (IRIS Bologna, hdl.handle.net/11585/523965, cover page
dated 19 November 2026) and its SI (jp511432m_si_001.pdf). Both are SECONDARY for these numbers:
the paper quotes the structure and the SI compiles the constants, both from Vogt et al. 2011.

Structure (primary choice, r_e^SE): Table 4 (printed p. 37), "maleic anhydride", column "reSE
    Literature" (footnote q: "MP2/VTZ reSE from ref. 89" = Vogt, Demaison & Rudolph,
    "Equilibrium structure and spectroscopic constants of maleic anhydride", Struct. Chem. 22,
    337-343 (2011); dagger on r(C1=C2): electronic corrections included, as the text says:
    "derived using a MP2/VTZ cubic force field, also including the non negligible contribution
    due to dBel"). r(C1=C2) 1.3324(5), r(C2-C3) 1.4849(5), r(C3-O4) 1.3848(3), r(C3=O7)
    1.1894(2), r(C1-H) 1.0765(2) A; a(C1=C2-C3) 107.96(1), a(C2-C3=O7) 129.67(3), a(C1=C2-H)
    129.90(1), a(C2-C3-O4) 107.78(2), a(C3-O4-C5) 108.52(3), a(O4-C5=O6) 122.55(4) deg. The
    CONFIDENCE LEVEL is not stated for literature columns (Table 4 footnote a gives the
    rounding rule, to 1e-4 A and 1e-2 deg, for the structures "evaluated in this work" only).
    C2v leaves 8 independent parameters of these 11: the builder takes the five bonds,
    a(C3-O4-C5), a(C2-C3=O7) and a(C1=C2-H); a(C1=C2-C3), a(C2-C3-O4) and a(O4-C5=O6) follow
    and come out within 0.0026 deg of their printed values (rounding: +-0.005). Built from
    a(C1=C2-C3) instead, a(C3-O4-C5) would land 0.009 deg off, outside its rounding. Which
    parameters Vogt et al. fitted is not given in the paper (the 2011 primary was not read).
Structure (comparison): the same rows' "reSE B3LYP/SNSD" column (comparison only, never scored;
    built the same way from its 8 parameters, its dependent a(O4-C5=O6) lands 0.0069 deg off print,
    outside the +-0.005 rounding, while a fit to all 11 parameters stays within 0.0035 deg: this
    paper's own fit, B3LYP/SNSD
    vibrational and B3LYP/AVTZ electronic corrections; footnote a: uncertainties rounded up to
    1e-4 A / 1e-2 deg when smaller, their statistical meaning not stated). Largest difference
    from the literature column per bond: C2-C3 +0.8 mA (1.4857), C3-O4 -0.5 (1.3843), C1=C2
    -0.4 (1.3320(10)), C1-H -0.4 (1.0761), C3=O7 +0.2 (1.1896); angles within 0.08 deg
    (a(C2-C3=O7) 129.59). The text: "the MP2 and B3LYP SE equilibrium structures agree very
    well one another".
Ground-state constants: SI Table 2 (printed p. 16), "maleic-anhydride", column "(B0^beta)EXP",
    10 species, all with footnote letter a = SI ref. 125, the same Vogt et al. 2011 paper.
    Reduction and representation are NOT given in the SI; the confidence level is not stated.

Atom order (Table 4 / Fig. 1(d) numbering): 0 C1, 1 C2 (the C1=C2 bond), 2 C3, 3 O4 (ring O),
    4 C5, 5 O6 (on C5), 6 O7 (on C3), 7 H on C1, 8 H on C2 (the paper numbers neither H).
    Bonds C1-C5 and C2-C3; C3, O7 and H(C2) are the mirror images of C5, O6 and H(C1).

Settled from the numbers, not assumed (maleic_anhydride.numbers.json "checks")
    * The SI labels the species in ANOTHER numbering than Table 4 / Fig. 1(d): the ring
      numbering of furan-2,5-dione (O1 in the ring, C2/C5 carbonyl, C3/C4 olefinic), exocyclic O
      as 6/7. Neither document says so. Corrected constants, Be = B0 + (SI column -dBvib) - (SI
      column dBel) (the paper's Eqs. (1)-(2); the SI prints no Be), compared with rigid-rotor
      constants at the B3LYP/SNSD r_e^SE (the structure those same corrections were fitted to):
      SI 13C2 = a carbonyl C (Table 4's C3/C5), 13C3 = an olefinic C (C1/C2), 18O1 = the ring O
      (O4), 18O6 = a carbonyl O (O6/O7), D2 = both H. Every species fits within 0.22 MHz (A),
      0.04 (B), 0.05 (C); every other placement of its substituted atoms (13C/18O on the other
      kind of site, one D instead of two, for the D2 species also the D on either half) misses
      by 95.5 MHz or more in its worst component. At the literature r_e^SE (MP2 corrections)
      the same mapping fits within 0.58 / 0.34 / 0.16 MHz and the alternatives miss by 95.8 MHz
      or more. A refit of the 8 parameters to these SE moments with this mapping, on I_a and
      I_c, returns the printed B3LYP/SNSD column within 0.04 mA and 0.005 deg (on I_a, I_b or
      I_b, I_c within 0.61 mA; the paper does not say which moments it fitted). Read literally
      in Table 4's numbering instead (there is no O1 there and O6 is already a carbonyl O, so
      only the 13C labels change: 13C2 an olefinic C, 13C3 a carbonyl C), the 13C species miss
      by 151 MHz singly substituted and 112 MHz with D2 (independent re-read, T-120).
    * The sign: Be = B0 + (-dBvib) - dBel gives a mean SE inertial defect of -0.0077913 u A^2,
      the -0.00779 Table 4 prints for the B3LYP/SNSD column and the text quotes ("+ dBel" would
      give -0.02394). That match also ties the SI's B0 values to the ones the authors' fit used.

Doubts
    * The SI's tenth species is printed "18C6,D2" (superscript 18, page image checked). There is
      no C6 and no carbon 18; its constants fit 18O on a carbonyl O with both H deuterated
      (-0.15/+0.02/+0.04 MHz at the B3LYP/SNSD structure), while 18O at the ring O misses by
      +86/-110/-50 MHz and 13C on either carbon by 95.5 MHz or more. Stored as '18O6,D2', the
      printed label kept in SPECIES ("label_as_printed").
    * The ground-state inertial defects are NEGATIVE, -0.0064 to -0.0111 u A^2, not the small
      positive value a planar molecule usually has (low out-of-plane vibrations do this;
      acrolein is the other such entry); all 10 species agree and Table 4's r0 column prints a
      negative "Mean Delta_e" too, -0.00800. That mean is NOT reproduced: the 10 printed species
      give -0.00821 (it would take e.g. one A0 0.15-0.20 MHz higher, or a subset of species).
      Since the SE mean (-0.00779) is reproduced exactly, the SI constants are the ones the SE
      fit used; what the r0 fit used is not stated. Not settled; the entry keeps the SI values.
    * Not reproduced either, and not used: the text's "from a mean value of -0.01634" without
      dBel (the SI numbers give -0.01587) and the printed "Rms resid. [MHz]" 0.0004 / the
      text's "8.5 kHz to 0.4 kHz" (the refit above leaves 43 kHz rms in the fitted constants,
      0.0007 u A^2 in the moments, with or without dBel); the paper does not define them.
    * The text quotes the ring C-O as "1.3848 A in maleic anhydride" (the literature value)
      beside 1.3320 and 1.4857 for the C-C bonds (the B3LYP/SNSD ones). The entry uses the
      literature column throughout.
    * The literature column's own "Mean Delta_e" is printed -0.00057 u A^2 (MP2 corrections),
      against -0.00779 for the B3LYP/SNSD column.
    * The printed uncertainties (0.2-0.5 mA) are of unstated level. The method spread
      (B3LYP/SNSD- against MP2-corrected, up to 0.8 mA on C2-C3) is of the same size, unlike
      formic acid's (11x) and aziridine's (10x).
"""

import numpy as np

# ── Masses (u) ───────────────────────────────────────────────────────────────
# Same values as dev/monofluoro_references.py (copied verbatim; M_O18 is the module's older
# value, 1.4e-6 u above NIST, kept as decided in D-156).
M_H, M_D = 1.00782503207, 2.01410177812
M_C12, M_C13 = 12.0, 13.00335483507
M_O16, M_O18 = 15.9949146196, 17.9991610

ELEMS = ["C", "C", "C", "O", "C", "O", "O", "H", "H"]
ATOM_LABELS = ["C1", "C2", "C3", "O4", "C5", "O6", "O7", "H(C1)", "H(C2)"]
PARENT_MASSES = [M_C12, M_C12, M_C12, M_O16, M_C12, M_O16, M_O16, M_H, M_H]

# ── Equilibrium structures (Piccardo et al. 2015, Table 4, maleic anhydride) ────────────────────
#: "reSE Literature" (MP2/VTZ, Vogt, Demaison & Rudolph 2011): (value, uncertainty as printed).
MALEIC_RE_SE = {
    "C1=C2": (1.3324, 0.0005),        # r(C1=C2)      1.3324(5)†
    "C2-C3": (1.4849, 0.0005),        # r(C2-C3)      1.4849(5)
    "C3-O4": (1.3848, 0.0003),        # r(C3-O4)      1.3848(3)
    "C3=O7": (1.1894, 0.0002),        # r(C3=O7)      1.1894(2)
    "C1-H": (1.0765, 0.0002),         # r(C1-H)       1.0765(2)
    "C3-O4-C5": (108.52, 0.03),       # a(C3-O4-C5) 108.52(3)
    "C2-C3=O7": (129.67, 0.03),       # a(C2-C3=O7) 129.67(3)
    "C1=C2-H": (129.90, 0.01),        # a(C1=C2-H)  129.90(1)
}
#: Same column, the three angles that follow from the eight above under C2v, as printed.
MALEIC_RE_SE_DEPENDENT = {
    "C1=C2-C3": (107.96, 0.01),       # a(C1=C2-C3) 107.96(1)
    "C2-C3-O4": (107.78, 0.02),       # a(C2-C3-O4) 107.78(2)
    "O4-C5=O6": (122.55, 0.04),       # a(O4-C5=O6) 122.55(4)
}
MALEIC_RE_SE_SIGMA_LEVEL = "not stated by the source"
MALEIC_RE_SE_SOURCE = (
    "r_e^SE (MP2/VTZ corrections), Vogt, Demaison & Rudolph, Struct. Chem. 22, 337 (2011), as "
    "quoted in Piccardo et al., J. Phys. Chem. A 119, 2058 (2015), Table 4 (maleic anhydride, "
    "'reSE Literature', footnote q): r(C1=C2) = 1.3324(5), r(C2-C3) = 1.4849(5), r(C3-O4) = "
    "1.3848(3), r(C3=O7) = 1.1894(2), r(C1-H) = 1.0765(2) A, C1=C2-C3 = 107.96(1), C2-C3=O7 = "
    "129.67(3), C1=C2-H = 129.90(1), C2-C3-O4 = 107.78(2), C3-O4-C5 = 108.52(3), O4-C5=O6 = "
    "122.55(4) deg; confidence level not stated")
#: Same rows, "reSE B3LYP/SNSD" (this paper's own fit). Comparison only.
MALEIC_RE_SE_B3LYP = {
    "C1=C2": (1.3320, 0.0010), "C2-C3": (1.4857, 0.0003), "C3-O4": (1.3843, 0.0002),
    "C3=O7": (1.1896, 0.0002), "C1-H": (1.0761, 0.0001), "C3-O4-C5": (108.53, 0.02),
    "C2-C3=O7": (129.59, 0.02), "C1=C2-H": (129.93, 0.01),
}
MALEIC_RE_SE_B3LYP_DEPENDENT = {
    "C1=C2-C3": (107.94, 0.03), "C2-C3-O4": (107.79, 0.02), "O4-C5=O6": (122.61, 0.03),
}
PARAM_ORDER = ("C1=C2", "C2-C3", "C3-O4", "C3=O7", "C1-H", "C3-O4-C5", "C2-C3=O7", "C1=C2-H")


def maleic_geometry_re(r_c1c2, r_c2c3, r_c3o4, r_c3o7, r_c1h, a_c3o4c5, a_c2c3o7, a_c1c2h):
    """Planar C2v maleic anhydride in this file's atom order (C1, C2, C3, O4, C5, O6, O7,
    H(C1), H(C2)) from the eight parameters above (Å, degrees).

    O4 at the origin, the C2 axis along y with the ring on the -y side, the molecule in the
    xy plane; C3, O7, C2, H(C2) on +x, their mirror images C5, O6, C1, H(C1) on -x. C3 at
    r(C3-O4) from O4, half a(C3-O4-C5) off the axis; C2 at x = r(C1=C2)/2 and r(C2-C3) from
    C3 (the root away from O4), so the ring closes on the three bonds and the apex angle.
    O7 at a(C2-C3=O7) from C3->C2 and H(C2) at a(C1=C2-H) from C2->C1, each on the side
    away from the ring (the larger of the two candidate angles to O4 / C3).
    """
    def rot(v, deg):
        t = np.radians(deg)
        return np.array([np.cos(t) * v[0] - np.sin(t) * v[1], np.sin(t) * v[0] + np.cos(t) * v[1]])

    def outside(origin, toward, r, deg, away_from):
        u = (toward - origin) / np.linalg.norm(toward - origin)
        cands = [origin + r * rot(u, +deg), origin + r * rot(u, -deg)]
        return max(cands, key=lambda p: np.linalg.norm(p - away_from))

    def m(p):
        return np.array([-p[0], p[1]])

    h = np.radians(a_c3o4c5 / 2.0)
    o4 = np.zeros(2)
    c3 = r_c3o4 * np.array([np.sin(h), -np.cos(h)])
    dx = r_c1c2 / 2.0 - c3[0]
    c2 = np.array([r_c1c2 / 2.0, c3[1] - np.sqrt(r_c2c3 ** 2 - dx ** 2)])
    o7 = outside(c3, c2, r_c3o7, a_c2c3o7, o4)
    h2 = outside(c2, m(c2), r_c1h, a_c1c2h, c3)
    xy = [m(c2), c2, c3, o4, m(c3), m(o7), o7, m(h2), h2]
    return np.array([[p[0], p[1], 0.0] for p in xy])


GEOMETRY_RE = maleic_geometry_re(*(MALEIC_RE_SE[k][0] for k in PARAM_ORDER))
GEOMETRY_RE_B3LYP = maleic_geometry_re(*(MALEIC_RE_SE_B3LYP[k][0] for k in PARAM_ORDER))

# ── Ground-state constants (Piccardo et al. 2015 SI, Table 2) ────────────────────────────────────
CONSTANTS_KIND = "experimental ground-state A0, B0, C0 as compiled in the SI (reduction not given)"
SIGMA_LEVEL_CONSTANTS = "not stated by the source (printed parenthesised uncertainties)"
#: label (the SI's, in ITS numbering: see the docstring), subs {atom index: mass} in THIS file's
#: (Table 4) numbering, (A0, B0, C0) MHz as printed, decimals, the printed parenthesised
#: uncertainty in MHz, and the primary study the SI cites. Parent first.
SPECIES = [
    # SI Table 2 'parent': 6842.486(13)a | 2467.614(8)a | 1813.627(8)a  (ref. 125 Vogt, Demaison & Rudolph, Struct. Chem. 22, 337 (2011))
    {"label": 'maleic anhydride', "subs": {},
     "abc_mhz": (6842.486, 2467.614, 1813.627), "decimals": (3, 3, 3),
     "measured_sigma_mhz": (0.013, 0.008, 0.008),
     "si_ref": '125 Vogt, Demaison & Rudolph, Struct. Chem. 22, 337 (2011)'},
    # SI Table 2 'D2': 6106.159(7)a | 2423.551(3)a | 1734.998(3)a  (ref. 125)
    # D2 = both H (d2)
    {"label": 'D2', "subs": {7: M_D, 8: M_D},
     "abc_mhz": (6106.159, 2423.551, 1734.998), "decimals": (3, 3, 3),
     "measured_sigma_mhz": (0.007, 0.003, 0.003),
     "si_ref": '125 Vogt, Demaison & Rudolph, Struct. Chem. 22, 337 (2011)'},
    # SI Table 2 '13C2': 6841.501(33)a | 2452.607(9)a | 1805.442(6)a  (ref. 125)
    # SI C2 = a carbonyl C = Table 4's C3 (equivalent to C5)
    {"label": '13C2', "subs": {2: M_C13},
     "abc_mhz": (6841.501, 2452.607, 1805.442), "decimals": (3, 3, 3),
     "measured_sigma_mhz": (0.033, 0.009, 0.006),
     "si_ref": '125 Vogt, Demaison & Rudolph, Struct. Chem. 22, 337 (2011)'},
    # SI Table 2 '13C3': 6691.282(23)a | 2462.240(6)a | 1799.954(5)a  (ref. 125)
    # SI C3 = an olefinic C = Table 4's C2 (equivalent to C1)
    {"label": '13C3', "subs": {1: M_C13},
     "abc_mhz": (6691.282, 2462.24, 1799.954), "decimals": (3, 3, 3),
     "measured_sigma_mhz": (0.023, 0.006, 0.005),
     "si_ref": '125 Vogt, Demaison & Rudolph, Struct. Chem. 22, 337 (2011)'},
    # SI Table 2 '18O1': 6688.643(24)a | 2467.808(8)a | 1802.755(5)a  (ref. 125)
    # SI O1 = the ring O = Table 4's O4
    {"label": '18O1', "subs": {3: M_O18},
     "abc_mhz": (6688.643, 2467.808, 1802.755), "decimals": (3, 3, 3),
     "measured_sigma_mhz": (0.024, 0.008, 0.005),
     "si_ref": '125 Vogt, Demaison & Rudolph, Struct. Chem. 22, 337 (2011)'},
    # SI Table 2 '18O6': 6790.337(44)a | 2354.397(11)a | 1748.276(8)a  (ref. 125)
    # SI O6 = a carbonyl O = Table 4's O6 (equivalent to O7)
    {"label": '18O6', "subs": {5: M_O18},
     "abc_mhz": (6790.337, 2354.397, 1748.276), "decimals": (3, 3, 3),
     "measured_sigma_mhz": (0.044, 0.011, 0.008),
     "si_ref": '125 Vogt, Demaison & Rudolph, Struct. Chem. 22, 337 (2011)'},
    # SI Table 2 '13C2,D2': 6104.567(25)a | 2409.078(8)a | 1727.440(5)a  (ref. 125)
    {"label": '13C2,D2', "subs": {2: M_C13, 7: M_D, 8: M_D},
     "abc_mhz": (6104.567, 2409.078, 1727.44), "decimals": (3, 3, 3),
     "measured_sigma_mhz": (0.025, 0.008, 0.005),
     "si_ref": '125 Vogt, Demaison & Rudolph, Struct. Chem. 22, 337 (2011)'},
    # SI Table 2 '13C3,D2': 5993.203(28)a | 2418.373(7)a | 1723.126(5)a  (ref. 125)
    {"label": '13C3,D2', "subs": {1: M_C13, 7: M_D, 8: M_D},
     "abc_mhz": (5993.203, 2418.373, 1723.126), "decimals": (3, 3, 3),
     "measured_sigma_mhz": (0.028, 0.007, 0.005),
     "si_ref": '125 Vogt, Demaison & Rudolph, Struct. Chem. 22, 337 (2011)'},
    # SI Table 2 '18O1,D2': 5971.996(16)a | 2423.742(6)a | 1724.104(4)a  (ref. 125)
    {"label": '18O1,D2', "subs": {3: M_O18, 7: M_D, 8: M_D},
     "abc_mhz": (5971.996, 2423.742, 1724.104), "decimals": (3, 3, 3),
     "measured_sigma_mhz": (0.016, 0.006, 0.004),
     "si_ref": '125 Vogt, Demaison & Rudolph, Struct. Chem. 22, 337 (2011)'},
    # SI Table 2 '18C6,D2' (sic): 6058.195(14)a | 2314.121(5)a | 1674.540(3)a  (ref. 125)
    # printed '18C6,D2': a typo for 18O6,D2, settled from the numbers (see Doubts)
    {"label": '18O6,D2', "label_as_printed": '18C6,D2', "subs": {5: M_O18, 7: M_D, 8: M_D},
     "abc_mhz": (6058.195, 2314.121, 1674.54), "decimals": (3, 3, 3),
     "measured_sigma_mhz": (0.014, 0.005, 0.003),
     "si_ref": '125 Vogt, Demaison & Rudolph, Struct. Chem. 22, 337 (2011)'},
]

# ── Entry, in the shape of dev/monofluoro_references.py ──────────────────────
ENTRY = {
    "key": "maleic_anhydride",
    "name": "Maleic anhydride",
    "formula": "C4H2O3",
    "elems": ELEMS,
    "geometry": GEOMETRY_RE,
    "masses": np.array(PARENT_MASSES),
    "species": [{"label": s["label"], "subs": dict(s["subs"]), "abc_mhz": s["abc_mhz"],
                 "decimals": s["decimals"], "measured_sigma_mhz": s["measured_sigma_mhz"]}
                for s in SPECIES],
    "structure_source": MALEIC_RE_SE_SOURCE,
    "structure_type": "r_e",
    "geometry_re_source": MALEIC_RE_SE_SOURCE,
    # Largest bond uncertainty as printed: (5) = 0.5 mA on r(C1=C2) and r(C2-C3); level not
    # stated. The method spread (B3LYP- against MP2-corrected) is 0.8 mA on C2-C3: see the docstring.
    "geometry_re_uncertainty_ma": 0.5,
    "constants_source": ("Piccardo et al., J. Phys. Chem. A 119, 2058 (2015), SI Table 2 "
                         "(maleic-anhydride), compiled from Vogt, Demaison & Rudolph 2011 (SI ref. "
                         "125); species labels in the SI's own numbering; reduction and "
                         "uncertainty level not given"),
    "bonds": {
        "C1=C2": [(0, 1)],
        "C2-C3": [(1, 2), (0, 4)],
        "C3-O4": [(2, 3), (4, 3)],
        "C3=O7": [(2, 6), (4, 5)],
        "C1-H": [(0, 7), (1, 8)],
    },
    "angles": {
        "C1=C2-C3": [(0, 1, 2), (1, 0, 4)],
        "C2-C3=O7": [(1, 2, 6), (0, 4, 5)],
        "C1=C2-H": [(0, 1, 8), (1, 0, 7)],
        "C2-C3-O4": [(1, 2, 3), (0, 4, 3)],
        "C3-O4-C5": [(2, 3, 4)],
        "O4-C5=O6": [(3, 4, 5), (3, 2, 6)],
    },
    "alt_geometry_re": GEOMETRY_RE_B3LYP,
    "alt_geometry_re_source": ("Piccardo et al. 2015 Table 4, maleic anhydride, 'reSE "
                               "B3LYP/SNSD' (this paper's own fit)"),
}
