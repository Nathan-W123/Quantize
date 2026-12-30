"""Validation-molecule entry: s-trans-acrolein (propenal), CH2=CH-CHO (Cs, planar, 8 atoms). Standalone; numpy only.

Adds a conjugated single C-C bond between two double bonds, and an aldehyde C-H. Every number below
is transcribed from a downloaded source; acrolein.numbers.json (same folder) gives each one with its
table, row, column and exact text line. The rows were read off the text by a parser (each row's
printed tokens are quoted above it) and checked by an independent re-read;
dev/tests/test_validation_references.py checks the geometry and the constants' consistency.

Source (structure AND constants, ONE paper)
-------------------------------------------
Piccardo, Penocchio, Puzzarini, Biczysko & Barone, J. Phys. Chem. A 119, 2058-2082 (2015), doi
10.1021/jp511432m: accepted manuscript https://cris.unibo.it/bitstream/11585/523965/7/Semi-Experimental.pdf
and its SI https://cris.unibo.it/retrieve/handle/11585/523965/878907/jp511432m_si_001.pdf.

Structure (primary, r_e^SE): Table 1 (the "CCse set"; the SI calls it "GeomCC"), "trans-acrolein",
    column "reSE CCSD(T)":
    this paper's own fit with CCSD(T) vibrational corrections (the VTZ basis, footnote mark ÷;
    † on r(C1-C2): electronic corrections included). Thirteen parameters, all printed (1):
    footnote a, "uncertainties ... rounded to 1e-4 Å for lengths and 1e-2 degrees for angles if
    smaller than these values"; their statistical level is not stated.
Structure (comparison): the same rows' "reSE B3LYP/SNSD" column (B3LYP corrections): within
    0.6 mA (r(C1-O) 1.2109) and 0.07 deg of the CCSD(T) one, so unlike formic acid and
    aziridine the correction method moves this reference little.
Ground-state constants: SI Table 1, "trans-acrolein", column "(B0)EXP", 9 species with parenthesised
    uncertainties: the parent from SI ref. 72 (Jaman & Bhattacharya 2012), the others from ref. 71
    (Blom, Grassi & Bauder 1984). Reduction and confidence level not given.

Atom order: 0 C1 (carbonyl C), 1 C2, 2 C3 (CH2), 3 O4, 4 H5 (on C1), 5 H6 (on C2), 6 H7 = H3cis,
    7 H8 = H3trans. s-trans: O=C1-C2=C3 at 180 deg. 'cis' H on C3 is on C1's side of the C2=C3
    bond.

Settled from the numbers, not assumed (acrolein.numbers.json "checks")
    * The SI's Table 1 labels the deuterated species D5-D8. Its Table 6 (trans-acrolein block)
      prints r(C3-H7) = 1.0825 and r(C3-H8) = 1.0795, Table 1's r(C3-Hcis) and r(C3-Htrans), so
      H7 = Hcis and H8 = Htrans there; H5 and H6 are not numbered anywhere. Corrected constants,
      Be = B0 + (SI column -dBvib, CCSD(T)) - (SI column dBel) (the paper's Eqs. (1)-(2); the SI
      prints no Be), compared with rigid-rotor constants at the Table 1 structure: D5 = H on C1,
      D6 = H on C2, D7 = H3cis, D8 = H3trans fits every species within 1.22 MHz; every other of
      the 24 assignments misses by more than 100 MHz. (The cis-acrolein block of Table 6 numbers
      H7/H8 the other way round; this mapping is for trans only.)
    * 'cis' = C1's side: the parent's corrected constants miss by 1.0/0.0/0.2 MHz that way and by
      44/1.8/2.1 MHz the other.

Doubt
    * D5's B0 is printed 4651.701(6): three decimals and 6 kHz, ten times the other B0/C0
      uncertainties; it may be a misprint of 4651.7010(6). Stored as printed (the coarser sigma
      only lowers that row's weight); the 1984 primary was not read.
"""

import numpy as np

# ── Masses (u) ───────────────────────────────────────────────────────────────
# Same values as dev/monofluoro_references.py (copied verbatim; M_O18 as decided in D-156).
M_H, M_D = 1.00782503207, 2.01410177812
M_C12, M_C13 = 12.0, 13.00335483507
M_O16, M_O18 = 15.9949146196, 17.9991610

ELEMS = ["C", "C", "C", "O", "H", "H", "H", "H"]
ATOM_LABELS = ["C1", "C2", "C3", "O4", "H5", "H6", "H7(cis)", "H8(trans)"]
PARENT_MASSES = [M_C12, M_C12, M_C12, M_O16, M_H, M_H, M_H, M_H]

# ── Equilibrium structures (Piccardo et al. 2015, Table 1, trans-acrolein) ──────────────────────
#: "reSE CCSD(T)": (value, uncertainty as printed). Å / deg.
ACROLEIN_RE_SE = {
    "C1-C2": (1.4702, 0.0001),        # r(C1-C2)        1.4702(1)÷,†
    "C2=C3": (1.3354, 0.0001),        # r(C2-C3)        1.3354(1)
    "C1=O": (1.2103, 0.0001),         # r(C1-O)         1.2103(1)
    "C1-H": (1.1048, 0.0001),         # r(C1-H)         1.1048(1)
    "C2-H": (1.0814, 0.0001),         # r(C2-H)         1.0814(1)
    "C3-Hcis": (1.0825, 0.0001),      # r(C3-Hcis)      1.0825(1)
    "C3-Htrans": (1.0795, 0.0001),    # r(C3-Htrans)    1.0795(1)
    "C1-C2=C3": (120.18, 0.01),       # a(C1-C2-C3)   120.18(1)
    "O=C1-C2": (124.02, 0.01),        # a(O-C1-C2)    124.02(1)
    "C2-C1-H": (115.08, 0.01),        # a(C2-C1-H)    115.08(1)
    "C3=C2-H": (122.78, 0.01),        # a(C3-C2-H)    122.78(1)
    "C2=C3-Hcis": (120.46, 0.01),     # a(C2-C3-Hcis) 120.46(1)
    "C2=C3-Htrans": (122.10, 0.01),   # a(C2-C3-Htrans) 122.10(1)
}
ACROLEIN_RE_SE_SIGMA_LEVEL = "not stated (rounded up to 1e-4 A / 1e-2 deg, Table 1 footnote a)"
ACROLEIN_RE_SE_SOURCE = (
    "r_e^SE (CCSD(T)/VTZ corrections), Piccardo et al., J. Phys. Chem. A 119, 2058 (2015), Table 1 "
    "(trans-acrolein, 'reSE CCSD(T)'): r(C1-C2) = 1.4702(1), r(C2=C3) = 1.3354(1), r(C1=O) = "
    "1.2103(1), r(C1-H) = 1.1048(1), r(C2-H) = 1.0814(1), r(C3-Hcis) = 1.0825(1), r(C3-Htrans) = "
    "1.0795(1) A, C1-C2=C3 = 120.18(1), O=C1-C2 = 124.02(1), C2-C1-H = 115.08(1), C3=C2-H = "
    "122.78(1), C2=C3-Hcis = 120.46(1), C2=C3-Htrans = 122.10(1) deg")
#: Same rows, "reSE B3LYP/SNSD". Comparison only.
ACROLEIN_RE_SE_B3LYP = {
    "C1-C2": (1.4703, 0.0001), "C2=C3": (1.3355, 0.0001), "C1=O": (1.2109, 0.0001),
    "C1-H": (1.1044, 0.0001), "C2-H": (1.0817, 0.0001), "C3-Hcis": (1.0826, 0.0001),
    "C3-Htrans": (1.0792, 0.0001), "C1-C2=C3": (120.21, 0.01), "O=C1-C2": (123.97, 0.01),
    "C2-C1-H": (115.11, 0.01), "C3=C2-H": (122.85, 0.01), "C2=C3-Hcis": (120.44, 0.01),
    "C2=C3-Htrans": (122.07, 0.01),
}
PARAM_ORDER = ("C1-C2", "C2=C3", "C1=O", "C1-H", "C2-H", "C3-Hcis", "C3-Htrans", "C1-C2=C3",
               "O=C1-C2", "C2-C1-H", "C3=C2-H", "C2=C3-Hcis", "C2=C3-Htrans")


def acrolein_geometry_re(r_c1c2, r_c2c3, r_c1o, r_c1h, r_c2h, r_c3hc, r_c3ht,
                         a_c1c2c3, a_oc1c2, a_c2c1h, a_c3c2h, a_c2c3hc, a_c2c3ht, hcis_side=+1):
    """s-trans acrolein, planar, atom order C1 (carbonyl), C2, C3, O4, H(C1), H(C2), H3cis, H3trans.

    C2 at the origin, C3 on +x. C1 at a(C1-C2-C3) from C2->C3, on +y. O4 at a(O-C1-C2) from
    C1->C2, anti to C3 (O=C1-C2=C3 at 180 deg); H(C1) on the other side of the C1-C2 line.
    H(C2) at a(C3-C2-H) from C2->C3 on -y (away from C1). H3cis / H3trans at their C2-C3-H
    angles from C3->C2; 'cis' on C1's side of the C2=C3 line when hcis_side = +1.
    """
    def rot(v, deg):
        t = np.radians(deg)
        return np.array([np.cos(t) * v[0] - np.sin(t) * v[1], np.sin(t) * v[0] + np.cos(t) * v[1]])

    def place(origin, toward, r, deg, side_ref, same):
        u = (toward - origin) / np.linalg.norm(toward - origin)
        c = [origin + r * rot(u, +deg), origin + r * rot(u, -deg)]
        line = toward - origin
        def side(p):
            return np.sign(line[0] * (p - origin)[1] - line[1] * (p - origin)[0])
        want = side(side_ref) if same else -side(side_ref)
        return next(p for p in c if side(p) == want)

    c2 = np.zeros(2)
    c3 = np.array([r_c2c3, 0.0])
    c1 = r_c1c2 * rot(np.array([1.0, 0.0]), +a_c1c2c3)
    o4 = place(c1, c2, r_c1o, a_oc1c2, c3, same=False)        # s-trans: O away from C3
    h1 = place(c1, c2, r_c1h, a_c2c1h, c3, same=True)
    h2 = place(c2, c3, r_c2h, a_c3c2h, c1, same=False)
    h3c = place(c3, c2, r_c3hc, a_c2c3hc, c1, same=hcis_side > 0)
    h3t = place(c3, c2, r_c3ht, a_c2c3ht, c1, same=hcis_side < 0)
    xy = [c1, c2, c3, o4, h1, h2, h3c, h3t]
    return np.array([[p[0], p[1], 0.0] for p in xy])


GEOMETRY_RE = acrolein_geometry_re(*(ACROLEIN_RE_SE[k][0] for k in PARAM_ORDER))
GEOMETRY_RE_B3LYP = acrolein_geometry_re(*(ACROLEIN_RE_SE_B3LYP[k][0] for k in PARAM_ORDER))

# ── Ground-state constants (Piccardo et al. 2015 SI, Table 1) ────────────────────────────────────
CONSTANTS_KIND = "experimental ground-state A0, B0, C0 as compiled in the SI (reduction not given)"
SIGMA_LEVEL_CONSTANTS = "not stated by the source (printed parenthesised uncertainties)"
#: label (the SI's), subs {atom index: mass}, (A0, B0, C0) MHz as printed, decimals, the printed
#: parenthesised uncertainty in MHz, and the primary study the SI cites. Parent first.
SPECIES = [
    # SI Table 1 'parent': 47353.729(9)c | 4659.4894(4)c | 4242.7034(4)c  (ref. 72 Jaman & Bhattacharya, J. At. Mol. Opt. Phys. 2012, 9 (2012);
    # the 9 the SI prints is the page count: the article is 363247, pages 1-9, doi 10.1155/2012/363247)
    {"label": 'trans-acrolein', "subs": {},
     "abc_mhz": (47353.729, 4659.4894, 4242.7034), "decimals": (3, 4, 4),
     "measured_sigma_mhz": (0.009, 0.0004, 0.0004),
     "si_ref": '72 Jaman & Bhattacharya, J. At. Mol. Opt. Phys. 2012, 9 (2012)'},
    # SI Table 1 '13 C1': 46781.044(7)b | 4644.7419(7)b | 4225.8363(6)b  (ref. 71 Blom, Grassi & Bauder, J. Am. Chem. Soc. 106, 7427 (1984))
    {"label": '13C1', "subs": {0: M_C13},
     "abc_mhz": (46781.044, 4644.7419, 4225.8363), "decimals": (3, 4, 4),
     "measured_sigma_mhz": (0.007, 0.0007, 0.0006),
     "si_ref": '71 Blom, Grassi & Bauder, J. Am. Chem. Soc. 106, 7427 (1984)'},
    # SI Table 1 '13 C2': 46518.949(6)b | 4642.4397(7)b | 4221.7446(6)b  (ref. 71 Blom, Grassi & Bauder, J. Am. Chem. Soc. 106, 7427 (1984))
    {"label": '13C2', "subs": {1: M_C13},
     "abc_mhz": (46518.949, 4642.4397, 4221.7446), "decimals": (3, 4, 4),
     "measured_sigma_mhz": (0.006, 0.0007, 0.0006),
     "si_ref": '71 Blom, Grassi & Bauder, J. Am. Chem. Soc. 106, 7427 (1984)'},
    # SI Table 1 '13 C3': 47255.232(6)b | 4520.7955(6)b | 4126.6426(6)b  (ref. 71 Blom, Grassi & Bauder, J. Am. Chem. Soc. 106, 7427 (1984))
    {"label": '13C3', "subs": {2: M_C13},
     "abc_mhz": (47255.232, 4520.7955, 4126.6426), "decimals": (3, 4, 4),
     "measured_sigma_mhz": (0.006, 0.0006, 0.0006),
     "si_ref": '71 Blom, Grassi & Bauder, J. Am. Chem. Soc. 106, 7427 (1984)'},
    # SI Table 1 '18 O4': 47262.882(6)b | 4428.1025(6)b | 4049.3455(6)b  (ref. 71 Blom, Grassi & Bauder, J. Am. Chem. Soc. 106, 7427 (1984))
    {"label": '18O4', "subs": {3: M_O18},
     "abc_mhz": (47262.882, 4428.1025, 4049.3455), "decimals": (3, 4, 4),
     "measured_sigma_mhz": (0.006, 0.0006, 0.0006),
     "si_ref": '71 Blom, Grassi & Bauder, J. Am. Chem. Soc. 106, 7427 (1984)'},
    # SI Table 1 'D5': 39514.424(5)b | 4651.701(6)b | 4162.3476(6)b  (ref. 71 Blom, Grassi & Bauder, J. Am. Chem. Soc. 106, 7427 (1984))
    {"label": 'D5', "subs": {4: M_D},
     "abc_mhz": (39514.424, 4651.701, 4162.3476), "decimals": (3, 3, 4),
     "measured_sigma_mhz": (0.005, 0.006, 0.0006),
     "si_ref": '71 Blom, Grassi & Bauder, J. Am. Chem. Soc. 106, 7427 (1984)'},
    # SI Table 1 'D6': 39038.070(5)b | 4647.9057(7)b | 4153.6536(6)b  (ref. 71 Blom, Grassi & Bauder, J. Am. Chem. Soc. 106, 7427 (1984))
    {"label": 'D6', "subs": {5: M_D},
     "abc_mhz": (39038.07, 4647.9057, 4153.6536), "decimals": (3, 4, 4),
     "measured_sigma_mhz": (0.005, 0.0007, 0.0006),
     "si_ref": '71 Blom, Grassi & Bauder, J. Am. Chem. Soc. 106, 7427 (1984)'},
    # SI Table 1 'D7': 41654.613(5)b | 4508.5717(6)b | 4068.6004(5)b  (ref. 71 Blom, Grassi & Bauder, J. Am. Chem. Soc. 106, 7427 (1984))
    {"label": 'D7', "subs": {6: M_D},
     "abc_mhz": (41654.613, 4508.5717, 4068.6004), "decimals": (3, 4, 4),
     "measured_sigma_mhz": (0.005, 0.0006, 0.0005),
     "si_ref": '71 Blom, Grassi & Bauder, J. Am. Chem. Soc. 106, 7427 (1984)'},
    # SI Table 1 'D8': 46660.088(8)b | 4356.7777(8)b | 3985.4051(8)b  (ref. 71 Blom, Grassi & Bauder, J. Am. Chem. Soc. 106, 7427 (1984))
    {"label": 'D8', "subs": {7: M_D},
     "abc_mhz": (46660.088, 4356.7777, 3985.4051), "decimals": (3, 4, 4),
     "measured_sigma_mhz": (0.008, 0.0008, 0.0008),
     "si_ref": '71 Blom, Grassi & Bauder, J. Am. Chem. Soc. 106, 7427 (1984)'},
]

# ── Entry, in the shape of dev/monofluoro_references.py ──────────────────────
ENTRY = {
    "key": "acrolein",
    "name": "s-trans-Acrolein",
    "formula": "C3H4O",
    "elems": ELEMS,
    "geometry": GEOMETRY_RE,
    "masses": np.array(PARENT_MASSES),
    "species": [{"label": s["label"], "subs": dict(s["subs"]), "abc_mhz": s["abc_mhz"],
                 "decimals": s["decimals"], "measured_sigma_mhz": s["measured_sigma_mhz"]}
                for s in SPECIES],
    "structure_source": ACROLEIN_RE_SE_SOURCE,
    "structure_type": "r_e",
    "geometry_re_source": ACROLEIN_RE_SE_SOURCE,
    # Every parameter printed (1) = 0.1 mA (rounded up when smaller; level not stated).
    "geometry_re_uncertainty_ma": 0.1,
    "constants_source": ("Piccardo et al., J. Phys. Chem. A 119, 2058 (2015), SI Table 1 "
                         "(trans-acrolein), compiled from Jaman & Bhattacharya 2012 (parent) and "
                         "Blom, Grassi & Bauder 1984; reduction and uncertainty level not given"),
    "bonds": {
        "C1-C2": [(0, 1)],
        "C2=C3": [(1, 2)],
        "C1=O": [(0, 3)],
        "C1-H": [(0, 4)],
        "C2-H": [(1, 5)],
        "C3-Hcis": [(2, 6)],
        "C3-Htrans": [(2, 7)],
    },
    "angles": {
        "C1-C2=C3": [(0, 1, 2)],
        "O=C1-C2": [(3, 0, 1)],
        "C2-C1-H": [(1, 0, 4)],
        "C3=C2-H": [(2, 1, 5)],
        "C2=C3-Hcis": [(1, 2, 6)],
        "C2=C3-Htrans": [(1, 2, 7)],
    },
    "alt_geometry_re": GEOMETRY_RE_B3LYP,
    "alt_geometry_re_source": ("Piccardo et al. 2015 Table 1, trans-acrolein, 'reSE B3LYP/SNSD'"),
}
