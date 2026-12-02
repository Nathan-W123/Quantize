"""Validation-molecule entry: trans-formic acid, HCOOH (Cs, planar, 5 atoms). Standalone; needs only numpy.

The first held-out molecule with an O-H bond and a single C-O bond. Every number below is
transcribed from a downloaded source; formic_acid.numbers.json (same folder) gives each one with
its table, row, column and exact text line. The rows were read off the text by a parser (each
row's printed tokens are quoted above it) and checked by an independent re-read;
dev/tests/test_validation_references.py checks the geometry and the constants' consistency.

Source (structure AND constants, ONE compilation)
-------------------------------------------------
Piccardo, Penocchio, Puzzarini, Biczysko & Barone, "Semi-Experimental Equilibrium Structure
Determinations by Employing B3LYP/SNSD Anharmonic Force Fields: Validation and Application to
Semirigid Organic Molecules", J. Phys. Chem. A 119, 2058-2082 (2015), doi 10.1021/jp511432m.
Accepted manuscript https://cris.unibo.it/bitstream/11585/523965/7/Semi-Experimental.pdf and its
supporting information https://cris.unibo.it/retrieve/handle/11585/523965/878907/jp511432m_si_001.pdf.
Both are SECONDARY for these numbers: the paper quotes the structure and the SI compiles the
constants from the primary studies named below.

Structure (primary choice, r_e^SE): Table 4, "trans-formic acid", column "reSE Literature"
    (footnote s: "MP2/VTZ reSE from ref. 121" = Demaison, Herman & Lievin, J. Chem. Phys. 126,
    164305 (2007); dagger on r(C-H): the fit included electronic corrections Delta B_el).
    r(C-H) 1.0920(1), r(C=O) 1.1980(1), r(C-O) 1.3406(1), r(O-H) 0.9662(1) A; a(H-C=O)
    125.04(1), a(O-C=O) 124.83(1), a(C-O-H) 106.97(1) deg. The CONFIDENCE LEVEL is not stated
    for literature columns (Table 4 footnote a gives the rounding rule, to 1e-4 A and 1e-2 deg,
    for the structures "evaluated in this work" only).
Structure (comparison): the same row's "reSE B3LYP/SNSD" column (this paper's own fit, B3LYP
    vibrational corrections; footnote a: uncertainties rounded up to 1e-4 A / 1e-2 deg when
    smaller, their statistical meaning not stated).
Ground-state constants: SI Table 2, "trans-formic acid", column "(B0^beta)EXP", 11 species with
    parenthesised uncertainties, each from the primary study its letter names (SI refs.
    108-114, the per-species "si_ref" below). Reduction and representation are those of each
    primary study and are NOT given in the SI; the confidence level is not stated.

Doubts
    * The stated (1) = 0.1 mA understates the reference's real uncertainty: the B3LYP/SNSD-
      corrected r_e^SE of the same row is 0.7 mA shorter on C=O (1.1973), 1.1 mA longer on C-O
      (1.3417), 0.6 mA shorter on O-H (0.9656), 0.2 shorter on C-H, and differs by 0.34 deg on
      H-C=O (125.38(22)) and 0.19 deg on C-O-H (106.78(2)), 19x its printed (1).
      The method of the vibrational correction, not the data, sets the reference's error here,
      as T-75 found for H2CS (0.66 mA between CCSD(T) and B3LYP corrections).
    * The parent's constants (SI ref. 108, 2006) carry 70/12/11 kHz, larger than H13COOH's,
      DCOOH's, HCOOD's and DCOOD's (0.2-4 kHz) but smaller than D13COOH's (240/49/53),
      D13COOD's (440/15/20) and the 18O species from ref. 111 (DC18OOH 160/2.6/2.2, DCO18OH
      280/11/13). The SI does not say which reduction any of them used.
    * Isotopic labels: the SI writes "HC18 OOH" / "DC18 OOH" (18O after C = the carbonyl O)
      and "HCO18 OH" / "DCO18 OH" (the hydroxyl O). The rigid-rotor comparison in
      formic_acid.numbers.json ("checks") tells the two apart: swapping them moves A by
      454-677 MHz (0.8-0.9 %), against <= 12 MHz for the drafted sites.
    * The paper contradicts itself on cis/trans: its Fig. 1(c) draws "trans-formic acid" with the
      hydroxyl H anti to C=O, and its text gives "11 and 7 [isotopologues] for the cis and trans
      form" where the SI lists 11 trans and 7 cis. Table 4's values, the SI's data and the cited
      titles all fit the convention used here (trans = H-C-O-H 180 deg, O=C-O-H 0 deg): with
      O=C-O-H at 180 deg the B3LYP/SNSD structure misses A by 13,905 MHz.
    * Two misprints the entry does not use: Table 4's re B3LYP/SNSD r(C-H) reads "1.0000", and
      the SI's HC18OOH Delta B_el(A) is -5.181 against -11.9 to -12.3 for its neighbours.

Atom order: 0 C, 1 O (carbonyl, =O), 2 O (hydroxyl), 3 H (on C), 4 H (on O). trans = the H-C-O-H
    dihedral at 180 deg, i.e. the hydroxyl H syn to C=O (O=C-O-H at 0 deg).
"""

import numpy as np

# ── Masses (u) ───────────────────────────────────────────────────────────────
# Same values as dev/monofluoro_references.py (copied verbatim; M_O18 is the module's older
# value, 1.4e-6 u above NIST, kept as decided in D-156).
M_H, M_D = 1.00782503207, 2.01410177812
M_C12, M_C13 = 12.0, 13.00335483507
M_O16, M_O18 = 15.9949146196, 17.9991610

ELEMS = ["C", "O", "O", "H", "H"]
ATOM_LABELS = ["C", "O=", "O(H)", "H(C)", "H(O)"]
PARENT_MASSES = [M_C12, M_O16, M_O16, M_H, M_H]

# ── Equilibrium structures (Piccardo et al. 2015, Table 4, trans-formic acid) ───────────────────
#: "reSE Literature" (MP2/VTZ, Demaison et al. 2007): (value, uncertainty as printed). Å / deg.
FORMIC_RE_SE = {
    "C-H": (1.0920, 0.0001),          # r(C-H)    1.0920(1)†
    "C=O": (1.1980, 0.0001),          # r(C=O)    1.1980(1)
    "C-O": (1.3406, 0.0001),          # r(C-O)    1.3406(1)
    "O-H": (0.9662, 0.0001),          # r(O-H)    0.9662(1)
    "H-C=O": (125.04, 0.01),          # a(H-C=O)  125.04(1)
    "O-C=O": (124.83, 0.01),          # a(O-C=O)  124.83(1)
    "C-O-H": (106.97, 0.01),          # a(C-O-H)  106.97(1)
}
FORMIC_RE_SE_SIGMA_LEVEL = "not stated by the source"
FORMIC_RE_SE_SOURCE = (
    "r_e^SE (MP2/VTZ corrections), Demaison, Herman & Lievin, J. Chem. Phys. 126, 164305 (2007), "
    "as quoted in Piccardo et al., J. Phys. Chem. A 119, 2058 (2015), Table 4 (trans-formic acid, "
    "'reSE Literature', footnote s): r(C-H) = 1.0920(1), r(C=O) = 1.1980(1), r(C-O) = 1.3406(1), "
    "r(O-H) = 0.9662(1) A, H-C=O = 125.04(1), O-C=O = 124.83(1), C-O-H = 106.97(1) deg; "
    "confidence level not stated")
#: Same row, "reSE B3LYP/SNSD" (this paper's own fit). Comparison only.
FORMIC_RE_SE_B3LYP = {
    "C-H": (1.0918, 0.0003), "C=O": (1.1973, 0.0005), "C-O": (1.3417, 0.0005),
    "O-H": (0.9656, 0.0004), "H-C=O": (125.38, 0.22), "O-C=O": (124.78, 0.01),
    "C-O-H": (106.78, 0.02),
}
PARAM_ORDER = ("C-H", "C=O", "C-O", "O-H", "H-C=O", "O-C=O", "C-O-H")


def formic_geometry_re(r_ch, r_co_d, r_co_s, r_oh, a_hco, a_oco, a_coh):
    """Planar trans-HCOOH in this file's atom order (C, O=, O(H), H(C), H(O)) in the xy plane.

    C at the origin, the carbonyl O on +x. The hydroxyl O at a(O-C=O) from it on +y, the C-H
    at a(H-C=O) on -y (so H-C-O(H) closes the 360 deg round C). The hydroxyl H at a(C-O-H)
    from O(H)->C, on the carbonyl O's side of the C-O(H) line (O=C-O-H = 0 deg: trans-HCOOH).
    """
    def rot(v, deg):
        t = np.radians(deg)
        return np.array([np.cos(t) * v[0] - np.sin(t) * v[1], np.sin(t) * v[0] + np.cos(t) * v[1]])

    c = np.zeros(2)
    o1 = np.array([r_co_d, 0.0])
    o2 = r_co_s * rot(np.array([1.0, 0.0]), +a_oco)
    h1 = r_ch * rot(np.array([1.0, 0.0]), -a_hco)
    u = (c - o2) / np.linalg.norm(c - o2)
    cands = [o2 + r_oh * rot(u, +a_coh), o2 + r_oh * rot(u, -a_coh)]
    h2 = min(cands, key=lambda p: np.linalg.norm(p - o1))      # syn to C=O
    xy = [c, o1, o2, h1, h2]
    return np.array([[p[0], p[1], 0.0] for p in xy])


GEOMETRY_RE = formic_geometry_re(*(FORMIC_RE_SE[k][0] for k in PARAM_ORDER))
GEOMETRY_RE_B3LYP = formic_geometry_re(*(FORMIC_RE_SE_B3LYP[k][0] for k in PARAM_ORDER))

# ── Ground-state constants (Piccardo et al. 2015 SI, Table 2) ────────────────────────────────────
CONSTANTS_KIND = "experimental ground-state A0, B0, C0 as compiled in the SI (reduction not given)"
SIGMA_LEVEL_CONSTANTS = "not stated by the source (printed parenthesised uncertainties)"
#: label, subs {atom index: mass}, (A0, B0, C0) MHz as printed, decimals, the printed
#: parenthesised uncertainty in MHz, and the primary study the SI cites. Parent first.
SPECIES = [
    # SI Table 2 'parent': 77512.229(70)b | 12055.105(12)b | 10416.114(11)b  (ref. 108 Baskakov et al. J. Mol. Struct. 795, 54 (2006))
    {"label": 'trans-HCOOH', "subs": {},
     "abc_mhz": (77512.229, 12055.105, 10416.114), "decimals": (3, 3, 3),
     "measured_sigma_mhz": (0.07, 0.012, 0.011),
     "si_ref": '108 Baskakov et al. J. Mol. Struct. 795, 54 (2006)'},
    # SI Table 2 'H13 COOH': 75580.8793(39)c | 12053.56994(40)c | 10379.0003(35)c  (ref. 109 Winnewisser et al. J. Mol. Spectrosc. 216, 259 (2002))
    {"label": 'H13COOH', "subs": {0: M_C13},
     "abc_mhz": (75580.8793, 12053.56994, 10379.0003), "decimals": (4, 5, 4),
     "measured_sigma_mhz": (0.0039, 0.0004, 0.0035),
     "si_ref": '109 Winnewisser et al. J. Mol. Spectrosc. 216, 259 (2002)'},
    # SI Table 2 'DCOOH': 57709.23401(70)d | 12055.98357(20)d | 9955.61289(19)d  (ref. 110 Baskakov, Lohilahti & Horneman, J. Mol. Spectrosc. 219, 191 (2003))
    {"label": 'DCOOH', "subs": {3: M_D},
     "abc_mhz": (57709.23401, 12055.98357, 9955.61289), "decimals": (5, 5, 5),
     "measured_sigma_mhz": (0.0007, 0.0002, 0.00019),
     "si_ref": '110 Baskakov, Lohilahti & Horneman, J. Mol. Spectrosc. 219, 191 (2003)'},
    # SI Table 2 'D13 COOH': 56787.65(24)e | 12054.043(49)e | 9927.130(53)e  (ref. 111 Baskakov, J. Mol. Spectrosc. 180, 266 (1996))
    {"label": 'D13COOH', "subs": {0: M_C13, 3: M_D},
     "abc_mhz": (56787.65, 12054.043, 9927.13), "decimals": (2, 3, 3),
     "measured_sigma_mhz": (0.24, 0.049, 0.053),
     "si_ref": '111 Baskakov, J. Mol. Spectrosc. 180, 266 (1996)'},
    # SI Table 2 'DC18 OOH': 56979.36(16)e | 11397.9890(26)e | 9482.4113(22)e  (ref. 111 Baskakov, J. Mol. Spectrosc. 180, 266 (1996))
    {"label": 'DC18OOH', "subs": {1: M_O18, 3: M_D},
     "abc_mhz": (56979.36, 11397.989, 9482.4113), "decimals": (2, 4, 4),
     "measured_sigma_mhz": (0.16, 0.0026, 0.0022),
     "si_ref": '111 Baskakov, J. Mol. Spectrosc. 180, 266 (1996)'},
    # SI Table 2 'DCO18 OH': 57440.16(28)e | 11382.628(11)e | 9484.547(13)e  (ref. 111 Baskakov, J. Mol. Spectrosc. 180, 266 (1996))
    {"label": 'DCO18OH', "subs": {2: M_O18, 3: M_D},
     "abc_mhz": (57440.16, 11382.628, 9484.547), "decimals": (2, 3, 3),
     "measured_sigma_mhz": (0.28, 0.011, 0.013),
     "si_ref": '111 Baskakov, J. Mol. Spectrosc. 180, 266 (1996)'},
    # SI Table 2 'HCOOD': 66099.43368(200)f | 11762.55737(28)f | 9969.964321(282)f  (ref. 112 Baskakov, Burger & Jerzembeck, J. Mol. Spectrosc. 193, 33 (1999))
    {"label": 'HCOOD', "subs": {4: M_D},
     "abc_mhz": (66099.43368, 11762.55737, 9969.964321), "decimals": (5, 5, 6),
     "measured_sigma_mhz": (0.002, 0.00028, 0.000282),
     "si_ref": '112 Baskakov, Burger & Jerzembeck, J. Mol. Spectrosc. 193, 33 (1999)'},
    # SI Table 2 'DCOOD': 50816.53186(135)f | 11759.89095(21)f | 9534.172828(207)f  (ref. 112 Baskakov, Burger & Jerzembeck, J. Mol. Spectrosc. 193, 33 (1999))
    {"label": 'DCOOD', "subs": {3: M_D, 4: M_D},
     "abc_mhz": (50816.53186, 11759.89095, 9534.172828), "decimals": (5, 5, 6),
     "measured_sigma_mhz": (0.00135, 0.00021, 0.000207),
     "si_ref": '112 Baskakov, Burger & Jerzembeck, J. Mol. Spectrosc. 193, 33 (1999)'},
    # SI Table 2 'HC18 OOH': 76526.465(15)g | 11397.1065(25)g | 9904.6859(20)g  (ref. 113 Davis, Robiette, Gerry, Bjarnov & Winnewisser, J. Mol. Spectrosc. 81, 93 (1980))
    {"label": 'HC18OOH', "subs": {1: M_O18},
     "abc_mhz": (76526.465, 11397.1065, 9904.6859), "decimals": (3, 4, 4),
     "measured_sigma_mhz": (0.015, 0.0025, 0.002),
     "si_ref": '113 Davis, Robiette, Gerry, Bjarnov & Winnewisser, J. Mol. Spectrosc. 81, 93 (1980)'},
    # SI Table 2 'HCO18 OH': 77201.3076(88)g | 11383.7761(18)g | 9905.9491(12)g  (ref. 113 Davis, Robiette, Gerry, Bjarnov & Winnewisser, J. Mol. Spectrosc. 81, 93 (1980))
    {"label": 'HCO18OH', "subs": {2: M_O18},
     "abc_mhz": (77201.3076, 11383.7761, 9905.9491), "decimals": (4, 4, 4),
     "measured_sigma_mhz": (0.0088, 0.0018, 0.0012),
     "si_ref": '113 Davis, Robiette, Gerry, Bjarnov & Winnewisser, J. Mol. Spectrosc. 81, 93 (1980)'},
    # SI Table 2 'D13 COOD': 50031.88(44)h | 11756.1655(151)h | 9503.6307(195)h  (ref. 114 Baskakov, Dyubko & Sirota, J. Appl. Spectrosc. 54, 424 (1991))
    {"label": 'D13COOD', "subs": {0: M_C13, 3: M_D, 4: M_D},
     "abc_mhz": (50031.88, 11756.1655, 9503.6307), "decimals": (2, 4, 4),
     "measured_sigma_mhz": (0.44, 0.0151, 0.0195),
     "si_ref": '114 Baskakov, Dyubko & Sirota, J. Appl. Spectrosc. 54, 424 (1991)'},
]

# ── Entry, in the shape of dev/monofluoro_references.py ──────────────────────
ENTRY = {
    "key": "formic_acid",
    "name": "trans-Formic acid",
    "formula": "HCOOH",
    "elems": ELEMS,
    "geometry": GEOMETRY_RE,
    "masses": np.array(PARENT_MASSES),
    "species": [{"label": s["label"], "subs": dict(s["subs"]), "abc_mhz": s["abc_mhz"],
                 "decimals": s["decimals"], "measured_sigma_mhz": s["measured_sigma_mhz"]}
                for s in SPECIES],
    "structure_source": FORMIC_RE_SE_SOURCE,
    "structure_type": "r_e",
    "geometry_re_source": FORMIC_RE_SE_SOURCE,
    # Largest bond uncertainty as printed: (1) = 0.1 mA on every bond (level not stated). The
    # method spread (B3LYP- against MP2-corrected, up to 1.1 mA on C-O) is larger: see Doubts.
    "geometry_re_uncertainty_ma": 0.1,
    "constants_source": ("Piccardo et al., J. Phys. Chem. A 119, 2058 (2015), SI Table 2 "
                         "(trans-formic acid), compiled from the primary studies its refs. "
                         "108-114 name; reduction and uncertainty level not given"),
    "bonds": {
        "C-H": [(0, 3)],
        "C=O": [(0, 1)],
        "C-O": [(0, 2)],
        "O-H": [(2, 4)],
    },
    "angles": {
        "H-C=O": [(3, 0, 1)],
        "O-C=O": [(2, 0, 1)],
        "C-O-H": [(0, 2, 4)],
    },
    "alt_geometry_re": GEOMETRY_RE_B3LYP,
    "alt_geometry_re_source": ("Piccardo et al. 2015 Table 4, trans-formic acid, 'reSE "
                               "B3LYP/SNSD' (this paper's own fit)"),
}
