"""Validation-molecule entry: cis-1,3,5-hexatriene, (Z)-C6H8 (C2v, planar, 14 atoms). Standalone; needs only numpy.

The set's first molecule with more than 12 atoms, and its first conjugated polyene chain: three
C=C (terminal and central) joined by two conjugated sp2-sp2 single C-C. Its ground-state
inertial defect is negative (about -0.17 u A^2, below), the signature of low-frequency
out-of-plane (torsional) vibrations in a planar molecule, as acrolein's and maleic anhydride's
are in the set. Every number below is transcribed from a downloaded source;
cis_hexatriene.numbers.json (same folder) gives each one with its table, row, column and exact
text line. The rows were read off the text by a parser (a parser; each row's
printed tokens are quoted above it) and cross-checked against a second extraction (pdftotext -raw).

Source (structure AND constants, ONE compilation)
-------------------------------------------------
Piccardo, Penocchio, Puzzarini, Biczysko & Barone, J. Phys. Chem. A 119, 2058-2082 (2015), doi
10.1021/jp511432m: accepted manuscript https://cris.unibo.it/bitstream/11585/523965/7/Semi-Experimental.pdf
and its SI, read from https://cris.unibo.it/bitstream/11585/523965/8/jp511432m_si_001.pdf (the
'retrieve/handle' SI URL returned a Cloudflare 403 on 2026-12-29). Both are SECONDARY here.

Structure (primary choice, r_e^SE): Table 4, "cis-hexatriene", column "reSE Literature" (footnote
    h: "MP2/VTZ reSE from ref. 91" = Craig, Chen, Fuson, Tian, van Besien, Conrad, Tubergen,
    Rudolph & Demaison, "Microwave Spectra of the Deuterium Isotopologues of cis-Hexatriene and a
    Semiexperimental Equilibrium Structure", J. Phys. Chem. A 117, 9391-9400 (2013), doi
    10.1021/jp311035c; dagger on r(C1=C2): electronic corrections included). Thirteen independent
    parameters of the planar C2v chain: r(C1=C2) 1.33993(28), r(C2-C3) 1.45041(38), r(C3=C4)
    1.34997(87), r(C1-Hcis) 1.08255(35), r(C1-Htrans) 1.07982(28), r(C2-H) 1.08788(37), r(C3-H)
    1.08417(28) A; a(C1=C2-C3) 122.755(38), a(C2-C3=C4) 126.273(19), a(C2=C1-Hcis) 121.017(34),
    a(C2=C1-Htrans) 121.456(37), a(C1-C2-H) 119.320(37), a(C4=C3-H) 118.035(27) deg. Confidence
    level not stated. The same column prints a mean inertial defect of -0.005 u A^2.
Structure (comparison): the same rows' "reSE B3LYP/SNSD" column (this paper's own fit), with
    uncertainties 0.8-2.4 mA on the bonds.
Ground-state constants: SI Table 2, "cis-hexatriene" (RIGHT-hand column of the maleic anhydride /
    cis-hexatriene page, p. 16), 9 species: parent and the three 13C from SI ref. 128 (Suenram,
    Pate, Lesarri, Neill, Shipman, Holmes, Leyden & Craig, J. Phys. Chem. A 113, 1864 (2009)), the
    five deuterium species from SI ref. 129 (Craig et al. 2013, the structure's own paper).
    Reduction and confidence level not given. Eight are scored; D(-C3) is kept as printed and not
    scored (Doubts).

Atom order: 0 C1, 1 C2, 2 C3, 3 C4, 4 C5, 5 C6, 6 H1cis, 7 H1trans, 8 H2, 9 H3, 10 H4, 11 H5,
    12 H6cis, 13 H6trans. Planar (xy), the C2 axis along y bisects C3=C4; C3=C4 is Z (C2 and C5 on
    the same side, +y), both C-C single bonds s-trans (dihedral C1=C2-C3=C4 = 180). H3 sits on the
    other side of the C3=C4 line from C2. 'Hcis' on C1 is cis to C3 across C1=C2 (dihedral
    C3-C2=C1-Hcis = 0), 'Htrans' trans to it: the D species decide it (Doubts). The table's
    a(C1-C2-H) and a(C4=C3-H) name their atoms, so the vertex (C2, C3) is not in doubt.
    Mono-substituted species are put on the C1/C2/C3 end; their C6/C5/C4 images are equivalent.

Doubts (each settled from the numbers where possible, not assumed)
    * D(-C3): printed B0 575.8974(5) and C0 411.9484(6) MHz, against 1475.9-1583.2 /
      1334.9-1429.5 for every other species and 1580.989/1425.3504 for 13C3. A leading '1' is
      missing on both: B0, C0 of 1575.8974 / 1411.9484 would sit -0.516 % / -0.539 % from the rigid
      constants at r_e^SE, as the scored species do (-0.48 to -0.50 / -0.51 to -0.53 %), and would
      agree with the paper's corrected constants at its B3LYP/SNSD structure to +0.13 / +0.13 MHz,
      as the others do (the SI's own -dBvib for this species, 7.350 and 7.008 MHz, are comparable
      to the others' 6.2-6.9). Its printed A0 13512.527(4) agrees with D on C3 (-1.173 %, +0.04 MHz
      against the corrected constant; D on C2 instead: -3.85 %, -383 MHz). Kept as printed and NOT
      scored (NOT_SCORED); the primary (Craig et al. 2013) was not read, so whether the slip is the
      SI's alone is not known.
    * Cis/trans on C1, D2(-C1) and the 13C sites were settled from the numbers
      (checked by the transcription helper). With the entry's reading every scored species
      agrees with the paper's corrected constants at its B3LYP/SNSD structure to 0.26 MHz or
      better. Swapping Dcis(-C1) and Dtrans(-C1) misses A by about 420 MHz (+1.68 / -4.12 % in
      (B0 - Be)/Be). D2(-C1) is 1,1-d2 (both H of C1): -0.10 MHz on A, against 47-434 MHz (in size)
      for the three 1,6-d2 placements. Each 13C put on another carbon misses by 28-200 MHz in its
      worst component; in the heavy-atom shift test the right sites give 0.014-0.030 percentage
      points, every wrong site 1.15 or more (the repository's line: 0.075).
    * The ground-state inertial defect is -0.163 to -0.184 u A^2 over the eight scored species
      (parent -0.166): planar, but negative, as acrolein's and maleic anhydride's are; the
      repository's planar-molecule test (0.01 < defect < 0.2) would need a branch for it.
    * Uncertainty: the printed (87) on r(C3=C4) is 0.87 mA, level not stated. Read at 1-sigma it is
      above the set's 0.5 mA bar (RE_REFERENCE_MAX_UNCERTAINTY_MA); only if it is 2-sigma does it
      pass (0.435 mA). The B3LYP/SNSD-corrected r_e^SE differs by +1.9 mA on C1=C2 (1.3418), +0.6
      on C2-C3, +0.9 on C3=C4, and -2.9 mA on C3-H (1.0813; the paper: "The largest discrepancy
      (about 0.0028 Å) is observed for the C3-H bond length"), against printed 0.28-0.87 mA: the
      correction method, not the data, sets the error here too, and by more than the 1.1-1.3 mA
      dev/validation_references.py records for formic acid and aziridine.
    * The primary's abstract (Europe PMC record, PMID 23237234; the paper itself not read) says the
      MP2-corrected structure "is improved by the mixed estimation method", in which "internal
      coordinates from good-quality quantum chemical calculations (with appropriate
      uncertainties) are fit simultaneously with moments of inertia". Footnote h does not say
      whether the quoted column is that mixed-estimation fit or the plain SE fit, so part of the
      reference may rest on ab initio predicates: a score on it is not purely against data. The
      abstract's H2...H5 contact (a six-membered H2-C2-C3=C4-C5-H5 ring) is 2.119 A in the
      rebuilt geometry, consistent with the atom placement above.
    * The A rotational constants carry large vibrational corrections (-dBvib 157-191 MHz, about
      1.2-1.3 % of A0), the B and C ones 0.4-0.5 %: (B0 - Be)/Be at r_e^SE is A -1.23 to -1.30 %,
      B -0.48 to -0.50 %, C -0.51 to -0.53 % over the eight scored species.
"""

import numpy as np

# ── Masses (u) ───────────────────────────────────────────────────────────────
# Copied from dev/monofluoro_references.py (module constants):
M_H, M_D = 1.00782503207, 2.01410177812
M_C12, M_C13 = 12.0, 13.00335483507

ELEMS = ["C"] * 6 + ["H"] * 8
ATOM_LABELS = ["C1", "C2", "C3", "C4", "C5", "C6", "H1cis", "H1trans", "H2", "H3", "H4", "H5",
               "H6cis", "H6trans"]
PARENT_MASSES = [M_C12] * 6 + [M_H] * 8

# ── Equilibrium structures (Piccardo et al. 2015, Table 4, cis-hexatriene) ──────────────────────
#: "reSE Literature" (MP2/VTZ, Craig et al. 2013): (value, uncertainty as printed).
CIS_HEXATRIENE_RE_SE = {
    "C1=C2": (1.33993, 0.00028),        # r(C1=C2)          1.33993(28)†
    "C2-C3": (1.45041, 0.00038),        # r(C2-C3)          1.45041(38)
    "C3=C4": (1.34997, 0.00087),        # r(C3=C4)          1.34997(87)
    "C1-Hcis": (1.08255, 0.00035),      # r(C1-Hcis)        1.08255(35)
    "C1-Htrans": (1.07982, 0.00028),    # r(C1-Htrans)      1.07982(28)
    "C2-H": (1.08788, 0.00037),         # r(C2-H)           1.08788(37)
    "C3-H": (1.08417, 0.00028),         # r(C3-H)           1.08417(28)
    "C1=C2-C3": (122.755, 0.038),       # a(C1=C2-C3)     122.755(38)
    "C2-C3=C4": (126.273, 0.019),       # a(C2-C3=C4)     126.273(19)
    "C2=C1-Hcis": (121.017, 0.034),     # a(C2=C1-Hcis)   121.017(34)
    "C2=C1-Htrans": (121.456, 0.037),   # a(C2=C1-Htrans) 121.456(37)
    "C1-C2-H": (119.320, 0.037),        # a(C1-C2-H)      119.320(37)
    "C4=C3-H": (118.035, 0.027),        # a(C4=C3-H)      118.035(27)
}
CIS_HEXATRIENE_RE_SE_SIGMA_LEVEL = "not stated by the source"
CIS_HEXATRIENE_RE_SE_SOURCE = (
    "r_e^SE (MP2/VTZ corrections), Craig et al., J. Phys. Chem. A 117, 9391 (2013), as quoted in "
    "Piccardo et al., J. Phys. Chem. A 119, 2058 (2015), Table 4 (cis-hexatriene, 'reSE "
    "Literature', footnote h): r(C1=C2) = 1.33993(28), r(C2-C3) = 1.45041(38), r(C3=C4) = "
    "1.34997(87), r(C1-Hcis) = 1.08255(35), r(C1-Htrans) = 1.07982(28), r(C2-H) = 1.08788(37), "
    "r(C3-H) = 1.08417(28) A, C1=C2-C3 = 122.755(38), C2-C3=C4 = 126.273(19), C2=C1-Hcis = "
    "121.017(34), C2=C1-Htrans = 121.456(37), C1-C2-H = 119.320(37), C4=C3-H = 118.035(27) deg; "
    "confidence level not stated")
#: Same rows, "reSE B3LYP/SNSD" (this paper's own fit). Comparison only.
CIS_HEXATRIENE_RE_SE_B3LYP = {
    "C1=C2": (1.3418, 0.0008), "C2-C3": (1.4510, 0.0017), "C3=C4": (1.3509, 0.0024),
    "C1-Hcis": (1.0815, 0.0022), "C1-Htrans": (1.0800, 0.0018), "C2-H": (1.0866, 0.0019),
    "C3-H": (1.0813, 0.0010), "C1=C2-C3": (122.59, 0.21), "C2-C3=C4": (126.23, 0.06),
    "C2=C1-Hcis": (121.05, 0.22), "C2=C1-Htrans": (121.38, 0.23), "C1-C2-H": (119.51, 0.22),
    "C4=C3-H": (117.48, 0.14),
}
PARAM_ORDER = ("C1=C2", "C2-C3", "C3=C4", "C1-Hcis", "C1-Htrans", "C2-H", "C3-H", "C1=C2-C3",
               "C2-C3=C4", "C2=C1-Hcis", "C2=C1-Htrans", "C1-C2-H", "C4=C3-H")


def _zmat(a, b, c, r, ang, dih):
    """Atom d with |c-d| = r, angle b-c-d = ang and dihedral a-b-c-d = dih (deg)."""
    bc = (c - b) / np.linalg.norm(c - b)
    n = np.cross(b - a, bc)
    n /= np.linalg.norm(n)
    m = np.cross(n, bc)
    th, ph = np.radians(ang), np.radians(dih)
    return c + r * (-np.cos(th) * bc + np.sin(th) * (np.cos(ph) * m + np.sin(ph) * n))


def cis_hexatriene_geometry_re(r12, r23, r34, r1hc, r1ht, r2h, r3h, a123, a234, a21hc, a21ht,
                               a12h, a43h):
    """cis-Hexatriene (C2v) in the atom order C1..C6, H1cis, H1trans, H2, H3, H4, H5, H6cis, H6trans.

    C3=C4 along x centred on the origin, the molecule in the xy plane, C2 and C5 on +y. Every
    dihedral is 0 or 180: C1=C2-C3=C4 = 180 (s-trans); H2 on the other side of C1=C2 from C3
    (dihedral C3-C1-C2-H = 180, so C3-C2-H = 360 - a123 - a12h); H3 on the other side of C3=C4
    from C2 (dihedral C2-C4-C3-H = 180); Hcis/Htrans at dihedral C3-C2=C1-H = 0/180. The C4..C6 end
    is the x -> -x mirror image of the C3..C1 end.
    """
    c3 = np.array([-r34 / 2, 0.0, 0.0])
    c4 = -c3
    t = np.radians(a234)
    c2 = c3 + r23 * np.array([np.cos(t), np.sin(t), 0.0])    # angle C2-C3=C4 at C3, C4 on +x
    c1 = _zmat(c4, c3, c2, r12, a123, 180.0)
    h3 = _zmat(c2, c4, c3, r3h, a43h, 180.0)
    h2 = _zmat(c3, c1, c2, r2h, a12h, 180.0)
    h1c = _zmat(c3, c2, c1, r1hc, a21hc, 0.0)
    h1t = _zmat(c3, c2, c1, r1ht, a21ht, 180.0)
    mx = np.array([-1.0, 1.0, 1.0])
    x = np.array([c1, c2, c3, c4, c2 * mx, c1 * mx, h1c, h1t, h2, h3, h3 * mx, h2 * mx,
                  h1c * mx, h1t * mx])
    x[:, 2] = 0.0          # planar by construction; removes rounding in z
    return x


#: Dihedrals the bond and angle lists cannot hold (name, atom indices), for the checks.
CHECK_DIHEDRALS = [("C1=C2-C3=C4", (0, 1, 2, 3)), ("C2-C3=C4-C5", (1, 2, 3, 4)),
                   ("C3-C2=C1-Hcis", (2, 1, 0, 6)), ("C3-C2=C1-Htrans", (2, 1, 0, 7)),
                   ("C3-C1-C2-H2", (2, 0, 1, 8)), ("C2-C4-C3-H3", (1, 3, 2, 9))]

GEOMETRY_RE = cis_hexatriene_geometry_re(*(CIS_HEXATRIENE_RE_SE[k][0] for k in PARAM_ORDER))
GEOMETRY_RE_B3LYP = cis_hexatriene_geometry_re(*(CIS_HEXATRIENE_RE_SE_B3LYP[k][0] for k in PARAM_ORDER))

# ── Ground-state constants (Piccardo et al. 2015 SI, Table 2) ────────────────────────────────────
CONSTANTS_KIND = "experimental ground-state A0, B0, C0 as compiled in the SI (reduction not given)"
SIGMA_LEVEL_CONSTANTS = "not stated by the source (printed parenthesised uncertainties)"
_REF128 = ("128 Suenram, Pate, Lesarri, Neill, Shipman, Holmes, Leyden & Craig, J. Phys. Chem. A "
           "113, 1864 (2009)")
_REF129 = "129 Craig et al., J. Phys. Chem. A 117, 9391 (2013)"
#: label (as the SI prints it), subs {atom index: mass}, (A0, B0, C0) MHz as printed, decimals,
#: the printed parenthesised uncertainty in MHz, and the primary study the SI cites. Parent first.
SPECIES = [
    # SI Table 2 'parent': 14651.2292(7)d | 1583.1814(1)d | 1429.4619(1)d
    {"label": "parent", "subs": {},
     "abc_mhz": (14651.2292, 1583.1814, 1429.4619), "decimals": (4, 4, 4),
     "measured_sigma_mhz": (0.0007, 0.0001, 0.0001), "si_ref": _REF128},
    # SI Table 2 '13 C1': 14606.201(1)d | 1543.538(1)d | 1396.6539(4)d
    {"label": "13C1", "subs": {0: M_C13},
     "abc_mhz": (14606.201, 1543.538, 1396.6539), "decimals": (3, 3, 4),
     "measured_sigma_mhz": (0.001, 0.001, 0.0004), "si_ref": _REF128},
    # SI Table 2 '13 C2': 14581.503(1)d | 1571.686(1)d | 1419.4331(4)d
    {"label": "13C2", "subs": {1: M_C13},
     "abc_mhz": (14581.503, 1571.686, 1419.4331), "decimals": (3, 3, 4),
     "measured_sigma_mhz": (0.001, 0.001, 0.0004), "si_ref": _REF128},
    # SI Table 2 '13 C3': 14411.130(3)d | 1580.989(1)d | 1425.3504(7)d
    {"label": "13C3", "subs": {2: M_C13},
     "abc_mhz": (14411.130, 1580.989, 1425.3504), "decimals": (3, 3, 4),
     "measured_sigma_mhz": (0.003, 0.001, 0.0007), "si_ref": _REF128},
    # SI Table 2 'D2 (-C1)': 13898.545(3)e | 1475.897(1)e | 1334.859(1)e  (1,1-d2)
    {"label": "D2(-C1)", "subs": {6: M_D, 7: M_D},
     "abc_mhz": (13898.545, 1475.897, 1334.859), "decimals": (3, 3, 3),
     "measured_sigma_mhz": (0.003, 0.001, 0.001), "si_ref": _REF129},
    # SI Table 2 'Dtrans (-C1)': 14072.587(2)e | 1524.966(2)e | 1376.482(1)e
    {"label": "Dtrans(-C1)", "subs": {7: M_D},
     "abc_mhz": (14072.587, 1524.966, 1376.482), "decimals": (3, 3, 3),
     "measured_sigma_mhz": (0.002, 0.002, 0.001), "si_ref": _REF129},
    # SI Table 2 'Dcis (-C1)': 14494.602(5)e | 1528.795(4)e | 1383.628(3)e
    {"label": "Dcis(-C1)", "subs": {6: M_D},
     "abc_mhz": (14494.602, 1528.795, 1383.628), "decimals": (3, 3, 3),
     "measured_sigma_mhz": (0.005, 0.004, 0.003), "si_ref": _REF129},
    # SI Table 2 'D(-C2)': 13871.177(2)e | 1577.942(1)e | 1417.502(1)e
    {"label": "D(-C2)", "subs": {8: M_D},
     "abc_mhz": (13871.177, 1577.942, 1417.502), "decimals": (3, 3, 3),
     "measured_sigma_mhz": (0.002, 0.001, 0.001), "si_ref": _REF129},
    # SI Table 2 'D(-C3)': 13512.527(4)e | 575.8974(5)e | 411.9484(6)e
    # B0 and C0 lack their leading '1' (see Doubts); NOT scored
    {"label": "D(-C3)", "subs": {9: M_D},
     "abc_mhz": (13512.527, 575.8974, 411.9484), "decimals": (3, 4, 4),
     "measured_sigma_mhz": (0.004, 0.0005, 0.0006), "si_ref": _REF129},
]
#: Kept as printed, not scored (Doubts: its printed B0 and C0 are short of a leading digit).
NOT_SCORED = ("D(-C3)",)

# ── Entry, in the shape of dev/monofluoro_references.py ──────────────────────
ENTRY = {
    "key": "cis_hexatriene",
    "name": "cis-1,3,5-Hexatriene",
    "formula": "(Z)-C6H8",
    "elems": ELEMS,
    "geometry": GEOMETRY_RE,
    "masses": np.array(PARENT_MASSES),
    "species": [{"label": s["label"], "subs": dict(s["subs"]), "abc_mhz": s["abc_mhz"],
                 "decimals": s["decimals"], "measured_sigma_mhz": s["measured_sigma_mhz"]}
                for s in SPECIES],
    "structure_source": CIS_HEXATRIENE_RE_SE_SOURCE,
    "structure_type": "r_e",
    "geometry_re_source": CIS_HEXATRIENE_RE_SE_SOURCE,
    # Largest bond uncertainty as printed: 0.87 mA (C3=C4); level not stated. At 1-sigma it is
    # above RE_REFERENCE_MAX_UNCERTAINTY_MA (0.5): see Doubts.
    "geometry_re_uncertainty_ma": 0.87,
    "constants_source": ("Piccardo et al., J. Phys. Chem. A 119, 2058 (2015), SI Table 2 "
                         "(cis-hexatriene), compiled from Suenram et al. 2009 (parent, 13C) and "
                         "Craig et al. 2013 (D); reduction and uncertainty level not given"),
    "bonds": {
        "C1=C2": [(0, 1), (5, 4)],
        "C2-C3": [(1, 2), (4, 3)],
        "C3=C4": [(2, 3)],
        "C1-Hcis": [(0, 6), (5, 12)],
        "C1-Htrans": [(0, 7), (5, 13)],
        "C2-H": [(1, 8), (4, 11)],
        "C3-H": [(2, 9), (3, 10)],
    },
    "angles": {
        "C1=C2-C3": [(0, 1, 2), (5, 4, 3)],
        "C2-C3=C4": [(1, 2, 3), (4, 3, 2)],
        "C2=C1-Hcis": [(1, 0, 6), (4, 5, 12)],
        "C2=C1-Htrans": [(1, 0, 7), (4, 5, 13)],
        "C1-C2-H": [(0, 1, 8), (5, 4, 11)],
        "C4=C3-H": [(3, 2, 9), (2, 3, 10)],
    },
    "alt_geometry_re": GEOMETRY_RE_B3LYP,
    "alt_geometry_re_source": ("Piccardo et al. 2015 Table 4, cis-hexatriene, 'reSE B3LYP/SNSD' "
                               "(this paper's own fit)"),
}
