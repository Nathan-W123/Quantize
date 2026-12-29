"""Validation-molecule entry: dimethyl ether, (CH3)2O (C2v, 9 atoms). Standalone; needs only numpy.

The held-out set's first molecule with internal rotors: two methyl tops on one oxygen ("the
simplest molecule with two internal rotors", Piccardo et al. 2015, p. 29), and its first sp3 C-O
bond and methyl C-H. (Two calibration molecules in dev/monofluoro_references.py, acetyl fluoride
and fluoroethane, carry a methyl group; no held-out molecule does.) Every number below is
transcribed from a downloaded source; dimethyl_ether.numbers.json (same folder) gives each one with
its table, row, column and exact text line. The rows were read off the text by a parser
(a parser; each row's printed tokens are quoted above it) and cross-checked against
a second extraction (pdftotext -raw).

Source (structure AND constants, ONE compilation)
-------------------------------------------------
Piccardo, Penocchio, Puzzarini, Biczysko & Barone, J. Phys. Chem. A 119, 2058-2082 (2015), doi
10.1021/jp511432m: accepted manuscript https://cris.unibo.it/bitstream/11585/523965/7/Semi-Experimental.pdf
and its SI, read from https://cris.unibo.it/bitstream/11585/523965/8/jp511432m_si_001.pdf (the
'retrieve/handle/11585/523965/878907/jp511432m_si_001.pdf' URL the aziridine entry cites returned a
Cloudflare 403 on 2026-12-29; the bitstream URL serves the same 35-page SI). Both are SECONDARY for
these numbers.

Structure (primary choice, r_e^SE): Table 4, "dimethyl ether", column "reSE Literature" (footnote
    r: "MP2/VTZ reSE from ref. 90" = Vogt, Demaison, Vogt & Rudolph, "Why it is sometimes difficult
    to determine the accurate position of a hydrogen atom by the semiexperimental method: Structure
    of molecules containing the OH or the CH3 group", J. Comput. Chem. 35, 2333-2342 (2014), doi
    10.1002/jcc.23758; dagger on r(C-O): electronic corrections included). Seven independent
    parameters (the text: "completely defined by 7 geometrical parameters"): r(C-O) 1.40660(2),
    r(C-Hplane) 1.0865(2), r(C-Hout) 1.09506(7) A; C-O-C 111.100(3), O-C-Hplane 107.515(14),
    O-C-Hout 111.191(3), dihedral C-O-C-Hout 60.542(6) deg. The table prints the three angles as
    "r(C-O-C)", "r(O-C-Hplane)", "r(O-C-Hout)" (degrees, an 'r' for 'a' slip); kept as printed in
    the json. Confidence level not stated. Hplane is antiperiplanar to the other carbon (text:
    "characterized by antiperiplanar arrangement of both the C-O-C-Hplane moieties"), so
    d(C-O-C-Hplane) = 180 by symmetry.
Structure (comparison): the same rows' "reSE B3LYP/SNSD" column (this paper's own fit; its
    printed (1)/(2) is a floor: footnote a rounds smaller uncertainties up to 1e-4 A / 1e-2 deg).
Ground-state constants: SI Table 2, "dimethyl ether" (LEFT-hand column of the dimethyl ether /
    aziridine page, p. 15), 17 species, all from SI ref. 120 (Niide & Hayashi, J. Mol. Spectrosc.
    220, 65-79 (2003)). Reduction, confidence level and the treatment of the torsional splittings
    are not given in the documents read. All 17 are scored (no inconsistency found; see Doubts).

Atom order: 0 O, 1 C1, 2 C2, 3 H1p, 4 H1o+, 5 H1o-, 6 H2p, 7 H2o+, 8 H2o-. The heavy atoms lie in
    the xy plane (one mirror plane), the C2 axis bisects C1-O-C2. Hp ('plane', the SI's subscript
    p, "in plane") lies in the C-O-C plane, anti to the other carbon; Ho ('out', the SI's
    subscript o, "out of plane") are the two others, at dihedral C(other)-O-C-Ho = +-60.542 deg.
    The two Ho of one methyl are mirror images, so a single D on either gives the same constants.
    Species labels follow the SI's text with its line breaks removed; where a methyl carries D
    and the other does not, the D-bearing methyl is put on C1 (indices 3-5), except in the
    CD3OCH2X species where the CD3 is put on C2 (6-8) and the partly deuterated methyl on C1.

Doubts (each settled from the numbers where possible, not assumed)
    * The p/o labels and the 13C sites were checked from the numbers, not assumed
      (the checks are summarised here). With the reading above, (B0 - Be)/Be at r_e^SE is A -0.30 to
      -0.61 %, B -1.27 to -1.52 %, C -1.15 to -1.35 % over all 17 species, every one negative.
      Against the paper's own corrected constants (Be^SE = B0 + (SI -dBvib) - (SI dBel), its Eqs.
      (1)-(2)) at its B3LYP/SNSD structure, B and C agree within 1.32 MHz and A within 6.9 MHz:
      -6.6 to -6.9 for the three all-CH3 species, at most 1.6 in size once a methyl is CD3 (the
      B3LYP vibrational correction to A is least good for the light methyl; no label depends on
      it). Swapping p and o in any of the eight partly deuterated species misses A by 1900-3600 MHz
      against the corrected constants (6.7-9.7 % in (B0 - Be)/Be); putting the 13C of 13CH3OCD3 or
      CH3O13CD3 on the other carbon misses by 48-56 MHz on every axis.
    * B0 - Be is large here: (B0 - Be)/Be at r_e^SE reaches -1.516 % on B (the parent; -1.499 for
      18O, -1.505 for 13C), beyond the "0.2-1.2%" the repository test's comment gives for the set
      and just outside the |1.5 %| line of
      dev/tests/test_validation_references.py::test_every_species_sits_just_off_its_rigid_constants.
      The SI's own -dBvib column says the same (B: 152.569 MHz on 10056.509, 1.52 %): it is the
      vibrational correction of a molecule with two methyl torsions, not a transcription slip.
    * Heavy-atom isotope-shift test (the repository's quantity): 18O 0.0709, 13C 0.0502 percentage
      points, both under its 0.075 line but 18O above the set's previous largest right site
      (0.063, H2C18O). The A shift carries it (observed -1615.8, rigid -1643.3 MHz); there is no
      wrong site to confuse it with (one O, two equivalent C).
    * Methyl internal rotation: the ground-state constants of a two-top molecule depend on how the
      torsional substates were fitted; the primary (Niide & Hayashi 2003) was not read, so which
      substate or average these constants are is not known here.
    * The cited primary's title is about the difficulty of locating CH3 hydrogens by the SE
      method; its text was not read (Wiley, not open). Its abstract (Europe PMC record, PMID
      25327903) says the SE method "in some cases ... cannot determine accurately the position of
      the hydrogen" in molecules with an OH or CH3 group, and that "the mixed regression method is
      often an easy way to circumvent this difficulty"; whether the quoted DME column is a plain or
      a mixed-regression fit is not stated in the documents read. The B3LYP/SNSD-corrected r_e^SE
      differs from the MP2-corrected one by +0.80 mA on C-O (1.4074), -1.0 on C-Hplane (1.0855),
      -0.16 on C-Hout (1.0949), against printed 0.02-0.2 mA: as for formic acid and aziridine, the
      correction method, not the data, sets the error.
"""

import numpy as np

# ── Masses (u) ───────────────────────────────────────────────────────────────
# Copied from dev/monofluoro_references.py (module constants; M_O18 as decided in D-156):
M_H, M_D = 1.00782503207, 2.01410177812
M_C12, M_C13 = 12.0, 13.00335483507
M_O16, M_O18 = 15.9949146196, 17.9991610

ELEMS = ["O", "C", "C", "H", "H", "H", "H", "H", "H"]
ATOM_LABELS = ["O", "C1", "C2", "H1p", "H1o+", "H1o-", "H2p", "H2o+", "H2o-"]
PARENT_MASSES = [M_O16, M_C12, M_C12, M_H, M_H, M_H, M_H, M_H, M_H]

# ── Equilibrium structures (Piccardo et al. 2015, Table 4, dimethyl ether) ──────────────────────
#: "reSE Literature" (MP2/VTZ, Vogt, Demaison, Vogt & Rudolph 2014): (value, uncertainty as printed).
DIMETHYL_ETHER_RE_SE = {
    "C-O": (1.40660, 0.00002),          # r(C-O)            1.40660(2)†
    "C-Hplane": (1.0865, 0.0002),       # r(C-Hplane)       1.0865(2)
    "C-Hout": (1.09506, 0.00007),       # r(C-Hout)         1.09506(7)
    "C-O-C": (111.100, 0.003),          # "r(C-O-C)"      111.100(3)
    "O-C-Hplane": (107.515, 0.014),     # "r(O-C-Hplane)" 107.515(14)
    "O-C-Hout": (111.191, 0.003),       # "r(O-C-Hout)"   111.191(3)
    "C-O-C-Hout": (60.542, 0.006),      # d(C-O-C-Hout)    60.542(6)
}
DIMETHYL_ETHER_RE_SE_SIGMA_LEVEL = "not stated by the source"
DIMETHYL_ETHER_RE_SE_SOURCE = (
    "r_e^SE (MP2/VTZ corrections), Vogt, Demaison, Vogt & Rudolph, J. Comput. Chem. 35, 2333 "
    "(2014), as quoted in Piccardo et al., J. Phys. Chem. A 119, 2058 (2015), Table 4 (dimethyl "
    "ether, 'reSE Literature', footnote r): r(C-O) = 1.40660(2), r(C-Hplane) = 1.0865(2), "
    "r(C-Hout) = 1.09506(7) A, C-O-C = 111.100(3), O-C-Hplane = 107.515(14), O-C-Hout = "
    "111.191(3), dihedral C-O-C-Hout = 60.542(6) deg; confidence level not stated")
#: Same rows, "reSE B3LYP/SNSD" (this paper's own fit). Comparison only.
DIMETHYL_ETHER_RE_SE_B3LYP = {
    "C-O": (1.4074, 0.0001), "C-Hplane": (1.0855, 0.0002), "C-Hout": (1.0949, 0.0001),
    "C-O-C": (111.06, 0.01), "O-C-Hplane": (107.50, 0.02), "O-C-Hout": (111.12, 0.01),
    "C-O-C-Hout": (60.52, 0.01),
}
PARAM_ORDER = ("C-O", "C-Hplane", "C-Hout", "C-O-C", "O-C-Hplane", "O-C-Hout", "C-O-C-Hout")


def _zmat(a, b, c, r, ang, dih):
    """Atom d with |c-d| = r, angle b-c-d = ang and dihedral a-b-c-d = dih (deg)."""
    bc = (c - b) / np.linalg.norm(c - b)
    n = np.cross(b - a, bc)
    n /= np.linalg.norm(n)
    m = np.cross(n, bc)
    th, ph = np.radians(ang), np.radians(dih)
    return c + r * (-np.cos(th) * bc + np.sin(th) * (np.cos(ph) * m + np.sin(ph) * n))


def dimethyl_ether_geometry_re(r_co, r_chp, r_cho, a_coc, a_ochp, a_ocho, d_cocho):
    """Dimethyl ether (C2v) in the atom order O, C1, C2, H1p, H1o+, H1o-, H2p, H2o+, H2o- (Å, deg).

    O at the origin, C1 on +x, C2 in the xy plane at a(C-O-C) from C1 (+y side). Hp: r(C-Hp),
    a(O-C-Hp), dihedral C(other)-O-C-Hp = 180. Ho+/-: r(C-Ho), a(O-C-Ho), dihedral
    C(other)-O-C-Ho = +/-d. C2's hydrogens are built the same way from C1, which makes them the
    C2-axis images of C1's (a proper rotation keeps dihedral signs).
    """
    o = np.zeros(3)
    c1 = np.array([r_co, 0.0, 0.0])
    t = np.radians(a_coc)
    c2 = r_co * np.array([np.cos(t), np.sin(t), 0.0])
    h1p = _zmat(c2, o, c1, r_chp, a_ochp, 180.0)
    h1a = _zmat(c2, o, c1, r_cho, a_ocho, +d_cocho)
    h1b = _zmat(c2, o, c1, r_cho, a_ocho, -d_cocho)
    h2p = _zmat(c1, o, c2, r_chp, a_ochp, 180.0)
    h2a = _zmat(c1, o, c2, r_cho, a_ocho, +d_cocho)
    h2b = _zmat(c1, o, c2, r_cho, a_ocho, -d_cocho)
    return np.array([o, c1, c2, h1p, h1a, h1b, h2p, h2a, h2b])


#: Dihedrals the bond and angle lists cannot hold (name, atom indices), for the checks.
CHECK_DIHEDRALS = [("C2-O-C1-H1p", (2, 0, 1, 3)), ("C2-O-C1-H1o+", (2, 0, 1, 4)),
                   ("C2-O-C1-H1o-", (2, 0, 1, 5)), ("C1-O-C2-H2p", (1, 0, 2, 6)),
                   ("C1-O-C2-H2o+", (1, 0, 2, 7)), ("C1-O-C2-H2o-", (1, 0, 2, 8))]

GEOMETRY_RE = dimethyl_ether_geometry_re(*(DIMETHYL_ETHER_RE_SE[k][0] for k in PARAM_ORDER))
GEOMETRY_RE_B3LYP = dimethyl_ether_geometry_re(*(DIMETHYL_ETHER_RE_SE_B3LYP[k][0] for k in PARAM_ORDER))

# ── Ground-state constants (Piccardo et al. 2015 SI, Table 2) ────────────────────────────────────
CONSTANTS_KIND = "experimental ground-state A0, B0, C0 as compiled in the SI (reduction not given)"
SIGMA_LEVEL_CONSTANTS = "not stated by the source (printed parenthesised uncertainties)"
_REF120 = "120 Niide & Hayashi, J. Mol. Spectrosc. 220, 65 (2003)"
#: label (the SI's, line breaks removed), subs {atom index: mass}, (A0, B0, C0) MHz as printed,
#: decimals, the printed parenthesised uncertainty in MHz, and the primary study the SI cites.
SPECIES = [
    # SI Table 2 'parent': 38788.162(25)a | 10056.509(6)a | 8886.804(5)a
    {"label": "parent", "subs": {},
     "abc_mhz": (38788.162, 10056.509, 8886.804), "decimals": (3, 3, 3),
     "measured_sigma_mhz": (0.025, 0.006, 0.005), "si_ref": _REF120},
    # SI Table 2 '(CH3 )18 / 2 O': 37172.343(19)a | 10058.257(5)a | 8799.546(4)a
    {"label": "(CH3)2-18O", "subs": {0: M_O18},
     "abc_mhz": (37172.343, 10058.257, 8799.546), "decimals": (3, 3, 3),
     "measured_sigma_mhz": (0.019, 0.005, 0.004), "si_ref": _REF120},
    # SI Table 2 '13 CH OCH / 3 3': 38615.722(21)a | 9795.652(5)a | 8673.639(5)a
    {"label": "13CH3OCH3", "subs": {1: M_C13},
     "abc_mhz": (38615.722, 9795.652, 8673.639), "decimals": (3, 3, 3),
     "measured_sigma_mhz": (0.021, 0.005, 0.005), "si_ref": _REF120},
    # SI Table 2 'CH3 OCH2 Dp': 38281.541(38)a | 9309.206(10)a | 8277.943(8)a
    {"label": "CH3OCH2Dp", "subs": {3: M_D},
     "abc_mhz": (38281.541, 9309.206, 8277.943), "decimals": (3, 3, 3),
     "measured_sigma_mhz": (0.038, 0.010, 0.008), "si_ref": _REF120},
    # SI Table 2 'CH3 OCH2 Do': 34764.242(38)a | 9642.43(10)a | 8537.205(8)a
    {"label": "CH3OCH2Do", "subs": {4: M_D},
     "abc_mhz": (34764.242, 9642.43, 8537.205), "decimals": (3, 2, 3),
     "measured_sigma_mhz": (0.038, 0.10, 0.008), "si_ref": _REF120},
    # SI Table 2 'CH3 OCD2 Hp': 31492.884(32)a | 9226.434(8)a | 8256.869(7)a  (H in plane: D on both Ho)
    {"label": "CH3OCD2Hp", "subs": {4: M_D, 5: M_D},
     "abc_mhz": (31492.884, 9226.434, 8256.869), "decimals": (3, 3, 3),
     "measured_sigma_mhz": (0.032, 0.008, 0.007), "si_ref": _REF120},
    # SI Table 2 'CH3 OCD2 Ho': 34199.914(32)a | 8976.858(8)a | 7984.112(7)a  (H out of plane: D on Hp, one Ho)
    {"label": "CH3OCD2Ho", "subs": {3: M_D, 4: M_D},
     "abc_mhz": (34199.914, 8976.858, 7984.112), "decimals": (3, 3, 3),
     "measured_sigma_mhz": (0.032, 0.008, 0.007), "si_ref": _REF120},
    # SI Table 2 'CH3 OCD3': 30912.357(24)a | 8635.549(6)a | 7747.481(6)a
    {"label": "CH3OCD3", "subs": {3: M_D, 4: M_D, 5: M_D},
     "abc_mhz": (30912.357, 8635.549, 7747.481), "decimals": (3, 3, 3),
     "measured_sigma_mhz": (0.024, 0.006, 0.006), "si_ref": _REF120},
    # SI Table 2 '13 CH OCD / 3 3': 30795.899(34)a | 8414.195(9)a | 7561.704(8)a  (13C on the CH3 carbon)
    {"label": "13CH3OCD3", "subs": {2: M_C13, 3: M_D, 4: M_D, 5: M_D},
     "abc_mhz": (30795.899, 8414.195, 7561.704), "decimals": (3, 3, 3),
     "measured_sigma_mhz": (0.034, 0.009, 0.008), "si_ref": _REF120},
    # SI Table 2 'CH18 / 3 OCD3': 29779.220(32)a | 8633.634(8)a | 7672.081(7)a
    {"label": "CH3-18O-CD3", "subs": {0: M_O18, 3: M_D, 4: M_D, 5: M_D},
     "abc_mhz": (29779.220, 8633.634, 7672.081), "decimals": (3, 3, 3),
     "measured_sigma_mhz": (0.032, 0.008, 0.007), "si_ref": _REF120},
    # SI Table 2 'CH3 O13 CD3': 30847.90(45)a | 8469.347(11)a | 7609.406(9)a  (13C on the CD3 carbon)
    {"label": "CH3O13CD3", "subs": {1: M_C13, 3: M_D, 4: M_D, 5: M_D},
     "abc_mhz": (30847.90, 8469.347, 7609.406), "decimals": (2, 3, 3),
     "measured_sigma_mhz": (0.45, 0.011, 0.009), "si_ref": _REF120},
    # SI Table 2 '(CD3 )2 O': 25696.425(10)a | 7483.852(3)a | 6798.089(2)a
    {"label": "(CD3)2O", "subs": {3: M_D, 4: M_D, 5: M_D, 6: M_D, 7: M_D, 8: M_D},
     "abc_mhz": (25696.425, 7483.852, 6798.089), "decimals": (3, 3, 3),
     "measured_sigma_mhz": (0.010, 0.003, 0.002), "si_ref": _REF120},
    # SI Table 2 'CD3 OCH2 Dp': 30632.923(36)a | 8024.522(12)a | 7239.067(8)a
    {"label": "CD3OCH2Dp", "subs": {3: M_D, 6: M_D, 7: M_D, 8: M_D},
     "abc_mhz": (30632.923, 8024.522, 7239.067), "decimals": (3, 3, 3),
     "measured_sigma_mhz": (0.036, 0.012, 0.008), "si_ref": _REF120},
    # SI Table 2 'CD3 OCH2 Do': 28274.150(33)a | 8306.515(10)a | 7460.470(7)a
    {"label": "CD3OCH2Do", "subs": {4: M_D, 6: M_D, 7: M_D, 8: M_D},
     "abc_mhz": (28274.150, 8306.515, 7460.470), "decimals": (3, 3, 3),
     "measured_sigma_mhz": (0.033, 0.010, 0.007), "si_ref": _REF120},
    # SI Table 2 'CD3 OCD2 Hp': 26050.220(17)a | 7976.282(5)a | 7226.842(4)a
    {"label": "CD3OCD2Hp", "subs": {4: M_D, 5: M_D, 6: M_D, 7: M_D, 8: M_D},
     "abc_mhz": (26050.220, 7976.282, 7226.842), "decimals": (3, 3, 3),
     "measured_sigma_mhz": (0.017, 0.005, 0.004), "si_ref": _REF120},
    # SI Table 2 'CD3 OCD2 Ho': 27945.018(22)a | 7757.271(6)a | 6996.412(5)a
    {"label": "CD3OCD2Ho", "subs": {3: M_D, 4: M_D, 6: M_D, 7: M_D, 8: M_D},
     "abc_mhz": (27945.018, 7757.271, 6996.412), "decimals": (3, 3, 3),
     "measured_sigma_mhz": (0.022, 0.006, 0.005), "si_ref": _REF120},
    # SI Table 2 '13 CD OCD / 3 3': 25649.234(31)a | 7338.549(13)a | 6674.675(9)a
    {"label": "13CD3OCD3", "subs": {1: M_C13, 3: M_D, 4: M_D, 5: M_D, 6: M_D, 7: M_D, 8: M_D},
     "abc_mhz": (25649.234, 7338.549, 6674.675), "decimals": (3, 3, 3),
     "measured_sigma_mhz": (0.031, 0.013, 0.009), "si_ref": _REF120},
]
#: Every transcribed species is consistent (Doubts); none is left out.
NOT_SCORED = ()

# ── Entry, in the shape of dev/monofluoro_references.py ──────────────────────
ENTRY = {
    "key": "dimethyl_ether",
    "name": "Dimethyl ether",
    "formula": "(CH3)2O",
    "elems": ELEMS,
    "geometry": GEOMETRY_RE,
    "masses": np.array(PARENT_MASSES),
    "species": [{"label": s["label"], "subs": dict(s["subs"]), "abc_mhz": s["abc_mhz"],
                 "decimals": s["decimals"], "measured_sigma_mhz": s["measured_sigma_mhz"]}
                for s in SPECIES],
    "structure_source": DIMETHYL_ETHER_RE_SE_SOURCE,
    "structure_type": "r_e",
    "geometry_re_source": DIMETHYL_ETHER_RE_SE_SOURCE,
    # Largest bond uncertainty as printed: 0.2 mA (C-Hplane); level not stated. The method spread
    # (B3LYP- against MP2-corrected, 1.0 mA on C-Hplane, 0.8 on C-O) is larger: see Doubts.
    "geometry_re_uncertainty_ma": 0.2,
    "constants_source": ("Piccardo et al., J. Phys. Chem. A 119, 2058 (2015), SI Table 2 "
                         "(dimethyl ether), compiled from Niide & Hayashi, J. Mol. Spectrosc. 220, "
                         "65 (2003); reduction and uncertainty level not given"),
    "bonds": {
        "C-O": [(0, 1), (0, 2)],
        "C-Hplane": [(1, 3), (2, 6)],
        "C-Hout": [(1, 4), (1, 5), (2, 7), (2, 8)],
    },
    # The three independent bond angles, and Hout-C-Hout (dependent, not printed) in place of the
    # independent dihedral C-O-C-Hout, which a bond-angle list cannot hold: with the bonds and
    # O-C-Hout it fixes the out-of-plane hydrogens. The dihedral itself is checked by the check tool.
    "angles": {
        "C-O-C": [(1, 0, 2)],
        "O-C-Hplane": [(0, 1, 3), (0, 2, 6)],
        "O-C-Hout": [(0, 1, 4), (0, 1, 5), (0, 2, 7), (0, 2, 8)],
        "Hout-C-Hout": [(4, 1, 5), (7, 2, 8)],
    },
    "alt_geometry_re": GEOMETRY_RE_B3LYP,
    "alt_geometry_re_source": ("Piccardo et al. 2015 Table 4, dimethyl ether, 'reSE B3LYP/SNSD' "
                               "(this paper's own fit)"),
}
