"""Validation-molecule entry: aziridine (ethyleneimine), c-C2H4NH (Cs, 8 atoms). Standalone; needs only numpy.

The held-out set's first N-H bond, single C-N bonds and sp3 C-C / C-H. Every number below is
transcribed from a downloaded source; aziridine.numbers.json (same folder) gives each one with its
table, row, column and exact text line. The rows were read off the text by a parser (each row's
printed tokens are quoted above it) and checked by an independent re-read;
dev/tests/test_validation_references.py checks the geometry and the constants' consistency.

Source (structure AND constants, ONE compilation)
-------------------------------------------------
Piccardo, Penocchio, Puzzarini, Biczysko & Barone, J. Phys. Chem. A 119, 2058-2082 (2015), doi
10.1021/jp511432m: accepted manuscript https://cris.unibo.it/bitstream/11585/523965/7/Semi-Experimental.pdf
and its SI https://cris.unibo.it/retrieve/handle/11585/523965/878907/jp511432m_si_001.pdf. Both are
SECONDARY for these numbers.

Structure (primary choice, r_e^SE): Table 4, "aziridine", column "reSE Literature" (footnote j:
    "MP2/VTZ reSE from ref. 112" = Csaszar, Demaison & Rudolph, "Equilibrium Structures of 3-, 4-,
    5-, 6-, and 7-Membered Unsaturated N-Containing Heterocycles", J. Phys. Chem. A, doi
    10.1021/jp5084168 -- the paper prints "2014" and no volume or page; the published version is
    119, 1731 (2015); dagger on r(C-N): electronic corrections included). Ten
    independent parameters: r(C-N) 1.47013(6), r(C-C) 1.47703(8), r(N-H) 1.01279(13), r(C-Hcis)
    1.08099(13), r(C-Htrans) 1.07971(13) A; a(C-N-H) 109.376(9), a(N-C-Hcis) 118.28(2),
    a(N-C-Htrans) 114.46(2), a(C-C-Hcis) 117.829(14), a(C-C-Htrans) 119.538(14) deg. The ring
    angles a(C-N-C) 60.311(6) and a(N-C-C) 59.845(3) follow from the two ring bonds and are kept
    for the check. Confidence level not stated.
Structure (comparison): the same rows' "reSE B3LYP/SNSD" column (this paper's own fit; its
    printed (1) is a floor: footnote a rounds smaller uncertainties up to 1e-4 A / 1e-2 deg).
Ground-state constants: SI Table 2, "aziridine" (right-hand column of the dimethyl ether page), 8
    species: the parent from SI ref. 121 (Motiyenko et al. 2010, sub-kHz), the other seven from
    SI ref. 122 (Bak & Skaarup 1971, 10-20 kHz). Reduction and confidence level not given.
    Seven are scored; 15ND is kept as printed and not scored (Doubts).

Atom order: 0 N, 1 C1, 2 C2, 3 H(N), 4 H1cis, 5 H1trans, 6 H2cis, 7 H2trans. The mirror plane holds N
    and H(N) and bisects C1-C2. "cis" H are on the same side of the ring as H(N): the parent's
    constants decide it (the other choice misses Piccardo's own corrected constants by up to 49 MHz).
    "Corrected constants" here and below: Be^SE = B0 + (SI column -dBvib) - (SI column dBel), the
    paper's Eqs. (1)-(2), compared with rigid-rotor constants at the B3LYP/SNSD structure.

Doubts (each settled from the numbers, not assumed)
    * The SI labels the singly deuterated carbon species "CDc" and "CDt" ("Subscripts c and t
      stand for cis and trans, respectively"; neither document says relative to what). Against the
      corrected constants, the 'c' constants fit a D at Table 4's TRANS site (+0.33/-0.05/-0.14
      MHz) and miss the cis site by +59.5/-12.2/-38.9 MHz; 't' the other way round (+0.07/+0.14/
      -0.21 at the cis site, -59.1/+12.3/+38.6 at the trans site). A refit of the ten parameters to
      the SE moments (independent re-read, 2026-12-02) reproduces the printed B3LYP/SNSD structure
      only with this mapping, so the authors' own fit used it. Why the labels read the other way
      is not known (a reference to the N lone pair rather than H(N) is a guess). The entry maps
      each species by its constants and keeps the SI's labels.
    * "CD2" is the 2,2-d2 species (both H of one carbon): +0.50/+0.52/-0.14 MHz against the
      corrected constants; the cis-2,3-, trans-2,3- and both-trans placements miss by 1.6-2.4 %
      in their worst component there (by 1.6-3.3 % in (B0 - Be)/Be at r_e^SE).
    * 15ND: printed A0 20685.03 is larger than ND's 20678.35, which adding a neutron to N cannot do
      (every principal moment can only grow; the vibrational part changes by 0.46 MHz). It is
      +27.1 MHz from its corrected constant while B0 and C0 agree within 0.43 MHz, and the rigid
      ND -> 15ND shift predicts 20658.40. A refit reproduces the printed B3LYP/SNSD structure only
      with A0 between about 20657.75 and 20658.1, so the authors evidently used ~20658.0: a
      transposed digit in the SI. The 1971 primary was not read, so the value is kept as printed
      and the species is not scored (validation_references.SCORED_SPECIES).
    * The stated uncertainties (0.06-0.13 mA) understate the reference's real one: the B3LYP/SNSD-
      corrected r_e^SE differs by +1.3 mA on C-N (1.4714), +0.7 on C-C (1.4777), -0.5/-0.6 on the
      C-H, -0.2 on N-H. As for formic acid, the correction method sets the error.
"""

import numpy as np

# ── Masses (u) ───────────────────────────────────────────────────────────────
# Copied from dev/monofluoro_references.py (module constants):
M_H, M_D = 1.00782503207, 2.01410177812
M_C12, M_C13 = 12.0, 13.00335483507
M_N14 = 14.0030740048
# As in the pyrimidine and thiazole entries (NIST, read 2026-11-26): 15N 15.00010889888(64).
M_N15 = 15.00010889888

ELEMS = ["N", "C", "C", "H", "H", "H", "H", "H"]
ATOM_LABELS = ["N", "C1", "C2", "H(N)", "H1cis", "H1trans", "H2cis", "H2trans"]
PARENT_MASSES = [M_N14, M_C12, M_C12, M_H, M_H, M_H, M_H, M_H]

# ── Equilibrium structures (Piccardo et al. 2015, Table 4, aziridine) ────────────────────────────
#: "reSE Literature" (MP2/VTZ, Csaszar, Demaison & Rudolph 2015): (value, uncertainty as printed).
AZIRIDINE_RE_SE = {
    "C-N": (1.47013, 0.00006),        # r(C-N)          1.47013(6)†
    "C-C": (1.47703, 0.00008),        # r(C-C)          1.47703(8)
    "N-H": (1.01279, 0.00013),        # r(N-H)          1.01279(13)
    "C-Hcis": (1.08099, 0.00013),     # r(C-Hcis)       1.08099(13)
    "C-Htrans": (1.07971, 0.00013),   # r(C-Htrans)     1.07971(13)
    "C-N-H": (109.376, 0.009),        # a(C-N-H)      109.376(9)
    "N-C-Hcis": (118.28, 0.02),       # a(N-C-Hcis)   118.28(2)
    "N-C-Htrans": (114.46, 0.02),     # a(N-C-Htrans) 114.46(2)
    "C-C-Hcis": (117.829, 0.014),     # a(C-C-Hcis)   117.829(14)
    "C-C-Htrans": (119.538, 0.014),   # a(C-C-Htrans) 119.538(14)
}
#: Same column, the two ring angles (dependent on the ring bonds), as printed.
AZIRIDINE_RE_SE_DEPENDENT = {"C-N-C": (60.311, 0.006), "N-C-C": (59.845, 0.003)}
AZIRIDINE_RE_SE_SIGMA_LEVEL = "not stated by the source"
AZIRIDINE_RE_SE_SOURCE = (
    "r_e^SE (MP2/VTZ corrections), Csaszar, Demaison & Rudolph, J. Phys. Chem. A 119, 1731 (2015), "
    "as quoted in Piccardo et al., J. Phys. Chem. A 119, 2058 (2015), Table 4 (aziridine, 'reSE "
    "Literature', footnote j): r(C-N) = 1.47013(6), r(C-C) = 1.47703(8), r(N-H) = 1.01279(13), "
    "r(C-Hcis) = 1.08099(13), r(C-Htrans) = 1.07971(13) A, C-N-H = 109.376(9), N-C-Hcis = "
    "118.28(2), N-C-Htrans = 114.46(2), C-C-Hcis = 117.829(14), C-C-Htrans = 119.538(14) deg; "
    "confidence level not stated")
#: Same rows, "reSE B3LYP/SNSD" (this paper's own fit). Comparison only.
AZIRIDINE_RE_SE_B3LYP = {
    "C-N": (1.4714, 0.0001), "C-C": (1.4777, 0.0001), "N-H": (1.0126, 0.0001),
    "C-Hcis": (1.0805, 0.0001), "C-Htrans": (1.0791, 0.0001), "C-N-H": (109.16, 0.01),
    "N-C-Hcis": (118.19, 0.01), "N-C-Htrans": (114.38, 0.01), "C-C-Hcis": (117.81, 0.01),
    "C-C-Htrans": (119.49, 0.01),
}
PARAM_ORDER = ("C-N", "C-C", "N-H", "C-Hcis", "C-Htrans", "C-N-H", "N-C-Hcis", "N-C-Htrans",
               "C-C-Hcis", "C-C-Htrans")


def aziridine_geometry_re(r_cn, r_cc, r_nh, r_chc, r_cht, a_cnh, a_nchc, a_ncht, a_cchc, a_ccht):
    """Aziridine (Cs) in the atom order N, C1, C2, H(N), H1cis, H1trans, H2cis, H2trans (Å, deg).

    Ring in the xy plane, C1-C2 along x centred on the origin, N on +y; the mirror plane is x = 0.
    H(N) lies in the mirror plane on +z at a(C-N-H) from both N-C bonds. 'cis' H are on the same
    side of the ring plane as H(N) (+z), 'trans' H on the other. Each C-H direction u solves
    u.e(C->N) = cos a(N-C-H), u.e(C->C') = cos a(C-C-H), |u| = 1. C-N-C and N-C-C follow from
    r(C-N) and r(C-C); the C2 hydrogens mirror C1's.
    """
    c1 = np.array([-r_cc / 2, 0.0, 0.0])
    c2 = -c1
    n = np.array([0.0, np.sqrt(r_cn ** 2 - (r_cc / 2) ** 2), 0.0])
    e = (c1 - n) / r_cn
    dy = np.cos(np.radians(a_cnh)) / e[1]
    hn = n + r_nh * np.array([0.0, dy, np.sqrt(1.0 - dy ** 2)])

    def ch(c, other, r, a_nch, a_cch, side):
        e1 = (n - c) / np.linalg.norm(n - c)
        e2 = (other - c) / np.linalg.norm(other - c)
        g = e1 @ e2
        a, b = np.linalg.solve([[1.0, g], [g, 1.0]], [np.cos(np.radians(a_nch)), np.cos(np.radians(a_cch))])
        inplane = a * e1 + b * e2
        return c + r * (inplane + side * np.sqrt(1.0 - inplane @ inplane) * np.array([0.0, 0.0, 1.0]))

    h1c = ch(c1, c2, r_chc, a_nchc, a_cchc, +1.0)
    h1t = ch(c1, c2, r_cht, a_ncht, a_ccht, -1.0)
    mirror = np.array([-1.0, 1.0, 1.0])
    return np.array([n, c1, c2, hn, h1c, h1t, h1c * mirror, h1t * mirror])


GEOMETRY_RE = aziridine_geometry_re(*(AZIRIDINE_RE_SE[k][0] for k in PARAM_ORDER))
GEOMETRY_RE_B3LYP = aziridine_geometry_re(*(AZIRIDINE_RE_SE_B3LYP[k][0] for k in PARAM_ORDER))

# ── Ground-state constants (Piccardo et al. 2015 SI, Table 2) ────────────────────────────────────
CONSTANTS_KIND = "experimental ground-state A0, B0, C0 as compiled in the SI (reduction not given)"
SIGMA_LEVEL_CONSTANTS = "not stated by the source (printed parenthesised uncertainties)"
#: label (as the SI prints it), subs {atom index: mass}, (A0, B0, C0) MHz as printed, decimals, the
#: printed parenthesised uncertainty in MHz, and the primary study the SI cites. Parent first.
SPECIES = [
    # SI Table 2 'parent': 22736.191870(86)b | 21192.460228(82)b | 13383.16422(11)b  (ref. 121 Motiyenko, Margules, Alekseev, Guillemin & Demaison, J. Mol. Spectrosc. 264, 94 (2010))
    {"label": 'aziridine', "subs": {},
     "abc_mhz": (22736.19187, 21192.460228, 13383.16422), "decimals": (6, 6, 5),
     "measured_sigma_mhz": (8.6e-05, 8.2e-05, 0.00011),
     "si_ref": '121 Motiyenko, Margules, Alekseev, Guillemin & Demaison, J. Mol. Spectrosc. 264, 94 (2010)'},
    # SI Table 2 'ND': 20678.35(2)c | 20583.08(2)c | 12796.97(2)c  (ref. 122 Bak & Skaarup, J. Mol. Struct. 10, 385 (1971))
    {"label": 'ND', "subs": {3: M_D},
     "abc_mhz": (20678.35, 20583.08, 12796.97), "decimals": (2, 2, 2),
     "measured_sigma_mhz": (0.02, 0.02, 0.02),
     "si_ref": '122 Bak & Skaarup, J. Mol. Struct. 10, 385 (1971)'},
    # SI Table 2 'CDc': 21832.15(1)c | 19088.17(1)c | 12653.83(1)c  (ref. 122 Bak & Skaarup, J. Mol. Struct. 10, 385 (1971))
    # the SI's 'c' (cis) D sits at Table 4's TRANS H site (see Doubts)
    {"label": 'CDc', "subs": {5: M_D},
     "abc_mhz": (21832.15, 19088.17, 12653.83), "decimals": (2, 2, 2),
     "measured_sigma_mhz": (0.01, 0.01, 0.01),
     "si_ref": '122 Bak & Skaarup, J. Mol. Struct. 10, 385 (1971)'},
    # SI Table 2 'CDt': 21775.24(1)c | 19097.61(1)c | 12689.57(1)c  (ref. 122 Bak & Skaarup, J. Mol. Struct. 10, 385 (1971))
    # the SI's 't' (trans) D sits at Table 4's CIS H site (see Doubts)
    {"label": 'CDt', "subs": {4: M_D},
     "abc_mhz": (21775.24, 19097.61, 12689.57), "decimals": (2, 2, 2),
     "measured_sigma_mhz": (0.01, 0.01, 0.01),
     "si_ref": '122 Bak & Skaarup, J. Mol. Struct. 10, 385 (1971)'},
    # SI Table 2 '15 N': 22046.37(2)c | 21186.75(2)c | 13142.74(2)c  (ref. 122 Bak & Skaarup, J. Mol. Struct. 10, 385 (1971))
    {"label": '15N', "subs": {0: M_N15},
     "abc_mhz": (22046.37, 21186.75, 13142.74), "decimals": (2, 2, 2),
     "measured_sigma_mhz": (0.02, 0.02, 0.02),
     "si_ref": '122 Bak & Skaarup, J. Mol. Struct. 10, 385 (1971)'},
    # SI Table 2 '13 C': 22600.73(1)c | 20684.72(1)c | 13132.66(1)c  (ref. 122 Bak & Skaarup, J. Mol. Struct. 10, 385 (1971))
    {"label": '13C', "subs": {1: M_C13},
     "abc_mhz": (22600.73, 20684.72, 13132.66), "decimals": (2, 2, 2),
     "measured_sigma_mhz": (0.01, 0.01, 0.01),
     "si_ref": '122 Bak & Skaarup, J. Mol. Struct. 10, 385 (1971)'},
    # SI Table 2 '15 ND': 20685.03(2)c | 20051.67(2)c | 12596.36(2)c  (ref. 122 Bak & Skaarup, J. Mol. Struct. 10, 385 (1971))
    # A0 inconsistent (see Doubts); NOT scored
    {"label": '15ND', "subs": {0: M_N15, 3: M_D},
     "abc_mhz": (20685.03, 20051.67, 12596.36), "decimals": (2, 2, 2),
     "measured_sigma_mhz": (0.02, 0.02, 0.02),
     "si_ref": '122 Bak & Skaarup, J. Mol. Struct. 10, 385 (1971)'},
    # SI Table 2 'CD2': 20883.91(1)c | 17299.26(1)c | 12116.01(1)c  (ref. 122 Bak & Skaarup, J. Mol. Struct. 10, 385 (1971))
    # 2,2-d2: both H of one carbon (the other placements miss by up to 3 %)
    {"label": 'CD2', "subs": {4: M_D, 5: M_D},
     "abc_mhz": (20883.91, 17299.26, 12116.01), "decimals": (2, 2, 2),
     "measured_sigma_mhz": (0.01, 0.01, 0.01),
     "si_ref": '122 Bak & Skaarup, J. Mol. Struct. 10, 385 (1971)'},
]
#: Kept as printed, not scored (Doubts: its A0 is inconsistent with ND's).
NOT_SCORED = ("15ND",)

# ── Entry, in the shape of dev/monofluoro_references.py ──────────────────────
ENTRY = {
    "key": "aziridine",
    "name": "Aziridine",
    "formula": "c-C2H5N",
    "elems": ELEMS,
    "geometry": GEOMETRY_RE,
    "masses": np.array(PARENT_MASSES),
    "species": [{"label": s["label"], "subs": dict(s["subs"]), "abc_mhz": s["abc_mhz"],
                 "decimals": s["decimals"], "measured_sigma_mhz": s["measured_sigma_mhz"]}
                for s in SPECIES],
    "structure_source": AZIRIDINE_RE_SE_SOURCE,
    "structure_type": "r_e",
    "geometry_re_source": AZIRIDINE_RE_SE_SOURCE,
    # Largest bond uncertainty as printed: 0.13 mA (N-H, both C-H); level not stated. The method
    # spread (B3LYP- against MP2-corrected, 1.3 mA on C-N) is larger: see Doubts.
    "geometry_re_uncertainty_ma": 0.13,
    "constants_source": ("Piccardo et al., J. Phys. Chem. A 119, 2058 (2015), SI Table 2 "
                         "(aziridine), compiled from Motiyenko et al. 2010 (parent) and Bak & "
                         "Skaarup 1971; reduction and uncertainty level not given"),
    "bonds": {
        "C-N": [(0, 1), (0, 2)],
        "C-C": [(1, 2)],
        "N-H": [(0, 3)],
        "C-Hcis": [(1, 4), (2, 6)],
        "C-Htrans": [(1, 5), (2, 7)],
    },
    "angles": {
        "C-N-C": [(1, 0, 2)],
        "N-C-C": [(0, 1, 2), (0, 2, 1)],
        "C-N-H": [(1, 0, 3), (2, 0, 3)],
        "N-C-Hcis": [(0, 1, 4), (0, 2, 6)],
        "N-C-Htrans": [(0, 1, 5), (0, 2, 7)],
        "C-C-Hcis": [(2, 1, 4), (1, 2, 6)],
        "C-C-Htrans": [(2, 1, 5), (1, 2, 7)],
    },
    "alt_geometry_re": GEOMETRY_RE_B3LYP,
    "alt_geometry_re_source": ("Piccardo et al. 2015 Table 4, aziridine, 'reSE B3LYP/SNSD' "
                               "(this paper's own fit)"),
}
