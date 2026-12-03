"""(T-122) Calibration-only C-C references for the bond-class offsets pool. Measure only.

Source: M. Piccardo, E. Penocchio, C. Puzzarini, M. Biczysko, V. Barone,
"Semi-experimental equilibrium structure determinations by employing B3LYP/SNSD
anharmonic force fields: validation and application to semirigid organic
molecules", J. Phys. Chem. A 119, 2058-2082 (2015); accepted manuscript
(dl_picc/main.pdf; main PDF page = printed page + 2), Table 1 ("r0, reSE and re
geometries for the 21 molecules of the CCse set"), printed pp. 15-17. Every
parameter is the r_e^SE CCSD(T) column (SE fit with CCSD(T) Delta B_vib); the
r_e^SE B3LYP/SNSD value is recorded beside each C-C bond for comparison only.
Distances in A, angles in deg. Every value was read from the rendered page
image (300 dpi) and from the text extract (t120/src_C/main.txt);
scripts/check_transcription.py re-reads the extract and compares.

UNCERTAINTIES. geometry_re_uncertainty_ma is the printed parenthesised
uncertainty of the entry's C-C bond(s), in mA, AS PRINTED. Footnote a: "the
uncertainties on the geometrical parameters are reported within parentheses,
rounded to 1e-4 A for lengths and 1e-2 degrees for angles if smaller than these
values" -- so a printed (1) means "at most 0.1 mA". The paper does NOT state
the statistical level (1 sigma, 95%, ...), unlike t116 (Penocchio 2016, 95%
half-widths, divided by 1.96 there). Nothing is divided here: the level is
unstated, recorded as UNC_LEVEL.

FOOTNOTE MARKS (Table 1, footnote a and b-l). In the CCSD(T) column the marks
are printed on each molecule's FIRST row only and describe that molecule's
fit: the graphical symbol is the basis set of the CCSD(T) Delta B_vib
(division sign = VTZ, x = CVQZ), dagger = Delta B_el (electronic) included. A
letter on the molecule name cites the source of the CCSD(T) Delta B_vib
(e: ref. 95; h: ref. 98; k: ref. 100); no letter = computed in that work. In
the B3LYP/SNSD column the first row carries a dagger only.

Each entry names its C-C bond(s) only, so it adds members to the C-C class and
to no other class (bond_offsets.bond_classes_of reads the first pair of each
name). ``build()`` also returns every tabulated CCSD(T) parameter so the built
geometry can be checked against all of them (run this file).

NOT included (by instruction): cis-acrolein, oxirane, vinyl fluoride (CH2CHF),
HNCCN+.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from dev.monofluoro_references import M_C12, M_CL35, M_F, M_H, M_O16, ReferenceMolecule

SRC = ("r_e^SE, Piccardo, Penocchio, Puzzarini, Biczysko & Barone, J. Phys. Chem. A 119, "
       "2058 (2015), Table 1 (CCse set), r_e^SE CCSD(T) column. Calibration-only (T-122): "
       "contributes its C-C bond(s) only.")
NOTE = "none: calibration-only entry, nothing is fitted"
#: The printed uncertainties' statistical level: the paper does not state it.
UNC_LEVEL = ("unstated (Piccardo 2015 Table 1 footnote a: parenthesised, rounded up to "
             "1e-4 A / 1e-2 deg when smaller; level not given); used as printed")

# Table rows: label as printed -> (CCSD(T) r_e^SE, printed unc in last digit,
#                                  B3LYP/SNSD r_e^SE, printed unc in last digit).
# Labels: '#' stands for the printed triple-bond sign.

# --- allene, Table 1 'H2CCCH2' (no letter: CCSD(T) dBvib computed in that work).
#     First row marks: CCSD(T) VTZ-dBvib (division sign), dagger; B3LYP dagger.
T_ALLENE = {
    "r(C=C)": (1.3066, 1, 1.3075, 2),
    "r(C-H)": (1.0807, 1, 1.0800, 4),
    "a(H-C-H)": (118.26, 1, 118.37, 5),
}
# --- cis-CHFCHCl, Table 1 'cis-CHFCHCl^h' (h: CCSD(T) dBvib from ref. 98).
#     First row (r(C1-Cl)) marks: VTZ (division sign), dagger; B3LYP dagger.
#     C1 bears Cl, C2 bears F (rows r(C1-Cl), r(C2-F)); Cl and F cis (Figure 1(k),
#     which draws X=Cl and F on the same side and numbers no atom).
T_CHFCHCL = {
    "r(C1-Cl)": (1.7129, 2, 1.7124, 14),
    "r(C1-H)": (1.0795, 2, 1.0795, 14),
    "r(C1=C2)": (1.3244, 2, 1.3266, 19),
    "r(C2-F)": (1.3313, 2, 1.3306, 16),
    "r(C2-H)": (1.0796, 1, 1.0776, 13),
    "a(Cl-C1=C2)": (123.08, 1, 123.08, 13),
    "a(H-C1=C2)": (121.08, 2, 121.06, 19),
    "a(F-C2=C1)": (122.56, 2, 122.47, 15),
    "a(H-C2=C1)": (123.49, 2, 123.33, 16),
}
# --- cyclobutene, Table 1 'cyclobutene' (no letter: computed in that work).
#     First row marks: VTZ (division sign), dagger; B3LYP dagger.
#     Numbering Figure 1(e): C1=C2 on top, C3 below C2, C4 below C1.
#     The two rows printed 'r(C1-C2-C3)' and 'r(C1-C2-H)' are ANGLES (deg; the
#     values 94.23 and 133.42 cannot be lengths): a typo in the label only.
#     'a(C1-C2-H)' is the angle at C2 to C2's own H (C2v: = C2-C1-H1).
T_CYCLOBUTENE = {
    "r(C1=C2)": (1.3406, 1, 1.3409, 1),
    "r(C2-C3)": (1.5141, 1, 1.5149, 1),
    "r(C3-C4)": (1.5639, 1, 1.5646, 2),
    "r(C1-H)": (1.0805, 1, 1.0801, 1),
    "r(C3-H)": (1.0894, 1, 1.0892, 1),
    "a(C1-C2-C3)": (94.23, 1, 94.23, 1),
    "a(C1-C2-H)": (133.42, 1, 133.47, 1),
    "a(C4-C3-H)": (114.64, 1, 114.60, 1),
    "a(H-C3-H)": (109.09, 1, 109.19, 1),
}
# --- trans-glyoxal, Table 1 'trans-glyoxal^k' (k: CCSD(T) dBvib from ref. 100).
#     First row (r(C=O)) marks: VTZ (division sign), dagger; B3LYP dagger.
T_GLYOXAL = {
    "r(C=O)": (1.2046, 1, 1.2051, 1),
    "r(C-C)": (1.5157, 1, 1.5149, 2),
    "r(C-H)": (1.1006, 1, 1.1006, 1),
    "a(H-C-C)": (115.23, 1, 115.37, 1),
    "a(O=C-H)": (123.60, 1, 123.45, 1),
}
# --- diacetylene, Table 1 'HCCCCH^e' (e: CCSD(T) dBvib from ref. 95).
#     First row (r(C#C)) marks: CVQZ (x), dagger; B3LYP dagger.
T_DIACETYLENE = {
    "r(C#C)": (1.2084, 3, 1.2070, 4),
    "r(C-C)": (1.3727, 4, 1.3726, 6),
    "r(C-H)": (1.0615, 1, 1.0610, 1),
}

#: (table dict, Table 1 block name) per key, for the transcription check.
TABLES = {"allene": (T_ALLENE, "H2 CCCH2"), "cis_chfchcl": (T_CHFCHCL, "cis-CHFCHClh"),
          "cyclobutene": (T_CYCLOBUTENE, "cyclobutene"), "trans_glyoxal": (T_GLYOXAL, "trans-glyoxalk"),
          "diacetylene": (T_DIACETYLENE, "HCCCCHe")}

#: Bond order per named bond (by hand, T-121 convention; noted before any offset).
ORDER_CC = {
    "allene": {"C=C": 2},
    "cis_chfchcl": {"C1=C2": 2},
    "cyclobutene": {"C1=C2": 2, "C2-C3": 1, "C3-C4": 1},
    "trans_glyoxal": {"C-C": 1},
    "diacetylene": {"C-C": 1},
}
#: Table row of each named C-C bond (CCSD(T) value is the reference).
ROW_CC = {
    "allene": {"C=C": "r(C=C)"},
    "cis_chfchcl": {"C1=C2": "r(C1=C2)"},
    "cyclobutene": {"C1=C2": "r(C1=C2)", "C2-C3": "r(C2-C3)", "C3-C4": "r(C3-C4)"},
    "trans_glyoxal": {"C-C": "r(C-C)"},
    "diacetylene": {"C-C": "r(C-C)"},
}
#: B3LYP/SNSD r_e^SE of each named C-C bond, (value A, printed unc in mA): comparison only.
B3SE_CC = {k: {n: (TABLES[k][0][row][2], TABLES[k][0][row][3] / 10.0) for n, row in rows.items()}
           for k, rows in ROW_CC.items()}


def _v(table):
    """CCSD(T) values of a table, keyed by label."""
    return {k: v[0] for k, v in table.items()}


def _unc_ma(table, row):
    """Printed uncertainty of a length row, in mA (last printed digit is 0.1 mA)."""
    return table[row][1] / 10.0


def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def _dist(x, i, j):
    return float(np.linalg.norm(x[i] - x[j]))


def _ang(x, i, j, k):
    a, b = x[i] - x[j], x[k] - x[j]
    return float(np.degrees(np.arccos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1))))


def _dihedral(x, i, j, k, m):
    b0, b1, b2 = x[i] - x[j], x[k] - x[j], x[m] - x[k]
    b1n = b1 / np.linalg.norm(b1)
    v = b0 - (b0 @ b1n) * b1n
    w = b2 - (b2 @ b1n) * b1n
    return float(np.degrees(np.arctan2(np.cross(b1n, v) @ w, v @ w)))


def _dir2(deg):
    t = np.radians(deg)
    return np.array([np.cos(t), np.sin(t), 0.0])


# --- allene, D2d: Ca, Cc (central), Cb, Ha1, Ha2 (xz plane), Hb1, Hb2 (yz plane) ----------
def allene_geometry(r_CC, r_CH, a_HCH):
    """Construction (exact): C=C=C on z, the two CH2 planes perpendicular."""
    h = np.radians(a_HCH / 2)
    Ca, Cc, Cb = np.array([0, 0, -r_CC]), np.zeros(3), np.array([0, 0, r_CC])
    Ha = [Ca + r_CH * np.array([s * np.sin(h), 0, -np.cos(h)]) for s in (1, -1)]
    Hb = [Cb + r_CH * np.array([0, s * np.sin(h), np.cos(h)]) for s in (1, -1)]
    return np.array([Ca, Cc, Cb, *Ha, *Hb])


# --- cis-CHFCHCl, Cs planar: C1, C2, Cl, H1 (on C1), F, H2 (on C2) ----------------------------
def chfchcl_geometry(r_C1Cl, r_C1H, r_CC, r_C2F, r_C2H, a_ClCC, a_HC1C, a_FCC, a_HC2C):
    """Construction (exact): C1 at origin, C2 on +x; Cl and F both at +y (cis), the H's at -y."""
    C1, C2 = np.zeros(3), np.array([r_CC, 0, 0])
    Cl = C1 + r_C1Cl * _dir2(a_ClCC)
    H1 = C1 + r_C1H * _dir2(-a_HC1C)
    F = C2 + r_C2F * _dir2(180.0 - a_FCC)
    H2 = C2 + r_C2H * _dir2(180.0 + a_HC2C)
    return np.array([C1, C2, Cl, H1, F, H2])


# --- cyclobutene, C2v: C1, C2, C3, C4, H1, H2, H3a, H3b, H4a, H4b ---------------------------
#     Ring in the xy plane, C2 axis along y. Four ring values (C1=C2, C2-C3, C3-C4,
#     C1-C2-C3) for three ring degrees of freedom: overdetermined by one, so the
#     geometry is the least-squares fit to all nine tabulated values, each residual
#     divided by its printed uncertainty (1e-4 A, 1e-2 deg). Nothing is derived.
def _cyclobutene_xyz(p):
    p1, p3, q3, ph, qh, px, qy, pz = p
    C1, C2 = np.array([-p1, 0, 0]), np.array([p1, 0, 0])
    C4, C3 = np.array([-p3, q3, 0]), np.array([p3, q3, 0])
    H1, H2 = np.array([-ph, qh, 0]), np.array([ph, qh, 0])
    H3a, H3b = np.array([px, qy, pz]), np.array([px, qy, -pz])
    H4a, H4b = np.array([-px, qy, pz]), np.array([-px, qy, -pz])
    return np.array([C1, C2, C3, C4, H1, H2, H3a, H3b, H4a, H4b])


def _cyclobutene_checks():
    """label -> (function of x giving every symmetry copy, is_angle)."""
    return {
        "r(C1=C2)": (lambda x: [_dist(x, 0, 1)], False),
        "r(C2-C3)": (lambda x: [_dist(x, 1, 2), _dist(x, 0, 3)], False),
        "r(C3-C4)": (lambda x: [_dist(x, 2, 3)], False),
        "r(C1-H)": (lambda x: [_dist(x, 0, 4), _dist(x, 1, 5)], False),
        "r(C3-H)": (lambda x: [_dist(x, 2, 6), _dist(x, 2, 7), _dist(x, 3, 8), _dist(x, 3, 9)], False),
        "a(C1-C2-C3)": (lambda x: [_ang(x, 0, 1, 2), _ang(x, 1, 0, 3)], True),
        "a(C1-C2-H)": (lambda x: [_ang(x, 0, 1, 5), _ang(x, 1, 0, 4)], True),
        "a(C4-C3-H)": (lambda x: [_ang(x, 3, 2, 6), _ang(x, 3, 2, 7), _ang(x, 2, 3, 8), _ang(x, 2, 3, 9)], True),
        "a(H-C3-H)": (lambda x: [_ang(x, 6, 2, 7), _ang(x, 8, 3, 9)], True),
    }


def cyclobutene_geometry(table):
    want = {k: v[0] for k, v in table.items()}
    sig = {k: v[1] * (1e-4 if k.startswith("r(") else 1e-2) for k, v in table.items()}
    checks = _cyclobutene_checks()

    def res(p):
        x = _cyclobutene_xyz(p)
        return np.concatenate([(np.asarray(fn(x)) - want[k]) / sig[k] for k, (fn, _) in checks.items()])

    start = [0.67, 0.78, -1.51, 1.4, 1.0, 1.4, -1.9, 0.9]
    sol = least_squares(res, start, xtol=1e-15, ftol=1e-15, gtol=1e-15)
    return _cyclobutene_xyz(sol.x), float(np.max(np.abs(res(sol.x))))


# --- trans-glyoxal, C2h planar: C1, C2, O1, O2, H1, H2 (O_i, H_i on C_i) ----------------------
def glyoxal_geometry(r_CO, r_CC, r_CH, a_HCC, a_OCH):
    """Construction (exact): O=C-C = 360 - H-C-C - O=C-H (planarity), C1 = inversion of C2."""
    a_OCC = 360.0 - a_HCC - a_OCH
    C2 = np.array([r_CC / 2, 0, 0])
    H2 = C2 + r_CH * _dir2(180.0 - a_HCC)
    O2 = C2 + r_CO * _dir2(180.0 + a_OCC)
    return np.array([-C2, C2, -O2, O2, -H2, H2])


# --- diacetylene, D-inf-h: H1, C1, C2, C3, C4, H2 on z (C2-C3 the central single bond) ---------
def diacetylene_geometry(r_CtC, r_CC, r_CH):
    z2 = r_CC / 2
    zs = [-(z2 + r_CtC + r_CH), -(z2 + r_CtC), -z2, z2, z2 + r_CtC, z2 + r_CtC + r_CH]
    return np.array([[0.0, 0.0, z] for z in zs])


def _mol(key, name, formula, elems, masses, g, unc_ma, bonds):
    return ReferenceMolecule(
        key=key, name=name, formula=formula, elems=elems, geometry=g, masses=np.array(masses),
        species=[], structure_source=SRC, structure_type="r_e", geometry_re_uncertainty_ma=unc_ma,
        constants_source=NOTE, bonds=bonds, angles={})


def build():
    """[(ReferenceMolecule, {label: (fn(x) -> values, tabulated CCSD(T), is_angle)}, extra)]."""
    out = []

    v = _v(T_ALLENE)
    g = allene_geometry(v["r(C=C)"], v["r(C-H)"], v["a(H-C-H)"])
    out.append((_mol("allene", "Allene", "H2CCCH2", ["C", "C", "C", "H", "H", "H", "H"],
                     [M_C12] * 3 + [M_H] * 4, g, _unc_ma(T_ALLENE, "r(C=C)"),
                     {"C=C": [(0, 1), (1, 2)]}),
                {"r(C=C)": (lambda x: [_dist(x, 0, 1), _dist(x, 1, 2)], v["r(C=C)"], False),
                 "r(C-H)": (lambda x: [_dist(x, 0, 3), _dist(x, 0, 4), _dist(x, 2, 5), _dist(x, 2, 6)], v["r(C-H)"], False),
                 "a(H-C-H)": (lambda x: [_ang(x, 3, 0, 4), _ang(x, 5, 2, 6)], v["a(H-C-H)"], True)},
                {"(sym) a(C=C=C)": lambda x: _ang(x, 0, 1, 2),
                 "(sym) CH2 planes, dihedral H-Ca..Cb-H": lambda x: abs(_dihedral(x, 3, 0, 2, 5))}))

    v = _v(T_CHFCHCL)
    g = chfchcl_geometry(v["r(C1-Cl)"], v["r(C1-H)"], v["r(C1=C2)"], v["r(C2-F)"], v["r(C2-H)"],
                         v["a(Cl-C1=C2)"], v["a(H-C1=C2)"], v["a(F-C2=C1)"], v["a(H-C2=C1)"])
    out.append((_mol("cis_chfchcl", "cis-1-Chloro-2-fluoroethylene", "CHCl=CHF",
                     ["C", "C", "Cl", "H", "F", "H"], [M_C12, M_C12, M_CL35, M_H, M_F, M_H], g,
                     _unc_ma(T_CHFCHCL, "r(C1=C2)"), {"C1=C2": [(0, 1)]}),
                {"r(C1-Cl)": (lambda x: [_dist(x, 0, 2)], v["r(C1-Cl)"], False),
                 "r(C1-H)": (lambda x: [_dist(x, 0, 3)], v["r(C1-H)"], False),
                 "r(C1=C2)": (lambda x: [_dist(x, 0, 1)], v["r(C1=C2)"], False),
                 "r(C2-F)": (lambda x: [_dist(x, 1, 4)], v["r(C2-F)"], False),
                 "r(C2-H)": (lambda x: [_dist(x, 1, 5)], v["r(C2-H)"], False),
                 "a(Cl-C1=C2)": (lambda x: [_ang(x, 2, 0, 1)], v["a(Cl-C1=C2)"], True),
                 "a(H-C1=C2)": (lambda x: [_ang(x, 3, 0, 1)], v["a(H-C1=C2)"], True),
                 "a(F-C2=C1)": (lambda x: [_ang(x, 4, 1, 0)], v["a(F-C2=C1)"], True),
                 "a(H-C2=C1)": (lambda x: [_ang(x, 5, 1, 0)], v["a(H-C2=C1)"], True)},
                {"(sym) dihedral Cl-C1=C2-F (cis)": lambda x: _dihedral(x, 2, 0, 1, 4),
                 "(derived) a(Cl-C1-H)": lambda x: _ang(x, 2, 0, 3),
                 "(derived) a(F-C2-H)": lambda x: _ang(x, 4, 1, 5)}))

    g, worst_sig = cyclobutene_geometry(T_CYCLOBUTENE)
    v = _v(T_CYCLOBUTENE)
    out.append((_mol("cyclobutene", "Cyclobutene", "C4H6", ["C"] * 4 + ["H"] * 6,
                     [M_C12] * 4 + [M_H] * 6, g,
                     max(_unc_ma(T_CYCLOBUTENE, r) for r in ("r(C1=C2)", "r(C2-C3)", "r(C3-C4)")),
                     {"C1=C2": [(0, 1)], "C2-C3": [(1, 2), (0, 3)], "C3-C4": [(2, 3)]}),
                {k: (fn, v[k], is_a) for k, (fn, is_a) in _cyclobutene_checks().items()},
                {"(fit) worst |residual|/printed sigma": lambda x, w=worst_sig: w,
                 "(closure) r(C3-C4) from C1=C2, C2-C3, C1-C2-C3 as printed":
                     lambda x, v=v: v["r(C1=C2)"] - 2 * v["r(C2-C3)"] * np.cos(np.radians(v["a(C1-C2-C3)"])),
                 "(derived) a(C2-C3-C4)": lambda x: _ang(x, 1, 2, 3),
                 "(derived) a(C3-C2-H)": lambda x: _ang(x, 2, 1, 5),
                 "(sym) ring planarity max|z| of C": lambda x: float(np.max(np.abs(x[:6, 2])))}))

    v = _v(T_GLYOXAL)
    g = glyoxal_geometry(v["r(C=O)"], v["r(C-C)"], v["r(C-H)"], v["a(H-C-C)"], v["a(O=C-H)"])
    out.append((_mol("trans_glyoxal", "trans-Glyoxal", "OHC-CHO", ["C", "C", "O", "O", "H", "H"],
                     [M_C12, M_C12, M_O16, M_O16, M_H, M_H], g, _unc_ma(T_GLYOXAL, "r(C-C)"),
                     {"C-C": [(0, 1)]}),
                {"r(C=O)": (lambda x: [_dist(x, 0, 2), _dist(x, 1, 3)], v["r(C=O)"], False),
                 "r(C-C)": (lambda x: [_dist(x, 0, 1)], v["r(C-C)"], False),
                 "r(C-H)": (lambda x: [_dist(x, 0, 4), _dist(x, 1, 5)], v["r(C-H)"], False),
                 "a(H-C-C)": (lambda x: [_ang(x, 4, 0, 1), _ang(x, 5, 1, 0)], v["a(H-C-C)"], True),
                 "a(O=C-H)": (lambda x: [_ang(x, 2, 0, 4), _ang(x, 3, 1, 5)], v["a(O=C-H)"], True)},
                {"(derived) a(O=C-C)": lambda x: _ang(x, 2, 0, 1),
                 "(sym) dihedral O=C-C=O (trans)": lambda x: abs(_dihedral(x, 2, 0, 1, 3))}))

    v = _v(T_DIACETYLENE)
    g = diacetylene_geometry(v["r(C#C)"], v["r(C-C)"], v["r(C-H)"])
    out.append((_mol("diacetylene", "Diacetylene (butadiyne)", "HCCCCH", ["H", "C", "C", "C", "C", "H"],
                     [M_H, M_C12, M_C12, M_C12, M_C12, M_H], g, _unc_ma(T_DIACETYLENE, "r(C-C)"),
                     {"C-C": [(2, 3)]}),
                {"r(C#C)": (lambda x: [_dist(x, 1, 2), _dist(x, 3, 4)], v["r(C#C)"], False),
                 "r(C-C)": (lambda x: [_dist(x, 2, 3)], v["r(C-C)"], False),
                 "r(C-H)": (lambda x: [_dist(x, 0, 1), _dist(x, 4, 5)], v["r(C-H)"], False)},
                {"(sym) a(C-C#C) linear": lambda x: _ang(x, 2, 3, 4)}))
    return out


CALIBRATION_CC = [m for m, _, _ in build()]

if __name__ == "__main__":
    worst_r_all, worst_a_all = 0.0, 0.0
    print("T-122 ccref rebuild check: every tabulated r_e^SE CCSD(T) parameter of Piccardo 2015 Table 1")
    print(f"uncertainty level: {UNC_LEVEL}\n")
    for mol, checks, extra in build():
        key = mol.key
        assert sorted(checks) == sorted(TABLES[key][0]), (key, sorted(checks))
        assert set(mol.bonds) == set(ORDER_CC[key]) == set(ROW_CC[key]), key
        assert all(mol.elems[i] == "C" == mol.elems[j] for p in mol.bonds.values() for i, j in p), key
        print(f"{key}: {mol.name}  bonds {mol.bonds}  orders {ORDER_CC[key]}")
        wr, wa = 0.0, 0.0
        for name, (fn, want, is_a) in checks.items():
            got = np.atleast_1d(fn(mol.geometry))
            err = float(np.max(np.abs(got - want)))
            if is_a:
                wa = max(wa, err)
            else:
                wr = max(wr, err)
            unit = "deg" if is_a else "A"
            print(f"   {name:<13} want {want:9.4f}  got {np.round(got, 6)}  max|err| {err:.1e} {unit}")
        for name, fn in extra.items():
            print(f"   {name}: {fn(mol.geometry):.6f}")
        ic = mol.internal_coordinates(mol.geometry)
        for n, val in ic.items():
            row = ROW_CC[key][n]
            cc, unc, b3, b3u = TABLES[key][0][row]
            print(f"   C-C bond {n:<6} order {ORDER_CC[key][n]}: built {val:.6f}  CCSD(T) {cc:.4f}({unc})"
                  f"  B3LYP/SNSD r_e^SE {b3:.4f}({b3u})  B3LYP-CCSD(T) {1e3 * (b3 - cc):+.1f} mA")
        print(f"   geometry_re_uncertainty_ma {mol.geometry_re_uncertainty_ma} (as printed; level unstated)"
              f"  quality: {mol.equilibrium_reference_quality()}")
        print(f"   WORST rebuild deviation: lengths {wr:.1e} A, angles {wa:.1e} deg\n")
        worst_r_all, worst_a_all = max(worst_r_all, wr), max(worst_a_all, wa)
    print(f"worst |err| over every tabulated parameter: lengths {worst_r_all:.1e} A, angles {worst_a_all:.1e} deg")
