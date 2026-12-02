"""(T-116) Calibration-only C-S references for the bond-class offsets pool. Measure only.

Source: E. Penocchio, M. Mendolicchio, N. Tasinato, V. Barone, "Structural
features of the carbon-sulfur chemical bond: a semi-experimental perspective",
Can. J. Chem. 94, 1065-1076 (2016), doi:10.1139/cjc-2016-0282 (Europe PMC
author manuscript, t116/dl_sns/emss-73951.pdf), Tables 1 and 2, the r_e^SE
column with B2PLYP/VTZ vibrational corrections. Distances in A, angles in deg.

Selection (fixed before any offset was computed, current.md T-116): every
molecule in Tables 1-2 with a C-S bond, outside the validation set, whose
B2PLYP-column C-S uncertainty is within RE_REFERENCE_MAX_UNCERTAINTY_MA
(0.5 mA, a 1-sigma figure, D-155) and whose B3LYP- and B2PLYP-corrected C-S
agree within 0.5 mA. The paper's parenthesised values are 95% confidence
half-widths (its Eq. 11, Student t; t = 2.57 quoted for thiazole's 5 dof), so
they are divided by 1.96 (an upper bound on 1 sigma at any dof) before the
bar: first applied to the raw 95% values by mistake (four kept), corrected
before any quantize run result (re-read agent, T-116 N2) -> six kept.

Each entry names its C-S bond(s) only, so it adds members to the C-S class and
to no other class. ``all_params`` lists every tabulated parameter so that the
built geometry can be checked against all of them.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from dev.monofluoro_references import M_C12, M_H, M_N14, ReferenceMolecule

M_S32 = 31.9720711744
#: 95% half-width (paper) -> 1 sigma, upper bound.
T95 = 1.96
SRC = ("r_e^SE, Penocchio, Mendolicchio, Tasinato & Barone, Can. J. Chem. 94, "
       "1065 (2016), doi:10.1139/cjc-2016-0282, Table {t}, B2PLYP/VTZ-corrected "
       "column. Calibration-only (T-116): contributes its C-S bond(s) only.")
NOTE = "none: calibration-only entry, nothing is fitted"


def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def _dist(x, i, j):
    return float(np.linalg.norm(x[i] - x[j]))


def _ang(x, i, j, k):
    a, b = x[i] - x[j], x[k] - x[j]
    return float(np.degrees(np.arccos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1))))


def _planar(start2d, bonds, angles):
    """Planar structure (z = 0) meeting bond lengths and angles exactly, from a rough start."""
    n = len(start2d)

    def res(p):
        x = np.zeros((n, 3))
        x[:, :2] = p.reshape(n, 2)
        r = [_dist(x, i, j) - d for (i, j), d in bonds]
        r += [np.radians(_ang(x, i, j, k) - a) for (i, j, k), a in angles]
        # fix the frame: atom 0 at origin, atom 1 on +x
        r += [x[0, 0], x[0, 1], x[1, 1]]
        return np.array(r)

    sol = least_squares(res, np.asarray(start2d, float).ravel(), xtol=1e-15, ftol=1e-15, gtol=1e-15)
    x = np.zeros((n, 3))
    x[:, :2] = sol.x.reshape(n, 2)
    return x, float(np.max(np.abs(res(sol.x))))


def _ring5_start(radius=1.15):
    t = np.radians(90 + 72 * np.arange(5))
    return np.c_[radius * np.cos(t), radius * np.sin(t)]


# --- thiirane, Table 1: S, C1, C2, H1a, H1b, H2a, H2b (C2v) -------------------------
TIIR = dict(r_SC=1.8111, r_CH=1.0798, a_CSC=48.25, a_SCH=114.98, a_HCH=115.66)


def thiirane_geometry(r_SC, r_CH, a_CSC, a_SCH, a_HCH):
    h = np.radians(a_CSC / 2)
    S = np.array([0.0, 0.0, r_SC * np.cos(h)])
    C1 = np.array([r_SC * np.sin(h), 0.0, 0.0])
    C2 = -C1
    hh = np.radians(a_HCH / 2)

    def hs(C, sgn):
        v = _unit(S - C)
        # u = cos(hh)*(cos f, 0, sin f)*... in the xz plane, plus +-sin(hh) along y
        best = None
        for f in np.linspace(0, 2 * np.pi, 72001):
            w = np.array([np.cos(f), 0.0, np.sin(f)])
            if np.sign(w[0]) != sgn:
                continue
            c = np.cos(hh) * (w @ v)
            err = abs(np.degrees(np.arccos(np.clip(c, -1, 1))) - a_SCH)
            if best is None or err < best[0]:
                best = (err, f)
        # refine
        f0 = best[1]
        sol = least_squares(lambda f: [np.degrees(np.arccos(np.clip(np.cos(hh) * (np.array([np.cos(f[0]), 0, np.sin(f[0])]) @ v), -1, 1))) - a_SCH],
                            [f0], xtol=1e-15, ftol=1e-15, gtol=1e-15)
        f = sol.x[0]
        w = np.array([np.cos(f), 0.0, np.sin(f)])
        return [C + r_CH * (np.cos(hh) * w + np.sin(hh) * np.array([0, s, 0])) for s in (+1, -1)]

    H1a, H1b = hs(C1, +1)
    H2a, H2b = hs(C2, -1)
    return np.array([S, C1, C2, H1a, H1b, H2a, H2b])


# --- thioketene, Table 2: S, C1(=S), C2(H2), H, H (C2v, linear S=C=C) -------------
TKET = dict(r_SC=1.5556, r_CC=1.3107, r_CH=1.0806, a_CCH=120.15)


def thioketene_geometry(r_SC, r_CC, r_CH, a_CCH):
    S = np.array([0.0, 0.0, 0.0])
    C1 = np.array([0.0, 0.0, r_SC])
    C2 = np.array([0.0, 0.0, r_SC + r_CC])
    t = np.radians(180.0 - a_CCH)
    H1 = C2 + r_CH * np.array([np.sin(t), 0.0, np.cos(t)])
    H2 = C2 + r_CH * np.array([-np.sin(t), 0.0, np.cos(t)])
    return np.array([S, C1, C2, H1, H2])


# --- 1,3,4-thiadiazole, Table 1: S1, C2, N3, N4, C5, H2, H5 (C2v, planar) ---------
T134 = dict(r_SC=1.7161, r_CN=1.2987, r_CH=1.0782, a_CSC=86.31, a_SCN=114.74, a_SCH=122.25)


def thiadiazole134_geometry(r_SC, r_CN, r_CH, a_CSC, a_SCN, a_SCH):
    ring = _ring5_start()
    start = np.vstack([ring, 2.0 * ring[1], 2.0 * ring[4]])
    S, C2, N3, N4, C5, H2, H5 = range(7)
    bonds = [((S, C2), r_SC), ((S, C5), r_SC), ((C2, N3), r_CN), ((C5, N4), r_CN),
             ((C2, H2), r_CH), ((C5, H5), r_CH)]
    angles = [((C2, S, C5), a_CSC), ((S, C2, N3), a_SCN), ((S, C5, N4), a_SCN),
              ((S, C2, H2), a_SCH), ((S, C5, H5), a_SCH)]
    return _planar(start, bonds, angles)


# --- 1,2,3-thiadiazole, Table 1: S1, N2, N3, C4, C5, H4, H5 (Cs, planar) ----------
T123 = dict(r_SN=1.6845, r_NN=1.2855, r_NC=1.3645, r_CS=1.6844, r_C4H=1.0764, r_C5H=1.0753,
            a_CSN=93.05, a_NNC=113.90, a_SNN=111.29, a_NCH=119.15, a_SCH=124.01)


def thiadiazole123_geometry(r_SN, r_NN, r_NC, r_CS, r_C4H, r_C5H, a_CSN, a_NNC, a_SNN, a_NCH, a_SCH):
    ring = _ring5_start()
    start = np.vstack([ring, 2.0 * ring[3], 2.0 * ring[4]])
    S, N2, N3, C4, C5, H4, H5 = range(7)
    bonds = [((S, N2), r_SN), ((N2, N3), r_NN), ((N3, C4), r_NC), ((C5, S), r_CS),
             ((C4, H4), r_C4H), ((C5, H5), r_C5H)]
    angles = [((C5, S, N2), a_CSN), ((N2, N3, C4), a_NNC), ((S, N2, N3), a_SNN),
              ((N3, C4, H4), a_NCH), ((S, C5, H5), a_SCH)]
    return _planar(start, bonds, angles)


# --- 1,2,4-thiadiazole, Table 1: S1, N2, C3, N4, C5, H3, H5 (Cs, planar) ----------
T124 = dict(r_S1N2=1.6449, r_N2C3=1.3146, r_N4C5=1.3088, r_C5S1=1.7031, r_C3H=1.0784, r_C5H=1.0782,
            a_C5S1N2=92.74, a_S1N2C3=107.12, a_N4C5S1=112.37, a_N2C3H=119.54, a_S1C5H=123.90)


def thiadiazole124_geometry(r_S1N2, r_N2C3, r_N4C5, r_C5S1, r_C3H, r_C5H, a_C5S1N2, a_S1N2C3, a_N4C5S1, a_N2C3H, a_S1C5H):
    ring = _ring5_start()
    start = np.vstack([ring, 2.0 * ring[2], 2.0 * ring[4]])
    S, N2, C3, N4, C5, H3, H5 = range(7)
    bonds = [((S, N2), r_S1N2), ((N2, C3), r_N2C3), ((N4, C5), r_N4C5), ((C5, S), r_C5S1),
             ((C3, H3), r_C3H), ((C5, H5), r_C5H)]
    angles = [((C5, S, N2), a_C5S1N2), ((S, N2, C3), a_S1N2C3), ((N4, C5, S), a_N4C5S1),
              ((N2, C3, H3), a_N2C3H), ((S, C5, H5), a_S1C5H)]
    return _planar(start, bonds, angles)


# --- isothiocyanic acid, Table 2: N, H, C, S (planar, trans-bent like HNCO in the repo) --
HNCS = dict(r_SC=1.5678, r_CN=1.2047, r_NH=1.0070, a_SCN=172.23, a_HNC=129.75)


def hncs_geometry(r_SC, r_CN, r_NH, a_SCN, a_HNC):
    N = np.zeros(3)
    C = np.array([r_CN, 0.0, 0.0])
    t = np.radians(a_HNC)
    H = r_NH * np.array([np.cos(t), np.sin(t), 0.0])
    b = np.radians(180.0 - a_SCN)
    S = C + r_SC * np.array([np.cos(b), -np.sin(b), 0.0])
    return np.array([N, H, C, S])


def build():
    out = []
    g = thiirane_geometry(**TIIR)
    out.append((ReferenceMolecule(
        key="thiirane", name="Thiirane", formula="C2H4S",
        elems=["S", "C", "C", "H", "H", "H", "H"], geometry=g,
        masses=np.array([M_S32, M_C12, M_C12, M_H, M_H, M_H, M_H]), species=[],
        structure_source=SRC.format(t=1), structure_type="r_e", geometry_re_uncertainty_ma=0.1 / T95,
        constants_source=NOTE, bonds={"S-C": [(0, 1), (0, 2)]}, angles={}),
        {"r(S-C)": (lambda x: _dist(x, 0, 1), TIIR["r_SC"]), "r(S-C')": (lambda x: _dist(x, 0, 2), TIIR["r_SC"]),
         "r(C-H)": (lambda x: [_dist(x, 1, 3), _dist(x, 1, 4), _dist(x, 2, 5), _dist(x, 2, 6)], TIIR["r_CH"]),
         "a(C-S-C)": (lambda x: _ang(x, 1, 0, 2), TIIR["a_CSC"]),
         "a(S-C-H)": (lambda x: [_ang(x, 0, 1, 3), _ang(x, 0, 1, 4), _ang(x, 0, 2, 5), _ang(x, 0, 2, 6)], TIIR["a_SCH"]),
         "a(H-C-H)": (lambda x: [_ang(x, 3, 1, 4), _ang(x, 5, 2, 6)], TIIR["a_HCH"])}))
    g = thioketene_geometry(**TKET)
    out.append((ReferenceMolecule(
        key="thioketene", name="Thioketene", formula="H2CCS",
        elems=["S", "C", "C", "H", "H"], geometry=g,
        masses=np.array([M_S32, M_C12, M_C12, M_H, M_H]), species=[],
        structure_source=SRC.format(t=2), structure_type="r_e", geometry_re_uncertainty_ma=0.4 / T95,
        constants_source=NOTE, bonds={"S-C": [(0, 1)]}, angles={}),
        {"r(S-C)": (lambda x: _dist(x, 0, 1), TKET["r_SC"]), "r(C-C)": (lambda x: _dist(x, 1, 2), TKET["r_CC"]),
         "r(C-H)": (lambda x: [_dist(x, 2, 3), _dist(x, 2, 4)], TKET["r_CH"]),
         "a(C-C-H)": (lambda x: [_ang(x, 1, 2, 3), _ang(x, 1, 2, 4)], TKET["a_CCH"]),
         "a(S-C-C) linear": (lambda x: _ang(x, 0, 1, 2), 180.0)}))
    g, worst = thiadiazole134_geometry(**T134)
    assert worst < 1e-9, worst
    out.append((ReferenceMolecule(
        key="thiadiazole_134", name="1,3,4-Thiadiazole", formula="C2H2N2S",
        elems=["S", "C", "N", "N", "C", "H", "H"], geometry=g,
        masses=np.array([M_S32, M_C12, M_N14, M_N14, M_C12, M_H, M_H]), species=[],
        structure_source=SRC.format(t=1), structure_type="r_e", geometry_re_uncertainty_ma=0.2 / T95,
        constants_source=NOTE, bonds={"S-C": [(0, 1), (0, 4)]}, angles={}),
        {"r(S-C)": (lambda x: [_dist(x, 0, 1), _dist(x, 0, 4)], T134["r_SC"]),
         "r(C-N)": (lambda x: [_dist(x, 1, 2), _dist(x, 4, 3)], T134["r_CN"]),
         "r(C-H)": (lambda x: [_dist(x, 1, 5), _dist(x, 4, 6)], T134["r_CH"]),
         "a(C-S-C)": (lambda x: _ang(x, 1, 0, 4), T134["a_CSC"]),
         "a(S-C-N)": (lambda x: [_ang(x, 0, 1, 2), _ang(x, 0, 4, 3)], T134["a_SCN"]),
         "a(S-C-H)": (lambda x: [_ang(x, 0, 1, 5), _ang(x, 0, 4, 6)], T134["a_SCH"])}))
    g, worst = thiadiazole123_geometry(**T123)
    assert worst < 1e-9, worst
    out.append((ReferenceMolecule(
        key="thiadiazole_123", name="1,2,3-Thiadiazole", formula="C2H2N2S",
        elems=["S", "N", "N", "C", "C", "H", "H"], geometry=g,
        masses=np.array([M_S32, M_N14, M_N14, M_C12, M_C12, M_H, M_H]), species=[],
        structure_source=SRC.format(t=1), structure_type="r_e", geometry_re_uncertainty_ma=0.4 / T95,
        constants_source=NOTE, bonds={"C-S": [(4, 0)]}, angles={}),
        {"r(S-N)": (lambda x: _dist(x, 0, 1), T123["r_SN"]), "r(N-N)": (lambda x: _dist(x, 1, 2), T123["r_NN"]),
         "r(N-C)": (lambda x: _dist(x, 2, 3), T123["r_NC"]), "r(C-S)": (lambda x: _dist(x, 4, 0), T123["r_CS"]),
         "r(C4-H)": (lambda x: _dist(x, 3, 5), T123["r_C4H"]), "r(C5-H)": (lambda x: _dist(x, 4, 6), T123["r_C5H"]),
         "a(C-S-N)": (lambda x: _ang(x, 4, 0, 1), T123["a_CSN"]), "a(N-N-C)": (lambda x: _ang(x, 1, 2, 3), T123["a_NNC"]),
         "a(S-N-N)": (lambda x: _ang(x, 0, 1, 2), T123["a_SNN"]), "a(N-C-H)": (lambda x: _ang(x, 2, 3, 5), T123["a_NCH"]),
         "a(S-C-H)": (lambda x: _ang(x, 0, 4, 6), T123["a_SCH"])}))
    g, worst = thiadiazole124_geometry(**T124)
    assert worst < 1e-9, worst
    out.append((ReferenceMolecule(
        key="thiadiazole_124", name="1,2,4-Thiadiazole", formula="C2H2N2S",
        elems=["S", "N", "C", "N", "C", "H", "H"], geometry=g,
        masses=np.array([M_S32, M_N14, M_C12, M_N14, M_C12, M_H, M_H]), species=[],
        structure_source=SRC.format(t=1), structure_type="r_e", geometry_re_uncertainty_ma=0.6 / T95,
        constants_source=NOTE, bonds={"C-S": [(4, 0)]}, angles={}),
        {"r(S1-N2)": (lambda x: _dist(x, 0, 1), T124["r_S1N2"]), "r(N2-C3)": (lambda x: _dist(x, 1, 2), T124["r_N2C3"]),
         "r(N4-C5)": (lambda x: _dist(x, 3, 4), T124["r_N4C5"]), "r(C5-S1)": (lambda x: _dist(x, 4, 0), T124["r_C5S1"]),
         "r(C3-H)": (lambda x: _dist(x, 2, 5), T124["r_C3H"]), "r(C5-H)": (lambda x: _dist(x, 4, 6), T124["r_C5H"]),
         "a(C5-S1-N2)": (lambda x: _ang(x, 4, 0, 1), T124["a_C5S1N2"]), "a(S1-N2-C3)": (lambda x: _ang(x, 0, 1, 2), T124["a_S1N2C3"]),
         "a(N4-C5-S1)": (lambda x: _ang(x, 3, 4, 0), T124["a_N4C5S1"]), "a(N2-C3-H)": (lambda x: _ang(x, 1, 2, 5), T124["a_N2C3H"]),
         "a(S1-C5-H)": (lambda x: _ang(x, 0, 4, 6), T124["a_S1C5H"])}))
    g = hncs_geometry(**HNCS)
    out.append((ReferenceMolecule(
        key="isothiocyanic_acid", name="Isothiocyanic acid", formula="HNCS",
        elems=["N", "H", "C", "S"], geometry=g,
        masses=np.array([M_N14, M_H, M_C12, M_S32]), species=[],
        structure_source=SRC.format(t=2), structure_type="r_e", geometry_re_uncertainty_ma=0.7 / T95,
        constants_source=NOTE, bonds={"C-S": [(2, 3)]}, angles={}),
        {"r(S-C)": (lambda x: _dist(x, 2, 3), HNCS["r_SC"]), "r(C-N)": (lambda x: _dist(x, 0, 2), HNCS["r_CN"]),
         "r(N-H)": (lambda x: _dist(x, 0, 1), HNCS["r_NH"]), "a(S-C-N)": (lambda x: _ang(x, 3, 2, 0), HNCS["a_SCN"]),
         "a(H-N-C)": (lambda x: _ang(x, 1, 0, 2), HNCS["a_HNC"])}))
    return out


CALIBRATION_CS = [m for m, _ in build()]

if __name__ == "__main__":
    worst_all = 0.0
    for mol, checks in build():
        print(f"{mol.key}: bonds {mol.bonds}")
        for name, (fn, want) in checks.items():
            got = np.atleast_1d(fn(mol.geometry))
            err = float(np.max(np.abs(got - want)))
            worst_all = max(worst_all, err)
            print(f"   {name:<16} want {want:9.4f}  got {np.round(got, 6)}  max|err| {err:.1e}")
        ic = mol.internal_coordinates(mol.geometry)
        print("   internal_coordinates:", {k: round(v, 6) for k, v in ic.items()})
        if mol.key == "thiadiazole_134":
            print(f"   (closure) r(N-N) = {_dist(mol.geometry, 2, 3):.4f}")
        if mol.key == "thiadiazole_123":
            print(f"   (closure) r(C4-C5) = {_dist(mol.geometry, 3, 4):.4f}")
        if mol.key == "thiadiazole_124":
            g = mol.geometry
            print(f"   (closure) r(C3-N4) = {_dist(g, 2, 3):.4f}; exterior: N4-C3-H3 {_ang(g, 3, 2, 5):.2f}, N4-C5-H5 {_ang(g, 3, 4, 6):.2f}")
        if mol.key == "isothiocyanic_acid":
            g = mol.geometry
            print(f"   trans: H y {g[1, 1]:+.3f}, S y {g[3, 1]:+.3f}")
        print(f"   1-sigma uncertainty {mol.geometry_re_uncertainty_ma:.3f} mA")
    print("worst |err| over every tabulated parameter:", worst_all)
