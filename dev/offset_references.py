"""Equilibrium references for the bond-class offsets (decision D-493).

Every neutral, closed-shell molecule of Piccardo, Penocchio, Puzzarini, Biczysko
and Barone, J. Phys. Chem. A 119, 2058 (2015), doi:10.1021/jp511432m, that is
not a held-out molecule or another conformer of one: Table 1 (CCSD(T) column)
and Table 4 (literature column). Read in the open accepted manuscript.

They are calibration-only: no rotational constants, never fitted or scored.
Each carries the printed value and uncertainty of every bond, and names (pools)
only the bonds whose own printed uncertainty is within the reference bar
(RE_REFERENCE_MAX_UNCERTAINTY_MA, 0.5 mA). The paper does not state the level of
its uncertainties; they are read as printed. The other bonds are still needed to
build the geometry the theory search starts from.

Molecules of the two tables that are absent, and why:
  ions (HCO+, HNCCN+, SH3+)                      not neutral
  water, HCN, CH2ClF, vinyl fluoride             already in the pool
  formaldehyde, aziridine, benzene, furan, thiophene, maleic anhydride,
    dimethyl ether, trans-acrolein, trans-formic acid        held out
  cis-acrolein, cis-formic acid                  conformers of held-out molecules
  ethene, butadiene, cyclopropane, CCl2F2        no bond within the bar
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from dev.monofluoro_references import (
    M_C12, M_CL35, M_F, M_H, M_N14, M_O16, RE_REFERENCE_MAX_UNCERTAINTY_MA, ReferenceMolecule)

_MASS = {"H": M_H, "C": M_C12, "N": M_N14, "O": M_O16, "F": M_F, "Cl": M_CL35}
_SOURCE = ("r_e^SE, Piccardo et al., J. Phys. Chem. A 119, 2058 (2015), doi:10.1021/jp511432m, "
           "Table {table} ({column} column)")


def _angle(x, i, j, k):
    a, b = x[i] - x[j], x[k] - x[j]
    return np.arctan2(np.linalg.norm(np.cross(a, b)), a @ b)


def _dihedral(x, i, j, k, m):
    b0, b1, b2 = x[i] - x[j], x[k] - x[j], x[m] - x[k]
    b1 = b1 / np.linalg.norm(b1)
    v, w = b0 - (b0 @ b1) * b1, b2 - (b2 @ b1) * b1
    return np.arctan2(np.cross(b1, v) @ w, v @ w)


def _place(rows):
    """Cartesians from Z-matrix rows (atom, bond to, r, angle to, deg, dihedral to, deg)."""
    x = np.zeros((len(rows), 3))
    for n, row in enumerate(rows):
        if n == 0:
            continue
        i, r = row[0], row[1]
        if n == 1:
            x[n] = x[i] + [0.0, 0.0, r]
            continue
        j, a = row[2], np.radians(row[3])
        e = x[j] - x[i]
        e /= np.linalg.norm(e)
        if n == 2 or len(row) == 4:
            p = np.array([1.0, 0.0, 0.0])
            d = 0.0
        else:
            p = x[row[4]] - x[j]
            d = np.radians(row[5])
        p = p - (p @ e) * e
        p /= np.linalg.norm(p)
        q = np.cross(e, p)
        x[n] = x[i] + r * (np.cos(a) * e + np.sin(a) * (np.cos(d) * p + np.sin(d) * q))
    return x


def _refine(elems, x0, bonds, angles):
    """The geometry nearest ``x0`` with exactly the printed bond lengths, and
    the printed angles (over-determined in a ring: they are rounded) fitted.

    It keeps the start's point group. The printed values alone do not: one angle
    leaves a ring's H free to leave the plane, and H-C-O with H-C-H leaves a CH2
    free to twist."""
    from scipy.optimize import least_squares
    root = str(Path(__file__).resolve().parents[1] / ".github")
    if root not in sys.path:
        sys.path.insert(0, root)
    from backend.symmetry import create_symmetry
    x0 = np.asarray(x0, float)
    n = len(x0)
    group = create_symmetry("auto", list(elems), x0)
    keep = None if group.point_group == "C1" else np.asarray(group.projection, float)

    def full(p):
        return x0 + (p if keep is None else keep @ p).reshape(n, 3)

    def res(p):
        x = full(p)
        return np.array([1e4 * (np.linalg.norm(x[i] - x[j]) - r) for (i, j), r in bonds]
                        + [_angle(x, *t) - np.radians(a) for t, a in angles]
                        + list(1e-7 * p))

    sol = least_squares(res, np.zeros(3 * n), x_scale=1.0, xtol=1e-15, ftol=1e-15, gtol=1e-15,
                        max_nfev=2000)
    x = full(sol.x)
    db = max(abs(np.linalg.norm(x[i] - x[j]) - r) for (i, j), r in bonds)
    da = max([abs(np.degrees(_angle(x, *t)) - a) for t, a in angles] or [0.0])
    if db > 1e-6 or da > 0.06:
        raise RuntimeError(f"reference geometry not met: bonds {db:.1e} A, angles {da:.3f} deg")
    return x


def _reference(key, name, formula, elems, table, start, lengths, angles=()):
    """``lengths``: {bond name: (r in A, printed uncertainty in mA, [atom pairs])}."""
    bonds = [(p, r) for r, _u, pairs in lengths.values() for p in pairs]
    x = _refine(elems, start, bonds, [(t, a) for a, ts in angles for t in ts])
    pooled = {k: v for k, v in lengths.items() if v[1] <= RE_REFERENCE_MAX_UNCERTAINTY_MA}
    if not pooled:
        raise ValueError(f"{key}: no bond within the reference bar")
    src = _SOURCE.format(table=table, column={1: "CCSD(T)", 4: "literature"}[table])
    vals = ", ".join(f"{k} {r:.6g}({u:g} mA)" for k, (r, u, _p) in lengths.items())
    return ReferenceMolecule(
        key=key, name=name, formula=formula, elems=list(elems), geometry=x,
        masses=np.array([_MASS[e] for e in elems]), species=[],
        structure_source=f"{src}: {vals}",
        structure_type="r_e",
        geometry_re_uncertainty_ma=max(u for _r, u, _p in pooled.values()),
        constants_source="none: calibration-only entry, nothing is fitted",
        bonds={k: list(p) for k, (_r, _u, p) in pooled.items()}, angles={})


def _linear(z):
    return np.array([[0.0, 0.0, v] for v in np.cumsum([0.0, *z])])


def _ring5(h_atoms):
    """A planar five-ring of atoms 0-4 in order, then one H on each named atom."""
    t = np.radians(90 + 72 * np.arange(5))
    ring = np.c_[1.15 * np.cos(t), 1.15 * np.sin(t), np.zeros(5)]
    return np.vstack([ring, *[ring[i] * 2.0 for i in h_atoms]])


def _build():
    out = []
    add = lambda *a, **k: out.append(_reference(*a, **k))  # noqa: E731

    # ---- Table 1, CCSD(T) column ----
    add("hydrogen_isocyanide", "Hydrogen isocyanide", "HNC", ["H", "N", "C"], 1, _linear([0.9954, 1.1685]),
        {"H-N": (0.9954, 0.1, [(0, 1)]), "N-C": (1.1685, 0.1, [(1, 2)])}, [(180.0, [(0, 1, 2)])])
    add("acetylene", "Acetylene", "C2H2", ["H", "C", "C", "H"], 1, _linear([1.0617, 1.2030, 1.0617]),
        {"C#C": (1.2030, 0.1, [(1, 2)]), "C-H": (1.0617, 0.1, [(0, 1), (2, 3)])},
        [(180.0, [(0, 1, 2), (1, 2, 3)])])
    add("diacetylene", "Diacetylene", "C4H2", ["H", "C", "C", "C", "C", "H"], 1,
        _linear([1.0615, 1.2084, 1.3727, 1.2084, 1.0615]),
        {"C#C": (1.2084, 0.3, [(1, 2), (3, 4)]), "C-C": (1.3727, 0.4, [(2, 3)]),
         "C-H": (1.0615, 0.1, [(0, 1), (4, 5)])},
        [(180.0, [(0, 1, 2), (1, 2, 3), (2, 3, 4), (3, 4, 5)])])
    t = np.radians([0.0, 120.0, 240.0])
    add("ammonia", "Ammonia", "NH3", ["N", "H", "H", "H"], 1,
        np.vstack([[0.0, 0.0, 0.0], np.c_[0.94 * np.cos(t), 0.94 * np.sin(t), np.full(3, -0.38)]]),
        {"N-H": (1.0110, 0.2, [(0, 1), (0, 2), (0, 3)])}, [(106.94, [(1, 0, 2), (1, 0, 3), (2, 0, 3)])])
    c, s = 1.0807 * np.cos(np.radians(118.26 / 2)), 1.0807 * np.sin(np.radians(118.26 / 2))
    add("allene", "Allene", "C3H4", ["C", "C", "C", "H", "H", "H", "H"], 1,
        np.array([[0, 0, 0], [0, 0, 1.3066], [0, 0, -1.3066], [s, 0, 1.3066 + c], [-s, 0, 1.3066 + c],
                  [0, s, -1.3066 - c], [0, -s, -1.3066 - c]], float),
        {"C=C": (1.3066, 0.1, [(0, 1), (0, 2)]), "C-H": (1.0807, 0.1, [(1, 3), (1, 4), (2, 5), (2, 6)])},
        [(180.0, [(1, 0, 2)]), (118.26, [(3, 1, 4), (5, 2, 6)])])
    # C1, C2, Cl, F, H1, H2: Cl and F cis.
    add("cis_chlorofluoroethene", "cis-1-Chloro-2-fluoroethylene", "C2H2ClF", ["C", "C", "Cl", "F", "H", "H"], 1,
        _place([(), (0, 1.3244), (0, 1.7129, 1, 123.08), (1, 1.3313, 0, 122.56, 2, 0.0),
                (0, 1.0795, 1, 121.08, 3, 180.0), (1, 1.0796, 0, 123.49, 2, 180.0)]),
        {"C=C": (1.3244, 0.2, [(0, 1)]), "C-Cl": (1.7129, 0.2, [(0, 2)]), "C-F": (1.3313, 0.2, [(1, 3)]),
         "C1-H": (1.0795, 0.2, [(0, 4)]), "C2-H": (1.0796, 0.1, [(1, 5)])},
        [(123.08, [(2, 0, 1)]), (121.08, [(4, 0, 1)]), (122.56, [(3, 1, 0)]), (123.49, [(5, 1, 0)])])
    # O, C, C, then two H per carbon above and below the ring.
    h = 1.4609 / 2
    add("oxirane", "Oxirane", "C2H4O", ["O", "C", "C", "H", "H", "H", "H"], 1,
        np.array([[0, 0, 1.227], [h, 0, 0], [-h, 0, 0], [h + 0.53, 0.918, -0.2], [h + 0.53, -0.918, -0.2],
                  [-h - 0.53, 0.918, -0.2], [-h - 0.53, -0.918, -0.2]], float),
        {"C-C": (1.4609, 0.2, [(1, 2)]), "C-O": (1.4274, 0.1, [(0, 1), (0, 2)]),
         "C-H": (1.0816, 0.2, [(1, 3), (1, 4), (2, 5), (2, 6)])},
        [(61.56, [(1, 0, 2)]), (116.25, [(3, 1, 4), (5, 2, 6)]),
         (114.87, [(3, 1, 0), (4, 1, 0), (5, 2, 0), (6, 2, 0)])])
    h = 1.5133 / 2
    add("dioxirane", "Dioxirane", "CH2O2", ["C", "O", "O", "H", "H"], 1,
        np.array([[0, 0, 1.16], [h, 0, 0], [-h, 0, 0], [0, 0.925, 1.73], [0, -0.925, 1.73]], float),
        {"C-O": (1.3846, 0.5, [(0, 1), (0, 2)]), "O-O": (1.5133, 0.5, [(1, 2)]),
         "C-H": (1.0853, 1.5, [(0, 3), (0, 4)])}, [(117.03, [(3, 0, 4)])])
    add("trans_glyoxal", "trans-Glyoxal", "C2H2O2", ["C", "C", "O", "O", "H", "H"], 1,
        _place([(), (0, 1.5157), (0, 1.2046, 1, 121.17), (1, 1.2046, 0, 121.17, 2, 180.0),
                (0, 1.1006, 1, 115.23, 3, 0.0), (1, 1.1006, 0, 115.23, 2, 0.0)]),
        {"C=O": (1.2046, 0.1, [(0, 2), (1, 3)]), "C-C": (1.5157, 0.1, [(0, 1)]),
         "C-H": (1.1006, 0.1, [(0, 4), (1, 5)])},
        [(115.23, [(4, 0, 1), (5, 1, 0)]), (123.60, [(2, 0, 4), (3, 1, 5)])])
    # C1=C2, C3, C4 (C2-C3, C3-C4, C4-C1), H1, H2, two H on C3 and on C4.
    a, b = 1.3406 / 2, 1.5639 / 2
    y = 1.5100
    add("cyclobutene", "Cyclobutene", "C4H6", ["C"] * 4 + ["H"] * 6, 1,
        np.array([[a, 0, 0], [-a, 0, 0], [-b, y, 0], [b, y, 0], [a + 0.78, -0.75, 0], [-a - 0.78, -0.75, 0],
                  [-b - 0.45, y + 0.45, 0.89], [-b - 0.45, y + 0.45, -0.89],
                  [b + 0.45, y + 0.45, 0.89], [b + 0.45, y + 0.45, -0.89]], float),
        {"C=C": (1.3406, 0.1, [(0, 1)]), "C2-C3": (1.5141, 0.1, [(1, 2), (0, 3)]),
         "C3-C4": (1.5639, 0.1, [(2, 3)]), "C1-H": (1.0805, 0.1, [(0, 4), (1, 5)]),
         "C3-H": (1.0894, 0.1, [(2, 6), (2, 7), (3, 8), (3, 9)])},
        [(94.23, [(0, 1, 2), (1, 0, 3)]), (133.42, [(0, 1, 5), (1, 0, 4)]),
         (114.64, [(3, 2, 6), (3, 2, 7), (2, 3, 8), (2, 3, 9)]), (109.09, [(6, 2, 7), (8, 3, 9)])])
    # N1, N2, C3, C4, C5, C6 (N2-C3, C3-C4, C4-C5), H3-H6. The N-N length is not listed.
    r6 = np.radians(120 - 60 * np.arange(6))
    ring = np.c_[1.36 * np.cos(r6), 1.36 * np.sin(r6), np.zeros(6)]
    add("pyridazine", "Pyridazine", "C4H4N2", ["N", "N", "C", "C", "C", "C"] + ["H"] * 4, 1,
        np.vstack([ring, *[ring[i] * 1.8 for i in (2, 3, 4, 5)]]),
        {"N-C": (1.3302, 1.2, [(1, 2), (0, 5)]), "C3-C4": (1.3938, 1.2, [(2, 3), (5, 4)]),
         "C4-C5": (1.3761, 1.6, [(3, 4)]), "C4-H": (1.0802, 0.4, [(3, 7), (4, 8)]),
         "C3-H": (1.0810, 0.3, [(2, 6), (5, 9)])},
        [(116.85, [(2, 3, 4), (5, 4, 3)]), (123.86, [(1, 2, 3), (0, 5, 4)]),
         (121.35, [(3, 2, 6), (4, 5, 9)]), (122.37, [(4, 3, 7), (3, 4, 8)])])

    # ---- Table 4, literature column ----
    def ch2x2(key, name, formula, x, r_cx, u_cx, r_ch, u_ch, a_xcx, a_hch):
        p, q = np.radians(a_xcx / 2), np.radians(a_hch / 2)
        g = [[0, 0, 0], [r_cx * np.sin(p), 0, r_cx * np.cos(p)], [-r_cx * np.sin(p), 0, r_cx * np.cos(p)],
             [0, r_ch * np.sin(q), -r_ch * np.cos(q)], [0, -r_ch * np.sin(q), -r_ch * np.cos(q)]]
        add(key, name, formula, ["C", x, x, "H", "H"], 4, np.array(g, float),
            {f"C-{x}": (r_cx, u_cx, [(0, 1), (0, 2)]), "C-H": (r_ch, u_ch, [(0, 3), (0, 4)])},
            [(a_xcx, [(1, 0, 2)]), (a_hch, [(3, 0, 4)])])
    ch2x2("difluoromethane", "Difluoromethane", "CH2F2", "F", 1.35323, 0.01, 1.08703, 0.03, 108.282, 113.442)
    ch2x2("dichloromethane", "Dichloromethane", "CH2Cl2", "Cl", 1.76425, 0.03, 1.0816, 0.2, 112.166, 111.772)
    add("chlorodifluoromethane", "Chlorodifluoromethane", "CHClF2", ["C", "Cl", "F", "F", "H"], 4,
        _place([(), (0, 1.7560), (0, 1.3363, 1, 109.62), (0, 1.3363, 1, 109.62, 2, 119.0),
                (0, 1.0850, 1, 109.60, 2, -120.5)]),
        {"C-Cl": (1.7560, 0.9, [(0, 1)]), "C-F": (1.3363, 0.5, [(0, 2), (0, 3)]), "C-H": (1.0850, 1.1, [(0, 4)])},
        [(109.62, [(1, 0, 2), (1, 0, 3)]), (109.60, [(4, 0, 1)]), (109.97, [(4, 0, 2), (4, 0, 3)]),
         (108.06, [(2, 0, 3)])])
    # C2 (carries O), C1, O, H(O), H(C2), Hcis and Htrans on C1 (to O); syn: O-H toward C1.
    add("vinyl_alcohol", "syn-Vinyl alcohol", "C2H4O", ["C", "C", "O", "H", "H", "H", "H"], 4,
        _place([(), (0, 1.3312), (0, 1.3594, 1, 126.297), (2, 0.9604, 0, 108.81, 1, 0.0),
                (0, 1.0794, 1, 122.65, 3, 180.0), (1, 1.0816, 0, 121.90, 2, 0.0),
                (1, 1.0772, 0, 119.59, 2, 180.0)]),
        {"O-H": (0.9604, 0.2, [(2, 3)]), "C-O": (1.3594, 0.8, [(0, 2)]), "C2-H": (1.0794, 0.4, [(0, 4)]),
         "C=C": (1.3312, 0.9, [(0, 1)]), "C1-Hcis": (1.0816, 0.2, [(1, 5)]),
         "C1-Htrans": (1.0772, 0.4, [(1, 6)])},
        [(108.81, [(0, 2, 3)]), (122.65, [(1, 0, 4)]), (126.297, [(1, 0, 2)]), (121.90, [(0, 1, 5)]),
         (119.59, [(0, 1, 6)])])
    # C1=C2-C3; Hcis on C1 is cis to C3; one methyl H eclipses C=C.
    add("propene", "Propene", "C3H6", ["C", "C", "C"] + ["H"] * 6, 4,
        _place([(), (0, 1.3310), (1, 1.4956, 0, 124.47), (0, 1.0834, 1, 121.08, 2, 0.0),
                (0, 1.0805, 1, 121.55, 2, 180.0), (1, 1.0857, 0, 118.75, 2, 180.0),
                (2, 1.0862, 1, 111.10, 0, 0.0), (2, 1.0949, 1, 110.53, 0, 121.08),
                (2, 1.0949, 1, 110.53, 0, -121.08)]),
        {"C=C": (1.3310, 0.7, [(0, 1)]), "C-C": (1.4956, 0.7, [(1, 2)]), "C1-Hcis": (1.0834, 0.6, [(0, 3)]),
         "C1-Htrans": (1.0805, 1.2, [(0, 4)]), "C2-H": (1.0857, 0.4, [(1, 5)]),
         "C3-Hplane": (1.0862, 0.8, [(2, 6)]), "C3-Hout": (1.0949, 0.9, [(2, 7), (2, 8)])},
        [(124.47, [(0, 1, 2)]), (121.08, [(1, 0, 3)]), (121.55, [(1, 0, 4)]), (118.75, [(0, 1, 5)]),
         (111.10, [(1, 2, 6)]), (110.53, [(1, 2, 7), (1, 2, 8)])])
    # C1=C2-C3=C4-C5=C6 (tTt about the C-C bonds, cis about C3=C4), H's in atom order.
    add("cis_hexatriene", "cis-1,3,5-Hexatriene", "C6H8", ["C"] * 6 + ["H"] * 8, 4,
        _place([(), (0, 1.33993), (1, 1.45041, 0, 122.755), (2, 1.34997, 1, 126.273, 0, 180.0),
                (3, 1.45041, 2, 126.273, 1, 0.0), (4, 1.33993, 3, 122.755, 2, 180.0),
                (0, 1.08255, 1, 121.017, 2, 0.0), (0, 1.07982, 1, 121.456, 2, 180.0),
                (1, 1.08788, 0, 119.320, 2, 180.0), (2, 1.08417, 3, 118.035, 1, 180.0),
                (3, 1.08417, 2, 118.035, 4, 180.0), (4, 1.08788, 5, 119.320, 3, 180.0),
                (5, 1.08255, 4, 121.017, 3, 0.0), (5, 1.07982, 4, 121.456, 3, 180.0)]),
        {"C1=C2": (1.33993, 0.28, [(0, 1), (5, 4)]), "C2-C3": (1.45041, 0.38, [(1, 2), (4, 3)]),
         "C3=C4": (1.34997, 0.87, [(2, 3)]), "C1-Hcis": (1.08255, 0.35, [(0, 6), (5, 12)]),
         "C1-Htrans": (1.07982, 0.28, [(0, 7), (5, 13)]), "C2-H": (1.08788, 0.37, [(1, 8), (4, 11)]),
         "C3-H": (1.08417, 0.28, [(2, 9), (3, 10)])},
        [(122.755, [(0, 1, 2), (5, 4, 3)]), (126.273, [(1, 2, 3), (4, 3, 2)]), (121.017, [(1, 0, 6), (4, 5, 12)]),
         (121.456, [(1, 0, 7), (4, 5, 13)]), (119.320, [(0, 1, 8), (5, 4, 11)]),
         (118.035, [(3, 2, 9), (2, 3, 10)])])
    # N1, C2, C3, C4, C5, then H on each.
    add("pyrrole", "Pyrrole", "C4H5N", ["N", "C", "C", "C", "C"] + ["H"] * 5, 4, _ring5(range(5)),
        {"C-N": (1.36940, 0.17, [(0, 1), (0, 4)]), "C2-C3": (1.3723, 0.2, [(1, 2), (4, 3)]),
         "C3-C4": (1.4231, 0.4, [(2, 3)]), "N-H": (1.00086, 0.14, [(0, 5)]),
         "C2-H": (1.07532, 0.13, [(1, 6), (4, 9)]), "C3-H": (1.07527, 0.16, [(2, 7), (3, 8)])},
        [(125.096, [(5, 0, 1), (5, 0, 4)]), (109.809, [(4, 0, 1)]), (107.762, [(0, 1, 2), (0, 4, 3)]),
         (107.334, [(1, 2, 3), (4, 3, 2)]), (120.99, [(0, 1, 6), (0, 4, 9)]), (125.94, [(1, 2, 7), (4, 3, 8)])])
    # N1, N2, C3, C4, C5, then H1, H3, H4, H5.
    add("pyrazole", "Pyrazole", "C3H4N2", ["N", "N", "C", "C", "C"] + ["H"] * 4, 4, _ring5([0, 2, 3, 4]),
        {"N1-N2": (1.3431, 0.6, [(0, 1)]), "N2=C3": (1.3286, 0.7, [(1, 2)]), "C3-C4": (1.4093, 0.6, [(2, 3)]),
         "C4=C5": (1.3771, 0.8, [(3, 4)]), "C5-N1": (1.3523, 0.6, [(4, 0)]), "N1-H": (1.0014, 0.4, [(0, 5)]),
         "C3-H": (1.0755, 0.4, [(2, 6)]), "C4-H": (1.0736, 0.4, [(3, 7)]), "C5-H": (1.0740, 0.5, [(4, 8)])},
        [(104.18, [(0, 1, 2)]), (111.90, [(1, 2, 3)]), (104.46, [(2, 3, 4)]), (106.23, [(3, 4, 0)]),
         (113.24, [(4, 0, 1)]), (118.97, [(1, 0, 5)]), (119.49, [(1, 2, 6)]), (128.32, [(2, 3, 7)]),
         (121.84, [(0, 4, 8)])])
    # N1, C2, N3, C4, C5, then H1, H2, H4, H5.
    add("imidazole", "Imidazole", "C3H4N2", ["N", "C", "N", "C", "C"] + ["H"] * 4, 4, _ring5([0, 1, 3, 4]),
        {"N1-C2": (1.3612, 0.9, [(0, 1)]), "C2=N3": (1.3111, 0.8, [(1, 2)]), "N3-C4": (1.3797, 0.8, [(2, 3)]),
         "C4=C5": (1.3627, 0.8, [(3, 4)]), "C5-N1": (1.3738, 0.9, [(4, 0)]), "N1-H": (1.0008, 0.5, [(0, 5)]),
         "C2-H": (1.0759, 0.6, [(1, 6)]), "C4-H": (1.0747, 0.6, [(3, 7)]), "C5-H": (1.0764, 0.5, [(4, 8)])},
        [(111.91, [(0, 1, 2)]), (105.02, [(1, 2, 3)]), (110.60, [(2, 3, 4)]), (105.45, [(3, 4, 0)]),
         (107.02, [(4, 0, 1)]), (126.23, [(1, 0, 5)]), (122.53, [(0, 1, 6)]), (121.51, [(2, 3, 7)]),
         (121.92, [(0, 4, 8)])])
    # C(=O), O(=C), O, Cm, H(C), Hplane, Hout, Hout.
    add("methyl_formate", "cis-Methyl formate", "C2H4O2", ["C", "O", "O", "C", "H", "H", "H", "H"], 4,
        _place([(), (0, 1.2005), (0, 1.3345, 1, 125.50), (2, 1.4341, 0, 114.32, 1, 0.0),
                (0, 1.0930, 2, 109.96, 3, 180.0), (3, 1.0793, 2, 106.05, 0, 180.0),
                (3, 1.0871, 2, 110.19, 0, 60.28), (3, 1.0871, 2, 110.19, 0, -60.28)]),
        {"Cm-O": (1.4341, 0.5, [(3, 2)]), "C-O": (1.3345, 0.4, [(0, 2)]), "Cm-Hplane": (1.0793, 1.0, [(3, 5)]),
         "Cm-Hout": (1.0871, 0.3, [(3, 6), (3, 7)]), "C-H": (1.0930, 0.5, [(0, 4)]),
         "C=O": (1.2005, 0.5, [(0, 1)])},
        [(114.32, [(3, 2, 0)]), (106.05, [(2, 3, 5)]), (110.19, [(2, 3, 6), (2, 3, 7)]), (109.96, [(2, 0, 4)]),
         (125.50, [(2, 0, 1)])])
    # C1(=O), C2, O(=C1), O(H), H(C1), H, H on C2, H(O).
    add("glycolaldehyde", "cis-Glycolaldehyde", "C2H4O2", ["C", "C", "O", "O", "H", "H", "H", "H"], 4,
        _place([(), (0, 1.5003), (0, 1.2086, 1, 121.65), (1, 1.3962, 0, 111.75, 2, 0.0),
                (0, 1.1015, 1, 116.91, 3, 180.0), (1, 1.0969, 0, 108.11, 2, 122.35),
                (1, 1.0969, 0, 108.11, 2, -122.35), (3, 0.9593, 1, 106.28, 0, 0.0)]),
        {"C1=O": (1.2086, 0.4, [(0, 2)]), "C1-H": (1.1015, 0.3, [(0, 4)]), "C1-C2": (1.5003, 0.3, [(0, 1)]),
         "C2-H": (1.0969, 0.2, [(1, 5), (1, 6)]), "C2-O": (1.3962, 0.3, [(1, 3)]), "O-H": (0.9593, 0.5, [(3, 7)])},
        [(121.65, [(1, 0, 2)]), (116.91, [(1, 0, 4)]), (108.11, [(0, 1, 5), (0, 1, 6)]), (111.75, [(0, 1, 3)]),
         (106.28, [(1, 3, 7)])])
    # C1(=O), C2, O, C3, H(C1), H, H on C2, Hplane, Hout, Hout on C3.
    add("propanal", "cis-Propanal", "C3H6O", ["C", "C", "O", "C"] + ["H"] * 6, 4,
        _place([(), (0, 1.5023), (0, 1.2074, 1, 124.38), (1, 1.5164, 0, 113.60, 2, 0.0),
                (0, 1.1056, 1, 115.44, 3, 180.0), (1, 1.0949, 0, 106.95, 2, 123.77),
                (1, 1.0949, 0, 106.95, 2, -123.77), (3, 1.0884, 1, 110.66, 0, 180.0),
                (3, 1.0883, 1, 110.72, 0, 59.46), (3, 1.0883, 1, 110.72, 0, -59.46)]),
        {"C1-C2": (1.5023, 0.6, [(0, 1)]), "C2-C3": (1.5164, 0.4, [(1, 3)]), "C3-Hplane": (1.0884, 0.3, [(3, 7)]),
         "C3-Hout": (1.0883, 0.2, [(3, 8), (3, 9)]), "C2-H": (1.0949, 0.2, [(1, 5), (1, 6)]),
         "C1=O": (1.2074, 0.4, [(0, 2)]), "C1-H": (1.1056, 0.3, [(0, 4)])},
        [(110.66, [(1, 3, 7)]), (110.72, [(1, 3, 8), (1, 3, 9)]), (113.60, [(0, 1, 3)]),
         (106.95, [(0, 1, 5), (0, 1, 6)]), (124.38, [(1, 0, 2)]), (115.44, [(1, 0, 4)])])
    return out


#: The references, in the paper's table order.
CALIBRATION_RE = _build()
