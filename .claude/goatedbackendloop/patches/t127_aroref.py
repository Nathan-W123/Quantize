"""(T-127) Calibration-only aromatic C-C reference: pyridazine.

Source: Owen, A. N.; Sahu, N.; Zdanovskaia, M. A.; ... Woods, R. C.; McMahon, R. J. J. Phys. Chem. A
2021 (jp1c06187), Table 3, column 'r_e^SE CCSD(T)/cc-pCVTZ, full data set' (18 isotopologues, the
authors' recommended structure); uncertainties printed at 2 sigma (Table 3 footnote a). The xrefit
output in the SI (pyridazine_reSE_full.out, 'Stat. Uncert.') gives the same values at 1 sigma.
Local copies: t120/src_A/pyridazine (txt/am.txt lines 409-436; si002_x/xrefit Outputs).
  R(C4-C5) 1.37675(95) -> 1 sigma 0.475 mA;  R(C3-C4) 1.39338(75) -> 0.375 mA   (both pass 0.5 mA, D-155)
  R(N2-C3) 1.33093(79); R(N1-N2) 1.33336(116), derived; R(C3-H) 1.08088(23); R(C4-H) 1.08000(24)
  C3-C4-C5 116.849(17); N2-C3-C4 123.867(32); H-C3-C4 121.361(37); H-C4-C5 122.358(28) deg
In T-120 pyridazine failed as a HELD-OUT molecule on its N1-N2 (0.58 mA at 1 sigma); here it is
calibration-only and contributes ONLY its two aromatic C-C bonds (order 1.5 by the T-124 step).
Planar C2v construction, exact for the eight independent parameters; N1-N2 follows from them
(checked against the printed 1.33336 in __main__).
"""
from __future__ import annotations

import numpy as np

from dev.monofluoro_references import M_C12, M_H, ReferenceMolecule

M_N14 = 14.003074004
SRC = ("Owen et al. 2021, J. Phys. Chem. A (jp1c06187), Table 3, r_e^SE CCSD(T)/cc-pCVTZ, full data set "
       "(2-sigma printed; 1-sigma = half)")
NOTE = "calibration-only (T-127): contributes its two aromatic C-C bonds to the offsets pool; no constants fitted"
P = {"C4-C5": 1.37675, "C3-C4": 1.39338, "N2-C3": 1.33093, "C3-H": 1.08088, "C4-H": 1.08000,
     "C3-C4-C5": 116.849, "N2-C3-C4": 123.867, "H-C3-C4": 121.361, "H-C4-C5": 122.358}
N1N2_PRINTED = 1.33336


def _dir(deg):
    a = np.radians(deg)
    return np.array([np.cos(a), np.sin(a), 0.0])


def geometry(p=P):
    """Atoms: N1, N2, C3, C4, C5, C6, H3, H4, H5, H6 (mirror x -> -x maps N1<->N2, C3<->C6, C4<->C5)."""
    C4 = np.array([p["C4-C5"] / 2, 0.0, 0.0])
    C5 = -C4
    ang_43 = 180.0 - p["C3-C4-C5"]                  # direction C4 -> C3, measured from +x
    C3 = C4 + p["C3-C4"] * _dir(ang_43)
    ang_32 = (ang_43 + 180.0) - p["N2-C3-C4"]       # C3 -> N2: rotate C3 -> C4 toward the axis
    N2 = C3 + p["N2-C3"] * _dir(ang_32)
    H4 = C4 + p["C4-H"] * _dir(180.0 + p["H-C4-C5"])
    H3 = C3 + p["C3-H"] * _dir(ang_43 + 180.0 + p["H-C3-C4"])
    m = np.array([-1.0, 1.0, 1.0])
    N1, C6, H5, H6 = N2 * m, C3 * m, H4 * m, H3 * m
    return np.array([N1, N2, C3, C4, C5, C6, H3, H4, H5, H6])


def build():
    g = geometry()
    return ReferenceMolecule(
        key="pyridazine", name="Pyridazine", formula="C4H4N2",
        elems=["N", "N", "C", "C", "C", "C", "H", "H", "H", "H"], geometry=g,
        masses=np.array([M_N14] * 2 + [M_C12] * 4 + [M_H] * 4),
        species=[], structure_source=SRC, structure_type="r_e", geometry_re_uncertainty_ma=0.475,
        constants_source=NOTE, bonds={"C3-C4": [(2, 3), (5, 4)], "C4-C5": [(3, 4)]}, angles={})


CALIBRATION_ARO = [build()]
ORDER_ARO = {"pyridazine": {"C3-C4": 1.5, "C4-C5": 1.5}}


if __name__ == "__main__":
    g = geometry()
    d = lambda i, j: float(np.linalg.norm(g[i] - g[j]))

    def a(i, j, k):
        u, v = g[i] - g[j], g[k] - g[j]
        return float(np.degrees(np.arccos(u @ v / np.linalg.norm(u) / np.linalg.norm(v))))
    N1, N2, C3, C4, C5, C6, H3, H4, H5, H6 = range(10)
    got = {"C4-C5": d(C4, C5), "C3-C4": d(C3, C4), "N2-C3": d(N2, C3), "C3-H": d(C3, H3), "C4-H": d(C4, H4),
           "C3-C4-C5": a(C3, C4, C5), "N2-C3-C4": a(N2, C3, C4), "H-C3-C4": a(H3, C3, C4), "H-C4-C5": a(H4, C4, C5)}
    worst = max(abs(got[k] - P[k]) for k in P)
    print("rebuild worst |dev|", worst)
    print("N1-N2 built", round(d(N1, N2), 5), "printed", N1N2_PRINTED, "diff mA", round(1e3 * (d(N1, N2) - N1N2_PRINTED), 3))
    print("mirror pairs: C6-C5", round(d(C6, C5), 5), "N1-C6", round(d(N1, C6), 5), "planar z max", float(np.max(np.abs(g[:, 2]))))
