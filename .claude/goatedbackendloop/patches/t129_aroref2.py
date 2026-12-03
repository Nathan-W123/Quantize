"""(T-129) Aromatic C-C calibration references: pyridazine (T-127, aroref.py) + benzene.

Benzene: Esselman, Zdanovskaia, Owen, Stanton, Woods, McMahon, J. Am. Chem. Soc. 2023, 145, 21785
(doi 10.1021/jacs.3c03109; open copy https://par.nsf.gov/servlets/purl/10500792, local
t129/src_A/par_10500792/paper.pdf), Table 2 'Semi-experimental Equilibrium (reSE), Diffraction (rg),
and Mass-Dependent (rm) Structures of Benzene', row 'reSE this work', vibration-rotation and
electron-mass corrections at CCSD(T)/cc-pCVTZ, 11 isotopologues: R(C-C) 1.39134(2), R(C-H)
1.08093(10) A, 2 sigma (footnote b); recommended 1.3913(1) / 1.0809(1) (level not stated, called
conservative). D6h, all angles 120 deg. Contributes ONLY its C-C bond (order 1.5).
geometry_re_uncertainty_ma: 0.1 (the recommended value's printed uncertainty, the larger of the two).
"""
from __future__ import annotations

import numpy as np

from aroref import CALIBRATION_ARO as _PYRIDAZINE, ORDER_ARO as _ORDER_PYRIDAZINE
from dev.monofluoro_references import M_C12, M_H, ReferenceMolecule

R_CC, R_CH = 1.39134, 1.08093
SRC = ("Esselman et al. 2023, J. Am. Chem. Soc. 145, 21785, Table 2, r_e^SE this work "
       "(CCSD(T)/cc-pCVTZ corrections, 2-sigma)")
NOTE = "calibration-only (T-129): contributes its aromatic C-C bond to the offsets pool; no constants fitted"


def geometry(r_cc=R_CC, r_ch=R_CH):
    a = np.radians(60.0 * np.arange(6))
    ring = np.c_[r_cc * np.cos(a), r_cc * np.sin(a), np.zeros(6)]          # hexagon radius = side
    hs = np.c_[(r_cc + r_ch) * np.cos(a), (r_cc + r_ch) * np.sin(a), np.zeros(6)]
    return np.r_[ring, hs]


BENZENE = ReferenceMolecule(
    key="benzene", name="Benzene", formula="C6H6", elems=["C"] * 6 + ["H"] * 6, geometry=geometry(),
    masses=np.array([M_C12] * 6 + [M_H] * 6), species=[], structure_source=SRC, structure_type="r_e",
    geometry_re_uncertainty_ma=0.1, constants_source=NOTE,
    bonds={"C-C": [(i, (i + 1) % 6) for i in range(6)]}, angles={})

CALIBRATION_ARO = list(_PYRIDAZINE) + [BENZENE]
ORDER_ARO = dict(_ORDER_PYRIDAZINE, benzene={"C-C": 1.5})

if __name__ == "__main__":
    g = BENZENE.geometry
    cc = [np.linalg.norm(g[i] - g[(i + 1) % 6]) for i in range(6)]
    ch = [np.linalg.norm(g[i] - g[i + 6]) for i in range(6)]
    print("C-C", min(cc), max(cc), "C-H", min(ch), max(ch))
