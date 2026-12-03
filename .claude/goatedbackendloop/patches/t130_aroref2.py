"""(T-130) Aromatic calibration references: pyridazine (C-C AND its ring C-N, N2-C3) + benzene (C-C).

As t125/aroref2.py (T-129), except pyridazine also names 'N2-C3': [(N2, C3), (N1, C6)], order 1.5:
Owen et al. 2021 Table 3 full data set, R(N2-C3) 1.33093(79) at 2 sigma -> 0.40 mA at 1 sigma.
Chosen after T-129 showed the aromatic C-N bonds fall back to the whole C-N class at HF (D-245).
"""
from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "t125"))
import aroref as _A  # noqa: E402  (t130's copy shadows t125's: same file)
import importlib.util as _iu  # noqa: E402

_spec = _iu.spec_from_file_location("_t125_aroref2", str(Path(__file__).resolve().parent.parent / "t125" / "aroref2.py"))
_B = _iu.module_from_spec(_spec)
_spec.loader.exec_module(_B)

_pz = _A.CALIBRATION_ARO[0]
assert _pz.key == "pyridazine"
_bonds = dict(_pz.bonds)
_bonds["N2-C3"] = [(1, 2), (0, 5)]
PYRIDAZINE_CN = dataclasses.replace(_pz, bonds=_bonds) if dataclasses.is_dataclass(_pz) else None
assert PYRIDAZINE_CN is not None, "ReferenceMolecule is not a dataclass; build it explicitly"
CALIBRATION_ARO = [PYRIDAZINE_CN, _B.BENZENE]
ORDER_ARO = {"pyridazine": {"C3-C4": 1.5, "C4-C5": 1.5, "N2-C3": 1.5}, "benzene": {"C-C": 1.5}}
