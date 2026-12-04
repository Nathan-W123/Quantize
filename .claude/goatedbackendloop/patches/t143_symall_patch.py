"""(T-143) Page item 25 prototype: every quantize run start carries the point group of the unjittered
start (the theory minimum), and each jittered start is projected onto that group's symmetric subspace
before its fit. Applies only when the caller asks for symmetry 'auto' (the default)."""
import numpy as np

import backend.symmetry as SY
from backend.quantize import MolecularOptimizer

REF = {"coords": None, "elems": None}
_orig_create = SY.create_symmetry
_orig_init = MolecularOptimizer.__init__


def set_reference(coords, elems):
    REF["coords"] = np.asarray(coords, dtype=float).copy()
    REF["elems"] = list(elems)


def _ref_symmetry(elements, coords):
    ref = REF["coords"]
    if ref is None or list(elements) != REF["elems"] or np.asarray(coords).reshape(-1, 3).shape != ref.shape:
        return None
    pg, R = SY.detect_symmetry(list(elements), ref)
    return SY.PointGroupSymmetry(pg, list(elements), ref, orientation=R)


def create_symmetry(point_group, elements, coords, tol=0.5, auto_orient=True):
    if point_group is None or str(point_group).strip() == "" or str(point_group).strip().lower() == "auto":
        s = _ref_symmetry(elements, coords)
        if s is not None:
            return s
    return _orig_create(point_group, elements, coords, tol=tol, auto_orient=auto_orient)


def init(self, *a, **k):
    sym = k.get("symmetry", "auto")
    s = None
    if isinstance(sym, str) and sym.strip().lower() == "auto" and "coords" in k and "elems" in k:
        s = _ref_symmetry(k["elems"], k["coords"])
        if s is not None and s.point_group != "C1":
            k = dict(k, coords=s.symmetrize(np.asarray(k["coords"], dtype=float)))
    _orig_init(self, *a, **k)
    import os
    log = os.environ.get("QSYMLOG")
    if log:
        with open(log, "a") as fh:
            pg = getattr(self, "point_group", None)
            moved = None if s is None else float(np.max(np.abs(np.asarray(k["coords"]) - np.asarray(self.coords))))
            fh.write(f"pid {os.getpid()} group {pg} start-vs-symmetrised max {moved}\n")


SY.create_symmetry = create_symmetry
MolecularOptimizer.__init__ = init
