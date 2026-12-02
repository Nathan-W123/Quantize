"""(T-118) offset_corrected_geometry solved inside the theory minimum's point group.

The shipped objective unchanged (bonds -> theory - class offset, angles held,
1e-4 tether); the displacement from the theory minimum is restricted to the
symmetric subspace of the theory's own point group (backend.symmetry
create_symmetry('auto', ...).projection()), so the correction cannot lower the
symmetry the level of theory found (a planar ring stays planar, equivalent
atoms stay equivalent). Torsions that symmetry does not fix are left free, as
today.
"""
import numpy as np
from scipy.optimize import least_squares

from backend.spectral.bond_offsets import bond_classes_of
from backend.symmetry import create_symmetry


def offset_corrected_geometry_sym(mol, theory_coords, offsets_ang, angle_weight: float = 0.02):
    x0 = np.asarray(theory_coords, dtype=float)
    sym = create_symmetry("auto", list(mol.elems), x0)
    P = np.asarray(sym.projection, dtype=float)
    w, V = np.linalg.eigh(0.5 * (P + P.T))
    U = V[:, w > 0.5]                       # orthonormal basis of the symmetric displacements
    classes = bond_classes_of(mol)

    def L(x, i, j):
        return float(np.linalg.norm(x[j] - x[i]))

    def A(x, i, j, k):
        u, v = x[i] - x[j], x[k] - x[j]
        return float(np.degrees(np.arccos(np.clip(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)), -1.0, 1.0))))

    bt = []
    for name, pairs in mol.bonds.items():
        off = float(offsets_ang.get(classes[name], 0.0))
        wt = 1.0 / np.sqrt(len(pairs))
        bt += [(int(i), int(j), L(x0, int(i), int(j)) - off, wt) for i, j in pairs]
    at = []
    for name, triples in mol.angles.items():
        wt = angle_weight / np.sqrt(len(triples))
        at += [(int(i), int(j), int(k), A(x0, int(i), int(j), int(k)), wt) for i, j, k in triples]

    def res(y):
        x = x0 + (U @ y).reshape(x0.shape)
        r = [wt * (L(x, i, j) - t) for i, j, t, wt in bt]
        r += [wt * (A(x, i, j, k) - t) for i, j, k, t, wt in at]
        r += list(1e-4 * (x - x0).ravel())
        return np.asarray(r, dtype=float)

    sol = least_squares(res, np.zeros(U.shape[1]), method="trf", xtol=1e-14, ftol=1e-14, max_nfev=4000)
    out = x0 + (U @ sol.x).reshape(x0.shape)
    return out
