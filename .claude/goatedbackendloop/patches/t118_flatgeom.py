"""(T-118) offset_corrected_geometry with bonded dihedrals held at theory (rings stay planar).

Same objective as .github/backend/spectral/bond_offsets.offset_corrected_geometry
(bonds -> theory - class offset, weight 1/sqrt(n) per name; angles held at
theory, weight angle_weight/sqrt(n); 1e-4 tether), plus every dihedral i-j-k-l
along named bonds held at its theory value with weight angle_weight, skipping
any whose i-j-k or j-k-l angle is > 175 deg. Copy of t117/xc_fix.corrected,
self-contained so the benchmark can be patched with it.
"""
import numpy as np
from scipy.optimize import least_squares

from backend.spectral.bond_offsets import bond_classes_of


def dihedral(x, i, j, k, l):
    b0, b1, b2 = x[i] - x[j], x[k] - x[j], x[l] - x[k]
    b1n = b1 / np.linalg.norm(b1)
    v = b0 - (b0 @ b1n) * b1n
    w = b2 - (b2 @ b1n) * b1n
    return np.degrees(np.arctan2(np.cross(b1n, v) @ w, v @ w))


def bonded_dihedrals(mol):
    adj = {}
    for prs in mol.bonds.values():
        for i, j in prs:
            adj.setdefault(i, set()).add(j)
            adj.setdefault(j, set()).add(i)
    out = set()
    for j in adj:
        for k in adj[j]:
            if j >= k:
                continue
            for i in adj[j] - {k}:
                for l in adj[k] - {j, i}:
                    out.add((i, j, k, l))
    return sorted(out)


def offset_corrected_geometry_flat(mol, theory_coords, offsets_ang, angle_weight: float = 0.02):
    x0 = np.asarray(theory_coords, dtype=float)
    classes = bond_classes_of(mol)

    def L(x, i, j):
        return float(np.linalg.norm(x[j] - x[i]))

    def A(x, i, j, k):
        u, v = x[i] - x[j], x[k] - x[j]
        return float(np.degrees(np.arccos(np.clip(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)), -1, 1))))

    bt = []
    for name, pairs in mol.bonds.items():
        off = float(offsets_ang.get(classes[name], 0.0))
        w = 1 / np.sqrt(len(pairs))
        bt += [(int(i), int(j), L(x0, i, j) - off, w) for i, j in pairs]
    at = []
    for name, tr in mol.angles.items():
        w = angle_weight / np.sqrt(len(tr))
        at += [(int(i), int(j), int(k), A(x0, i, j, k), w) for i, j, k in tr]
    dt = []
    for q in bonded_dihedrals(mol):
        i, j, k, l = q
        if A(x0, i, j, k) > 175 or A(x0, j, k, l) > 175:
            continue
        dt.append((q, dihedral(x0, *q), angle_weight))

    def res(flat):
        x = flat.reshape(x0.shape)
        r = [w * (L(x, i, j) - t) for i, j, t, w in bt]
        r += [w * (A(x, i, j, k) - t) for i, j, k, t, w in at]
        r += [w * ((dihedral(x, *q) - t + 180) % 360 - 180) for q, t, w in dt]
        r += list(1e-4 * (x - x0).ravel())
        return np.asarray(r)

    sol = least_squares(res, x0.ravel(), method="trf", xtol=1e-14, ftol=1e-14, max_nfev=4000)
    return sol.x.reshape(x0.shape)
