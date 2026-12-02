"""(T-117) offset_corrected_geometry with bonded dihedrals held at theory too (scratch prototype).

Same objective as the repo's function (bonds -> theory - offset, angles held,
1e-4 tether), plus every dihedral i-j-k-l along named bonds held at its theory
value with the angle weight (0.02 A/deg), skipping any whose j or k angle is
near-linear (> 175 deg). Out-of-plane puckering then costs at first order.
Compares bond lengths and dihedrals with the shipped x_c (offsets.json).
"""
import json, sys
import numpy as np
from scipy.optimize import least_squares
sys.path.insert(0, ".")
import common as C
from backend.spectral.bond_offsets import bond_classes_of
sys.path.insert(0, str(C.V.parent))
from dihed import bonded_dihedrals, dihedral

def corrected(mol, theory_coords, offsets_ang, angle_weight=0.02, hold_dihedrals=True):
    x0 = np.asarray(theory_coords, dtype=float)
    classes = bond_classes_of(mol)
    L = lambda x, i, j: float(np.linalg.norm(x[j] - x[i]))
    def A(x, i, j, k):
        u, v = x[i] - x[j], x[k] - x[j]
        return float(np.degrees(np.arccos(np.clip(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)), -1, 1))))
    bt = []
    for name, pairs in mol.bonds.items():
        off = float(offsets_ang.get(classes[name], 0.0)); w = 1 / np.sqrt(len(pairs))
        bt += [(int(i), int(j), L(x0, i, j) - off, w) for i, j in pairs]
    at = []
    for name, tr in mol.angles.items():
        w = angle_weight / np.sqrt(len(tr))
        at += [(int(i), int(j), int(k), A(x0, i, j, k), w) for i, j, k in tr]
    dt = []
    if hold_dihedrals:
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
    return sol.x.reshape(x0.shape), len(dt)

if __name__ == "__main__":
    offs = json.loads((C.W / "offsets.json").read_text())["molecules"]
    keys = sys.argv[1:] or sorted(offs)
    out = {}
    for key in keys:
        m = C.molecule(key); th = C.theory_coords(key); xc = np.array(offs[key]["x_c"])
        loo = {c: v / 1e3 for c, v in offs[key]["offsets_ma"].items()} if "offsets_ma" in offs[key] else None
        # reproduce the shipped x_c first (same offsets, no dihedrals) so the comparison is like for like
        x_rep, _ = corrected(m, th, loo, hold_dihedrals=False)
        x_new, nd = corrected(m, th, loo, hold_dihedrals=True)
        icc, icn, ict = m.internal_coordinates(xc), m.internal_coordinates(x_new), m.internal_coordinates(th)
        db = {b: 1e3 * (icn[b] - icc[b]) for b in m.bonds}
        da = {a: icn[a] - icc[a] for a in m.angles}
        dd = max([abs((dihedral(x_new, *q) - dihedral(th, *q) + 180) % 360 - 180) for q in bonded_dihedrals(m)] or [0])
        rep = float(np.max(np.abs(x_rep - xc)))
        out[key] = {"reproduce_max_cart_ang": rep, "n_dihedrals": nd, "bond_new_minus_shipped_ma": db,
                    "angle_new_minus_shipped_deg": da, "max_dihedral_change_from_theory_deg": dd,
                    "x_c_planar": x_new.tolist(),
                    "bond_xc_minus_theory_ma": {b: 1e3 * (icn[b] - ict[b]) for b in m.bonds}}
        print(f"{C.METHOD} {key:<20} reproduce {rep:.1e} A; dihedrals held {nd}; max dihedral change {dd:.3f} deg; "
              f"bonds new-shipped max {max(abs(v) for v in db.values()):.3f} mA; angles max {max([abs(v) for v in da.values()] or [0]):.3f} deg")
    json.dump(out, open(C.W / f"xc_fix_{C.METHOD}.json", "w"), indent=1)
