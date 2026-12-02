"""Max change of every bonded dihedral (i-j-k-l along named bonds), theory -> x_c."""
import json, sys, numpy as np
sys.path.insert(0, ".")
import common as C

def dihedral(x, i, j, k, l):
    b0, b1, b2 = x[i] - x[j], x[k] - x[j], x[l] - x[k]
    b1n = b1 / np.linalg.norm(b1)
    v = b0 - (b0 @ b1n) * b1n; w = b2 - (b2 @ b1n) * b1n
    return np.degrees(np.arctan2(np.cross(b1n, v) @ w, v @ w))

def bonded_dihedrals(mol):
    adj = {}
    for prs in mol.bonds.values():
        for i, j in prs:
            adj.setdefault(i, set()).add(j); adj.setdefault(j, set()).add(i)
    out = set()
    for j in adj:
        for k in adj[j]:
            if j >= k: continue
            for i in adj[j] - {k}:
                for l in adj[k] - {j, i}:
                    out.add((i, j, k, l))
    return sorted(out)

offs = json.loads((C.W / "offsets.json").read_text())["molecules"]
res = {}
for key in sorted(offs):
    m = C.molecule(key); xc = np.array(offs[key]["x_c"]); th = C.theory_coords(key)
    ds = bonded_dihedrals(m)
    if not ds:
        res[key] = 0.0; continue
    dd = [abs((dihedral(xc, *q) - dihedral(th, *q) + 180) % 360 - 180) for q in ds]
    res[key] = max(dd)
print(C.METHOD, " ".join(f"{k}:{v:.2f}" for k, v in res.items()))
json.dump(res, open(C.W / f"dihedral_change_{C.METHOD}.json", "w"), indent=1)
