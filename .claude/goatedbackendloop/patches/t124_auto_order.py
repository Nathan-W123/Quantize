"""(T-124, N2) Bond orders from geometry alone, measured against the fixed hand table. Measure only.

Step 1, connectivity: atoms i, j are bonded when d_ij < TOL * (r_i + r_j) (covalent radii,
Cordero et al. 2008).
Step 2, Kekule structures: give every atom a valence; each bond carries 1 + m extra
multiplicity (m = 0, 1, 2) so that every atom's bonds sum to its valence. All such
structures are enumerated. Valences are tried in levels, and the first level that admits
at least one structure is used (every structure of that level counts):
  level 0  standard: H, F, Cl 1; O, S 2; N 3; C 4
  level 1  neutral extended: S 4 or 6 (e.g. SO2)
  level 2  one +/- pair of formal charges on top of level 0 (O+ 3, O- 1, N+ 4, N- 2,
           C+ 3, C- 3, S+ 3, S- 1) (e.g. ozone)
Step 3: a bond's order = 1 + its mean m over the structures (Pauling's bond order), and a
named bond's order = the mean over its pairs, rounded to the nearest 0.5.

    python auto_order.py      (prints every named bond; mismatches against t124/order_table.py)
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np

T = Path(__file__).resolve().parent
S = T.parent
REPO = Path("/home/user/Quantize")

COV = {"H": 0.31, "C": 0.76, "N": 0.71, "O": 0.66, "F": 0.57, "S": 1.05, "Cl": 1.02}
TOL = 1.25
STANDARD = {"H": 1, "F": 1, "Cl": 1, "O": 2, "S": 2, "N": 3, "C": 4}
EXTENDED = {"S": (4, 6)}
CHARGED = {"O": (3, 1), "N": (4, 2), "C": (3, 3), "S": (3, 1)}      # (valence as +, as -)


def connectivity(elems, xyz, tol=TOL):
    x = np.asarray(xyz, float).reshape(-1, 3)
    edges = []
    for i, j in itertools.combinations(range(len(elems)), 2):
        if elems[i] == "H" and elems[j] == "H":
            continue
        if np.linalg.norm(x[i] - x[j]) < tol * (COV[elems[i]] + COV[elems[j]]):
            edges.append((i, j))
    return edges


def kekule(n, edges, valence):
    """Every assignment of extra multiplicity m_e in {0,1,2} with sum over each atom's edges
    = valence - degree. Returns a list of tuples (one m per edge)."""
    deg = [0] * n
    for i, j in edges:
        deg[i] += 1
        deg[j] += 1
    free = [valence[a] - deg[a] for a in range(n)]
    if any(f < 0 for f in free):
        return []
    out = []
    m = [0] * len(edges)

    def rec(k, free):
        if k == len(edges):
            if all(f == 0 for f in free):
                out.append(tuple(m))
            return
        i, j = edges[k]
        for v in range(min(2, free[i], free[j]), -1, -1):
            # prune: after this edge, atom i (and j) must still be able to reach zero
            free[i] -= v
            free[j] -= v
            m[k] = v
            rest_i = sum(1 for e in edges[k + 1:] if i in e)
            rest_j = sum(1 for e in edges[k + 1:] if j in e)
            if free[i] <= 2 * rest_i and free[j] <= 2 * rest_j:
                rec(k + 1, free)
            free[i] += v
            free[j] += v
        m[k] = 0

    rec(0, list(free))
    return out


def structures(elems, edges):
    """(level, list of m-tuples) for the first level with any structure."""
    n = len(elems)
    base = [STANDARD[e] for e in elems]
    s0 = kekule(n, edges, base)
    if s0:
        return 0, s0
    ext = [a for a, e in enumerate(elems) if e in EXTENDED]
    s1 = []
    for choice in itertools.product(*[(STANDARD[elems[a]],) + EXTENDED[elems[a]] for a in ext]):
        if all(c == STANDARD[elems[a]] for a, c in zip(ext, choice)):
            continue
        v = list(base)
        for a, c in zip(ext, choice):
            v[a] = c
        s1 += kekule(n, edges, v)
    if s1:
        return 1, s1
    s2 = []
    cand = [a for a, e in enumerate(elems) if e in CHARGED]
    for p, q in itertools.permutations(cand, 2):
        v = list(base)
        v[p] = CHARGED[elems[p]][0]
        v[q] = CHARGED[elems[q]][1]
        s2 += kekule(n, edges, v)
    if s2:
        return 2, s2
    return None, []


def named_orders(mol, xyz):
    elems = list(mol.elems)
    edges = connectivity(elems, xyz)
    level, sts = structures(elems, edges)
    res = {"level": level, "n_structures": len(sts), "orders": {}, "missing_pairs": []}
    if not sts:
        return res
    mean_m = np.mean(np.array(sts, float), axis=0)
    eo = {tuple(sorted(e)): 1.0 + mm for e, mm in zip(edges, mean_m)}
    for name, prs in mol.bonds.items():
        vals = []
        for i, j in prs:
            k = tuple(sorted((int(i), int(j))))
            if k not in eo:
                res["missing_pairs"].append(f"{name} {k}")
                continue
            vals.append(eo[k])
        if vals:
            raw = float(np.mean(vals))
            res["orders"][name] = {"raw": raw, "rounded": round(raw * 2) / 2,
                                   "pairs_differ": float(np.ptp(vals)) > 1e-9}
    return res


def molecules():
    sys.path[:0] = [str(REPO / ".github"), str(REPO)]
    saved = sys.argv
    sys.argv = [saved[0], "method=hf", "basis=6-31g"]
    import dev.pyscf_backend  # noqa: F401
    import scripts.accuracy_upgrades_benchmark as AUB
    sys.argv = saved
    from dev.monofluoro_references import CALIBRATION_ONLY
    from dev.validation_references import VALIDATION_SET
    sys.path.insert(0, str(S / "t116"))
    from csref import CALIBRATION_CS
    sys.path.insert(0, str(S / "t122" / "ccref"))
    from ccref import CALIBRATION_CC
    groups = {"pool": list(AUB.benchmark_pool()), "calibration": list(CALIBRATION_ONLY),
              "C-S refs": list(CALIBRATION_CS), "C-C refs": list(CALIBRATION_CC),
              "held out": list(VALIDATION_SET)}
    return groups


def theory_caches():
    out = {}
    for tag in ("hf_6-31g", "b3lyp_6-31gd"):
        d = {}
        for root in (S / "t116" / "root", S / "t122" / "root"):
            f = root / "output" / f"theory_geometries_{tag}.json"
            if f.exists():
                d.update({k: v["coords"] for k, v in json.loads(f.read_text()).items()})
        out[tag] = d
    return out


if __name__ == "__main__":
    sys.path.insert(0, str(T))
    from order_table import order
    groups = molecules()
    caches = theory_caches()
    report = {}
    n_bonds = n_bad = 0
    for g, mols in groups.items():
        print(f"\n== {g}")
        for mol in mols:
            row = {}
            for src, xyz in [("reference", mol.geometry)] + [(t, caches[t].get(mol.key)) for t in caches]:
                if xyz is None:
                    row[src] = "no geometry"
                    continue
                row[src] = named_orders(mol, xyz)
            ref = row["reference"]
            line = []
            for name in mol.bonds:
                want = order(mol.key, name)
                got = {src: (r["orders"].get(name, {}).get("rounded") if isinstance(r, dict) else None)
                       for src, r in row.items()}
                ok = all(v == want for v in got.values() if v is not None) and got["reference"] is not None
                n_bonds += 1
                n_bad += (not ok)
                raw = ref["orders"].get(name, {}).get("raw")
                tag = "" if ok else "  <-- MISMATCH " + str(got)
                if raw is not None and abs(raw * 2 - round(raw * 2)) > 1e-9:
                    tag += f"  (raw {raw:.3f})"
                line.append(f"{name} {want}{'' if ok else '!'}{tag}")
            extra = [f"{src}: missing {r['missing_pairs']}" for src, r in row.items()
                     if isinstance(r, dict) and r["missing_pairs"]]
            print(f"  {mol.key:<20} level {ref['level']} structures {ref['n_structures']:>2} | " + "; ".join(line)
                  + ("  " + " ".join(extra) if extra else ""))
            report[mol.key] = row
    print(f"\nnamed bonds {n_bonds}, mismatches {n_bad}")
    (T / "auto_order.json").write_text(json.dumps(report, indent=1, default=str))
