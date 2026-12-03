"""T-128: the benchmark's offsets rows for the three rings, three arms.

  head   today (t118/roots/head_*; capture t118/roots/cap_head_*)
  sym    item 22 as proposed: corrected geometry solved in the theory's group (= T-118 'flat' on rings,
         identical, T-118 cmp_sym) (t118/roots/flat_*; capture cap_flat_*)
  thsym  today's corrected geometry; the fitter given the theory minimum's symmetry (t128/roots/thsym_*)
Bond / angle: the row's hybrid_rms_ma / hybrid_rms_deg. Shape of the hybrid answer: largest
out-of-plane distance (A) and aligned RMSD to the reference (mA).
"""
import json
import sys
from pathlib import Path

import numpy as np

T = Path(__file__).resolve().parent
S = T.parent
REPO = Path("/home/user/Quantize")
sys.path[:0] = [str(REPO / ".github"), str(REPO)]
RINGS = ["pyrimidine", "thiophene", "thiazole"]


def ref(key):
    from dev.validation_references import VALIDATION_SET
    return np.asarray(next(m for m in VALIDATION_SET if m.key == key).geometry, float)


def oop(x):
    c = np.asarray(x, float) - np.mean(x, axis=0)
    return float(np.max(np.abs(c @ np.linalg.svd(c)[2][-1])))


def rmsd(a, b):
    a = np.asarray(a, float) - np.mean(a, axis=0)
    b = np.asarray(b, float) - np.mean(b, axis=0)
    U, _s, Vt = np.linalg.svd(a.T @ b)
    d = np.sign(np.linalg.det(U @ Vt))
    return float(np.sqrt(np.mean(np.sum((a @ (U @ np.diag([1.0, 1.0, d]) @ Vt) - b) ** 2, axis=1))))


def row(root, tag, key):
    f = root / "output" / f"accuracy_upgrades_{tag}_validation.json"
    if not f.exists():
        return None
    d = json.loads(f.read_text())
    return d.get(key, {}).get("offsets")


def answer(root, key):
    f = root / "capture.json"
    if not f.exists():
        return None
    caps = [c for c in json.loads(f.read_text()) if c["key"] == key]
    return np.asarray(caps[-1]["coords"], float) if caps else None


out = {}
for level, tag in (("hf", "hf_6-31g"), ("b3lyp", "b3lyp_6-31gd")):
    arms = {"head": (S / "t118" / "roots", "head", "cap_head"), "sym": (S / "t118" / "roots", "flat", "cap_flat"),
            "thsym": (T / "roots", "thsym", "thsym")}
    print(f"\n=== {level}: hybrid bond mA / angle deg | answer out-of-plane A, RMSD to ref mA   " + " | ".join(arms))
    res = {}
    for k in RINGS:
        cells, res[k] = [], {}
        for arm, (base, rdir, cdir) in arms.items():
            r = row(base / f"{rdir}_{level}_{k}", tag, k)
            x = answer(base / f"{cdir}_{level}_{k}", k)
            if r is None:
                cells.append("pending")
                res[k][arm] = None
                continue
            sh = "" if x is None else f", oop {oop(x):.3f}, rmsd {1e3 * rmsd(x, ref(k)):.1f}"
            cells.append(f"{r['hybrid_rms_ma']:6.3f} / {r['hybrid_rms_deg']:.3f}{sh}")
            res[k][arm] = {"bond": r["hybrid_rms_ma"], "angle": r["hybrid_rms_deg"],
                           "oop": None if x is None else oop(x), "rmsd_ma": None if x is None else 1e3 * rmsd(x, ref(k))}
        print(f"  {k:<11} " + " | ".join(cells))
    if all(res[k][a] for k in RINGS for a in arms):
        for f in ("bond", "angle", "rmsd_ma"):
            print(f"  mean {f:<7} " + "  ".join(f"{a} {sum(res[k][a][f] for k in RINGS) / 3:.3f}" for a in arms))
    out[level] = res
(T / "summary128.json").write_text(json.dumps(out, indent=1))
