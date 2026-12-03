"""T-126: all three leans together (items 21 + 22 + 23) on the twelve held out, quantize run tiltbw2,
today's width.

  A      today (t120/summary120.json 'tilt')
  D      items 21 + 23 (t125/summary125.json '21+23')
  DS     D with x_c solved in the theory's point group (t125/h_DS); molecules whose x_c moved
         <= 1e-4 A keep D's value
Shape of the answer: aligned RMSD to the reference (mA) and the largest out-of-plane distance
of the answer for the planar molecules (A), for D and DS where the run exists.
"""
import json
import sys
from pathlib import Path

import numpy as np

T = Path(__file__).resolve().parent
S = T.parent
REPO = Path("/home/user/Quantize")
sys.path[:0] = [str(REPO / ".github"), str(REPO)]
TODAY = json.loads((S / "t120" / "summary120.json").read_text())
S125 = json.loads((T / "summary125.json").read_text())
TWELVE = ["formaldehyde", "thioformaldehyde", "ketene", "sulfur_dioxide", "pyrimidine", "thiophene",
          "thiazole", "formic_acid", "aziridine", "acrolein", "maleic_anhydride", "pyridine"]
RINGS = ["pyrimidine", "thiophene", "thiazole", "maleic_anhydride", "pyridine"]


def oop(x):
    c = np.asarray(x, float) - np.mean(x, axis=0)
    return float(np.max(np.abs(c @ np.linalg.svd(c)[2][-1])))


def rmsd(a, b):
    a = np.asarray(a, float) - np.mean(a, axis=0)
    b = np.asarray(b, float) - np.mean(b, axis=0)
    U, _s, Vt = np.linalg.svd(a.T @ b)
    d = np.sign(np.linalg.det(U @ Vt))
    R = U @ np.diag([1.0, 1.0, d]) @ Vt
    return float(np.sqrt(np.mean(np.sum((a @ R - b) ** 2, axis=1))))


def ref_geom(key):
    from dev.validation_references import VALIDATION_SET
    return np.asarray(next(m for m in VALIDATION_SET if m.key == key).geometry, float)


def row(f):
    if not f.exists():
        return None
    d = json.loads(f.read_text())
    return {"bond": d["score"]["bond_rms_ma"], "angle": d["score"]["angle_rms_deg"],
            "z": d["z_ref"]["max_abs_z"], "bonds": d["score"]["bond_err_ma"], "coords": d["coords"]}


out = {}
for lev in ("hf", "b3lyp"):
    A = {k: TODAY[lev][k]["tilt"] for k in TWELVE}
    D = S125[lev]["21+23"]
    jobs = [l.split() for l in (T / "jobs_ds.txt").read_text().splitlines() if l.strip()]
    rerun = [k for a, L, k in jobs if L == lev]
    DS = dict(D)
    for k in rerun:
        DS[k] = row(T / "h_DS" / lev / "out" / f"tiltbw2_{k}.json")
    cols = {"A": A, "21+23": D, "21+22+23": DS}
    fm = lambda x: "pending" if x is None else f"{x['bond']:6.2f} ({x['angle']:.3f}) [{x['z']:.1f}]"
    print(f"\n=== {lev}: bond RMS mA (angle deg) [max|err|/sd]   " + " | ".join(cols) + "   shape: oop A (D -> DS), rmsd to ref mA (D -> DS)")
    for k in rerun:
        shape = ""
        dfile = T / "h_D" / lev / "out" / f"tiltbw2_{k}.json"
        dsrc = row(dfile) if dfile.exists() else None
        if dsrc is None:     # D took this molecule's run from T-123 (no C-S bond)
            arm = "h_ccC1" if k == "thiophene" else ("h_ccB" if k in ("pyridine", "pyrimidine") else "h_ccC")
            dsrc = row(S / "t122" / arm / lev / "out" / f"tiltbw2_{k}.json")
        if DS[k] is not None and dsrc is not None:
            ref = ref_geom(k)
            shape = (f"   oop {oop(dsrc['coords']):.3f} -> {oop(DS[k]['coords']):.3f}" if k in RINGS else "   (not planar)") + \
                    f"   rmsd {1e3 * rmsd(dsrc['coords'], ref):.1f} -> {1e3 * rmsd(DS[k]['coords'], ref):.1f}"
        print(f"  {k:<17} " + " | ".join(fm(cols[c][k]) for c in cols) + shape)
    pend = [k for k in rerun if DS[k] is None]
    if pend:
        print("  pending:", pend)
    else:
        m = lambda d, f: sum(d[k][f] for k in TWELVE) / len(TWELVE)
        z = lambda d: sum(d[k]["z"] > 2 for k in TWELVE)
        print("  mean twelve bond  " + "  ".join(f"{c} {m(d, 'bond'):.3f}" for c, d in cols.items()))
        print("  mean twelve angle " + "  ".join(f"{c} {m(d, 'angle'):.3f}" for c, d in cols.items()))
        print("  |z|>2             " + "  ".join(f"{c} {z(d)}" for c, d in cols.items()))
        print("  five rings bond   " + "  ".join(f"{c} {sum(d[k]['bond'] for k in RINGS) / 5:.3f}" for c, d in cols.items()))
    out[lev] = {c: {k: {f: v for f, v in (d[k] or {}).items() if f != "coords"} for k in TWELVE} for c, d in cols.items()}
(T / "summary126.json").write_text(json.dumps(out, indent=1, default=str))
