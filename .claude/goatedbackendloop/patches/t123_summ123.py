"""T-123: arms on the twelve held out, through quantize run tiltbw2 at today's width.

  A  today's pool, element-pair classes (t120/summary120.json 'tilt'; control: h_cc offsets.A.json
     reproduces t121's current x_c bit for bit)
  B  pool + the five C=C / C-C calibration references (t122/ccref), element-pair classes (h_ccB)
  C  same pool, 'orderfb' (element pair + bond order, else B's class mean) (h_ccC)
  (T-121's orderfb on today's pool shown for reference.)
A molecule whose x_c is unchanged from A keeps A's value; where C's x_c equals B's exactly
(no same-order member: pyridine, pyrimidine), C takes B's run.
"""
import json
from pathlib import Path

import numpy as np

T = Path(__file__).resolve().parent
S = T.parent
TODAY = json.loads((S / "t120" / "summary120.json").read_text())
T121 = json.loads((S / "t121" / "summary121.json").read_text())
TWELVE = ["formaldehyde", "thioformaldehyde", "ketene", "sulfur_dioxide", "pyrimidine", "thiophene",
          "thiazole", "formic_acid", "aziridine", "acrolein", "maleic_anhydride", "pyridine"]


def row(f):
    d = json.loads(f.read_text())
    return {"bond": d["score"]["bond_rms_ma"], "angle": d["score"]["angle_rms_deg"],
            "z": d["z_ref"]["max_abs_z"], "bonds": d["score"]["bond_err_ma"], "run_s": d.get("run_s")}


out = {}
for lev in ("hf", "b3lyp"):
    offA = json.loads((T / "h_cc" / lev / "offsets.A.json").read_text())["molecules"]
    fB, fC = T / "h_ccB" / lev / "offsets.json", T / "h_ccC" / lev / "offsets.json"
    if not (fB.exists() and fC.exists()):
        print(f"\n=== {lev}: offsets not computed yet")
        continue
    offB, offC = (json.loads(f.read_text())["molecules"] for f in (fB, fC))
    xa = {k: np.array(offA[k]["x_c"]) for k in TWELVE}
    xb = {k: np.array(offB[k]["x_c"]) for k in TWELVE}
    xc = {k: np.array(offC[k]["x_c"]) for k in TWELVE}
    A = {k: TODAY[lev][k]["tilt"] for k in TWELVE}
    base = {k: TODAY[lev][k]["base"] for k in TWELVE}
    t121 = dict(A, **T121[lev]["order"])
    arms, pend = {"B": dict(A), "C": dict(A)}, []
    for arm, xs in (("B", xb), ("C", xc)):
        for k in TWELVE:
            if np.array_equal(xs[k], xa[k]):
                continue
            src = arm
            if arm == "C" and np.array_equal(xc[k], xb[k]):
                src = "B"
            f = T / f"h_cc{src}" / lev / "out" / f"tiltbw2_{k}.json"
            if not f.exists():
                pend.append(f"{arm}:{k}")
                arms[arm][k] = None
                continue
            arms[arm][k] = row(f)
    B, C = arms["B"], arms["C"]
    changed = [k for k in TWELVE if not (np.array_equal(xb[k], xa[k]) and np.array_equal(xc[k], xa[k]))]
    fm = lambda x: "pending" if x is None else f"{x['bond']:6.2f} ({x['angle']:.3f}) [{x['z']:.1f}]"
    print(f"\n=== {lev}: bond RMS mA (angle deg) [max|err|/sd]   none | A today | B +refs pair | C +refs order | (T-121 order, old pool)")
    for k in changed:
        print(f"  {k:<17} {fm(base[k])} | {fm(A[k])} | {fm(B[k])} | {fm(C[k])} | ({fm(t121[k])})")
        for nm, d in (("B", B[k]), ("C", C[k])):
            if d is not None and A[k].get("bonds"):
                print(f"      per bond A -> {nm} (mA): " + ", ".join(
                    f"{b} {A[k]['bonds'][b]:+.1f}->{d['bonds'][b]:+.1f}" for b in d["bonds"] if b in A[k]["bonds"]))
    if pend:
        print(f"  pending: {pend}")
    else:
        m = lambda d, f: sum(d[k][f] for k in TWELVE) / len(TWELVE)
        z = lambda d: sum(d[k]["z"] > 2 for k in TWELVE)
        print(f"  mean twelve  bond: none {m(base,'bond'):.3f}  A {m(A,'bond'):.3f}  B {m(B,'bond'):.3f}  C {m(C,'bond'):.3f}"
              f"  (T-121 {m(t121,'bond'):.3f})   angle: {m(base,'angle'):.3f} / {m(A,'angle'):.3f} / {m(B,'angle'):.3f}"
              f" / {m(C,'angle'):.3f}   |z|>2 {z(base)} / {z(A)} / {z(B)} / {z(C)}")
    out[lev] = {"changed": changed, "pending": pend, "A": {k: A[k] for k in changed},
                "B": {k: B[k] for k in changed}, "C": {k: C[k] for k in changed}}
(T / "summary123.json").write_text(json.dumps(out, indent=1, default=str))
