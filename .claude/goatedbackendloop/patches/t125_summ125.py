"""T-125: page items 21 and 23, alone and together, on the twelve held out (quantize run tiltbw2,
today's width).

  A      today (t120/summary120.json 'tilt')
  21     A with the three sulfur molecules from T-116's C-S runs (t116/h_cs/<level>/out)
  23     T-123 arm C with the fixed order table: thiophene from the C3-C4 = 1 run (t122/h_ccC1),
         pyridine / pyrimidine from arm B (identical x_c), the others from arm C; unchanged ones = A
  21+23  23 with the three sulfur molecules from t125/h_D (pool + C-S + C-C, order rule, fixed table)
"""
import json
from pathlib import Path

T = Path(__file__).resolve().parent
S = T.parent
TODAY = json.loads((S / "t120" / "summary120.json").read_text())
TWELVE = ["formaldehyde", "thioformaldehyde", "ketene", "sulfur_dioxide", "pyrimidine", "thiophene",
          "thiazole", "formic_acid", "aziridine", "acrolein", "maleic_anhydride", "pyridine"]
SULFUR = ["thioformaldehyde", "thiophene", "thiazole"]
CHANGED23 = ["ketene", "pyrimidine", "thiophene", "thiazole", "aziridine", "acrolein", "maleic_anhydride", "pyridine"]


def row(f):
    if not f.exists():
        return None
    d = json.loads(f.read_text())
    return {"bond": d["score"]["bond_rms_ma"], "angle": d["score"]["angle_rms_deg"],
            "z": d["z_ref"]["max_abs_z"], "bonds": d["score"]["bond_err_ma"]}


out = {}
for lev in ("hf", "b3lyp"):
    A = {k: TODAY[lev][k]["tilt"] for k in TWELVE}
    base = {k: TODAY[lev][k]["base"] for k in TWELVE}
    i21 = dict(A, **{k: row(S / "t116" / "h_cs" / lev / "out" / f"tiltbw2_{k}.json") for k in SULFUR})
    i23 = dict(A)
    for k in CHANGED23:
        arm = "h_ccC1" if k == "thiophene" else ("h_ccB" if k in ("pyridine", "pyrimidine") else "h_ccC")
        i23[k] = row(S / "t122" / arm / lev / "out" / f"tiltbw2_{k}.json")
    both = dict(i23, **{k: row(T / "h_D" / lev / "out" / f"tiltbw2_{k}.json") for k in SULFUR})
    cols = {"none": base, "A": A, "21": i21, "23": i23, "21+23": both}
    fm = lambda x: "pending" if x is None else f"{x['bond']:6.2f} ({x['angle']:.3f}) [{x['z']:.1f}]"
    print(f"\n=== {lev}: bond RMS mA (angle deg) [max|err|/sd]   " + " | ".join(cols))
    for k in TWELVE:
        if all(cols[c][k] is A[k] for c in ("21", "23", "21+23")):
            continue
        print(f"  {k:<17} " + " | ".join(fm(cols[c][k]) for c in cols))
    pend = [f"{c}:{k}" for c in cols for k in TWELVE if cols[c][k] is None]
    if pend:
        print("  pending:", pend)
    else:
        m = lambda d, f: sum(d[k][f] for k in TWELVE) / len(TWELVE)
        z = lambda d: sum(d[k]["z"] > 2 for k in TWELVE)
        print("  mean twelve bond  " + "  ".join(f"{c} {m(d, 'bond'):.3f}" for c, d in cols.items()))
        print("  mean twelve angle " + "  ".join(f"{c} {m(d, 'angle'):.3f}" for c, d in cols.items()))
        print("  |z|>2             " + "  ".join(f"{c} {z(d)}" for c, d in cols.items()))
        print("  sulfur three bond " + "  ".join(f"{c} {sum(d[k]['bond'] for k in SULFUR) / 3:.3f}" for c, d in cols.items()))
    out[lev] = {c: {k: d[k] for k in TWELVE} for c, d in cols.items()}
(T / "summary125.json").write_text(json.dumps(out, indent=1, default=str))
