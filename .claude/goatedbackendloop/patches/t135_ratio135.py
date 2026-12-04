"""T-135 (N72): do isotopologue RATIOS of predicted distortion constants carry geometry
information once the force field's shared error is divided out? Measure only.

    QLEVEL=hf|b3lyp python3 ratio135.py          (run with t113 on sys.path)

For each geometry G (level minimum, r_e^SE reference, T-112's V0 answer), one Hessian H(G)
(cached; nearest cached within 1e-5 A) gives DJ, DJK (S reduction) for every thiophene
isotopologue with an observed, not-held-fixed value (Orr 2021 Table II). Per constant:
  r_s = ln(pred_s / obs_s);  rbar = measurement-weighted mean (the shared scale, removed);
  spread = RMS(r_s - rbar) in %;  chi2 = sum(((r_s - rbar) / (unc_s/|obs_s|))^2), dof n-1.
If ratios inform the geometry, chi2 at the reference should be well below chi2 at the minimum,
and the reference's chi2 shows the floor left by what the harmonic model misses per isotopologue.
"""
import json
import sys
from pathlib import Path

T113 = Path(__file__).resolve().parent.parent / "t113"
sys.path.insert(0, str(T113))
import numpy as np  # noqa: E402

import common as C  # noqa: E402
import fullcd as F  # noqa: E402
import hutil as U  # noqa: E402
from backend.spectral.centrifugal_distortion import compute_cd_constants  # noqa: E402

mol = C.molecule("thiophene")
hc = U.HC(mol.elems)
NUMS = json.loads((C.REPO / "dev" / "validation_molecules" / "thiophene.numbers.json").read_text())
T21 = {e["isotopologue"]: e for e in NUMS["ground_state_2021_table_II_S_reduction"]}
KEYS = (("DJ", "DJ_kHz"), ("DJK", "DJK_kHz"))
species = []
for sp in mol.species:
    e = T21.get(sp.label)
    if e is None:
        continue
    obs = {}
    for k, jk in KEYS:
        if e[jk]["held_fixed"] or e[jk].get("unc") is None:
            continue
        obs[k] = (float(e[jk]["value"]), float(e[jk]["unc"]))
    if obs:
        species.append((sp.label, np.asarray(sp.masses(mol.masses), float), obs))
unmatched = [sp.label for sp in mol.species if sp.label not in T21]


def nearest_cached(x):
    best = None
    for f in sorted(C.HCACHE_DIR.glob("*/*.npz")):
        with np.load(f, allow_pickle=False) as z:
            if [str(e) for e in z["elements"].tolist()] != list(mol.elems):
                continue
            c = np.asarray(z["coords"], float)
        d = float(np.sqrt(np.mean((F.align(c, x) - x) ** 2)))
        if best is None or d < best[0]:
            best = (d, c)
    return best


def evaluate(name, x):
    b = nearest_cached(np.asarray(x, float))
    xh = b[1] if (b is not None and b[0] < 1e-5) else np.asarray(x, float)
    H = hc.get(xh)
    out = {"bond_rms_ma": C.score(mol, xh)["bond_rms_ma"], "per": {}}
    for k, _ in KEYS:
        rows = []
        for lab, m, obs in species:
            if k not in obs:
                continue
            c = compute_cd_constants(H, xh, m, min_freq_cm=50.0, fd_delta=0.05, sigma_fraction=0.05,
                                     reduction="S", with_residual=False)
            p = 1e3 * float(getattr(c, k))                      # kHz
            v, u = obs[k]
            rows.append((lab, p, v, u))
        r = np.array([np.log(p / v) for _l, p, v, _u in rows])
        s = np.array([u / abs(v) for _l, _p, v, u in rows])
        w = 1.0 / s ** 2
        rbar = float(np.sum(w * r) / np.sum(w))
        res = r - rbar
        out["per"][k] = {"n": len(rows), "scale_pct": 100 * (np.exp(rbar) - 1),
                         "spread_pct": 100 * float(np.sqrt(np.mean(res ** 2))),
                         "chi2": float(np.sum((res / s) ** 2)), "meas_rel_pct_median": 100 * float(np.median(s)),
                         "res_pct": {lab: 100 * float(x) for (lab, *_), x in zip(rows, res)}}
    print(f"{name:18s} bond RMS {out['bond_rms_ma']:7.3f} mA  " + "  ".join(
        f"{k}: n {v['n']} scale {v['scale_pct']:+6.1f}% spread {v['spread_pct']:5.2f}% chi2 {v['chi2']:9.1f} "
        f"(meas median {v['meas_rel_pct_median']:.2f}%)" for k, v in out["per"].items()))
    return out


print(f"level {C.LEVEL}; species with data {len(species)}; mol species not in Table II: {unmatched}")
res = {"minimum": evaluate("level minimum", C.theory_coords("thiophene")),
       "reference": evaluate("reference", np.asarray(mol.geometry, float))}
v0 = T113.parent / "t112" / C.LEVEL / "out" / "cd_V0.json"
if v0.exists():
    res["V0"] = evaluate("V0 answer", np.asarray(json.loads(v0.read_text())["coords"], float))
for k, _ in KEYS:
    a, b = res["minimum"]["per"][k]["res_pct"], res["reference"]["per"][k]["res_pct"]
    d = {lab: b[lab] - a[lab] for lab in a}
    print(f"  {k} ratio residual, reference minus minimum (%): RMS {np.sqrt(np.mean(np.square(list(d.values())))):.3f}; "
          f"largest {max(d.items(), key=lambda t: abs(t[1]))}")
print("hessians", U.STATS)
(Path(__file__).resolve().parent / f"ratio135_{C.LEVEL}.json").write_text(json.dumps(res, indent=1))
