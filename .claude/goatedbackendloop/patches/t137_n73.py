"""(T-136 step 4: the plateau tolerance conv_freq 1 -> 0.01 MHz; restart from the answer)\n(T-136 step 2) Ablations of ME vs the hybrid on one calibration molecule with an r_e. Measure only.

    python ablate136.py <hf|b3lyp> <key>

Runs the benchmark's base row (scratch root t136/roots/abl_<level>_<key>) and, inside the wrapped
fits, these variants on the same inputs (same targets, prior centre, correction table):
  ME          as the benchmark            ME_s025   targets' sigma x0.25 (the hybrid's rescale)
  ME_wide     prior width x10 (near data-only)
  HY          as the benchmark            HY_norescale  chi2_rescale off
  HY_wide     prior width x10
Scores each against r_e (bond mA per name, angle deg per name).
"""
import contextlib
import io
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

T = Path(__file__).resolve().parent
S = T.parent
REPO = Path("/home/user/Quantize")
level, key = sys.argv[1:3]
VALID = len(sys.argv) > 3 and sys.argv[3] == "validation"
METHOD, BASIS, TAG = (("b3lyp", "6-31g(d)", "b3lyp_6-31gd") if level == "b3lyp" else ("hf", "6-31g", "hf_6-31g"))
root = T / "roots" / f"n73_{level}_{key}"
(root / "output").mkdir(parents=True, exist_ok=True)
tc = root / "output" / f"theory_geometries_{TAG}.json"
if not tc.exists():
    shutil.copy((S / "t134" / "roots" / f"base_{level}_{key}" / "output" if VALID else REPO / "output") / f"theory_geometries_{TAG}.json", tc)
for f in (root / "output").glob("accuracy_upgrades_*.json"):
    f.unlink()
sys.path[:0] = [str(REPO / ".github"), str(REPO)]
sys.argv = [sys.argv[0], f"method={METHOD}", f"basis={BASIS}", "configs=base"] + (["scored=validation"] if VALID else []) + [key]
import dev.pyscf_backend  # noqa: E402,F401
import scripts.accuracy_upgrades_benchmark as AUB  # noqa: E402
from backend.quantize import MolecularOptimizer  # noqa: E402
from scripts.mixed_estimation_baseline import rms_angle_error, rms_bond_error  # noqa: E402

head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
AUB._ROOT = root
AUB.HESSIAN_CACHE_DIR = (S / "t114" / "t107" / level / "hcache").resolve()
AUB.code_vintage = lambda: f"{head}+t136-abl"
RES = {}
ME_IN = {}
_me, _hy = AUB.mixed_estimation_fit, AUB.hybrid_fit


def score(mol, x):
    re_g = np.asarray(getattr(mol, "equilibrium_geometry", None) if getattr(mol, "equilibrium_geometry", None) is not None else mol.geometry, float)
    rb, be = rms_bond_error(mol, x, re_g)
    ra, ae = rms_angle_error(mol, x, re_g)
    return {"bond_rms": rb, "angle_rms": ra, "bonds": dict(zip(mol.bonds, be)),
            "angles": dict(zip(mol.angles or {}, ae))}


def me(mol, targets, prior, sigma_x):
    g, chi2 = _me(mol, targets, prior, sigma_x)
    ME_IN.update(targets=targets, prior=prior, sigma_x=sigma_x)
    RES["ME"] = score(mol, g)
    MEX["base"] = np.asarray(g, float)
    MEX["x100"] = np.asarray(_me(mol, targets, prior, 100 * sigma_x)[0], float)
    return g, chi2


TERM = {}
OPT = {}
MEX = {}


def hyb_variant(mol, isos, prior, ctbl, sigma_x, hessian_fn, rescale=True, conv_freq=1.0, tag=None, start=None):
    opt = MolecularOptimizer(
        elems=list(mol.elems), coords=np.asarray(prior if start is None else start, float), isotopologues=isos, conv_freq=conv_freq,
        quantum_backend="pyscf_hf", orca_method=METHOD, orca_basis=BASIS, coordinate_mode="cartesian",
        use_autoconfig=False, max_iter=40, hess_recalc_every=10, correction_table=ctbl,
        quantum_prior_sigma_ang=float(sigma_x), prior_target_coords=np.asarray(prior, float),
        defect_bias_scale=False, harmonic_cd_from_hessian=False, fit_cd_constants=False, cd_weight=0.0,
        chi2_rescale=rescale, chi2_rescale_max_passes=3)
    if hessian_fn is not None:
        opt._backend = AUB._CachedHessianBackend(opt._backend, hessian_fn)
    with contextlib.redirect_stdout(io.StringIO()):
        x = opt.run()
    if tag:
        TERM[tag] = dict(opt.termination)
        OPT[tag] = opt
    return x


LINES = {}


def kabsch(a, b):
    """a rotated and translated onto b (least squares), proper rotation."""
    a = np.asarray(a, float); b = np.asarray(b, float)
    ca, cb = a.mean(axis=0), b.mean(axis=0)
    U, _s, Vt = np.linalg.svd((a - ca).T @ (b - cb))
    d = np.sign(np.linalg.det(U @ Vt))
    return (a - ca) @ (U @ np.diag([1.0, 1.0, d]) @ Vt) + cb


def hy(mol, isos, prior, ctbl, sigma_x, **kw):
    g = _hy(mol, isos, prior, ctbl, sigma_x, **kw)
    RES["HY"] = score(mol, g)
    hf = kw.get("hessian_fn")
    xh = np.asarray(hyb_variant(mol, isos, prior, ctbl, sigma_x, hf, tag="HY_base"), float)
    LINES["HY_base_same_A"] = float(np.max(np.abs(xh - np.asarray(g, float))))
    opt = OPT["HY_base"]
    lp0 = float(opt.log_probability(xh, use_proxy=True))
    for name, xt in (("to_ME", MEX["base"]), ("to_data_only", MEX["x100"])):
        xt = kabsch(xt, xh)
        pts = []
        for t in (-0.1, 0.0, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0):
            x = xh + t * (xt - xh)
            pts.append((t, float(opt.log_probability(x, use_proxy=True)) - lp0, score(mol, x)["bond_rms"]))
        best = max(pts, key=lambda p: p[1])
        LINES[name] = {"pts": pts, "best_t": best[0], "best_dlogp": best[1],
                       "dist_ma": 1e3 * float(np.sqrt(np.mean(np.sum((xt - xh) ** 2, axis=1))))}
    RES["theory"] = score(mol, np.asarray(prior, float))
    return g


AUB.mixed_estimation_fit, AUB.hybrid_fit = me, hy
with contextlib.redirect_stdout(io.StringIO()):
    AUB.main()
print(f"=== {level} {key}: vs r_e")
for k, v in RES.items():
    print(f"  {k:13s} bond {v['bond_rms']:7.3f} mA  angle {v['angle_rms']:.4f} deg   "
          + " ".join(f"{n} {e:+.3f}" for n, e in v["bonds"].items()) + " | "
          + " ".join(f"{n} {e:+.4f}" for n, e in v["angles"].items()))
print("  termination: " + "; ".join(f"{k} {v.get('reason')} {v.get('iterations')}" for k, v in TERM.items()))
print(f"  rerun matches the benchmark's hybrid to {LINES.get('HY_base_same_A', float('nan')):.2e} A")
for name, L in LINES.items():
    if not isinstance(L, dict):
        continue
    print(f"  line {name}: target {L['dist_ma']:.2f} mA RMS away; best t {L['best_t']:+.2f} dlogp {L['best_dlogp']:+.5f}; "
          + ", ".join(f"t{t:+.2f} {d:+.5f} ({b:.2f} mA)" for t, d, b in L['pts']))
(root / "n73.json").write_text(json.dumps({"res": RES, "term": TERM, "lines": LINES}, indent=1, default=float))
