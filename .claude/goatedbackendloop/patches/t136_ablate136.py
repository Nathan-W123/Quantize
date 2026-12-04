"""(T-136 step 2) Ablations of ME vs the hybrid on one calibration molecule with an r_e. Measure only.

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
METHOD, BASIS, TAG = (("b3lyp", "6-31g(d)", "b3lyp_6-31gd") if level == "b3lyp" else ("hf", "6-31g", "hf_6-31g"))
root = T / "roots" / f"abl_{level}_{key}"
(root / "output").mkdir(parents=True, exist_ok=True)
tc = root / "output" / f"theory_geometries_{TAG}.json"
if not tc.exists():
    shutil.copy(REPO / "output" / f"theory_geometries_{TAG}.json", tc)
sys.path[:0] = [str(REPO / ".github"), str(REPO)]
sys.argv = [sys.argv[0], f"method={METHOD}", f"basis={BASIS}", "configs=base", key]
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
    re_g = np.asarray(mol.equilibrium_geometry, float)
    rb, be = rms_bond_error(mol, x, re_g)
    ra, ae = rms_angle_error(mol, x, re_g)
    return {"bond_rms": rb, "angle_rms": ra, "bonds": dict(zip(mol.bonds, be)),
            "angles": dict(zip(mol.angles or {}, ae))}


def me(mol, targets, prior, sigma_x):
    g, chi2 = _me(mol, targets, prior, sigma_x)
    ME_IN.update(targets=targets, prior=prior, sigma_x=sigma_x)
    RES["ME"] = score(mol, g)
    t025 = [dict(t, sigma=0.25 * t["sigma"]) for t in targets]
    RES["ME_s025"] = score(mol, _me(mol, t025, prior, sigma_x)[0])
    RES["ME_wide"] = score(mol, _me(mol, targets, prior, 10 * sigma_x)[0])
    return g, chi2


def hyb_variant(mol, isos, prior, ctbl, sigma_x, hessian_fn, rescale=True):
    opt = MolecularOptimizer(
        elems=list(mol.elems), coords=np.asarray(prior, float), isotopologues=isos,
        quantum_backend="pyscf_hf", orca_method=METHOD, orca_basis=BASIS, coordinate_mode="cartesian",
        use_autoconfig=False, max_iter=40, hess_recalc_every=10, correction_table=ctbl,
        quantum_prior_sigma_ang=float(sigma_x), prior_target_coords=np.asarray(prior, float),
        defect_bias_scale=False, harmonic_cd_from_hessian=False, fit_cd_constants=False, cd_weight=0.0,
        chi2_rescale=rescale, chi2_rescale_max_passes=3)
    if hessian_fn is not None:
        opt._backend = AUB._CachedHessianBackend(opt._backend, hessian_fn)
    with contextlib.redirect_stdout(io.StringIO()):
        return opt.run()


def hy(mol, isos, prior, ctbl, sigma_x, **kw):
    g = _hy(mol, isos, prior, ctbl, sigma_x, **kw)
    RES["HY"] = score(mol, g)
    hf = kw.get("hessian_fn")
    RES["HY_norescale"] = score(mol, hyb_variant(mol, isos, prior, ctbl, sigma_x, hf, rescale=False))
    RES["HY_wide"] = score(mol, hyb_variant(mol, isos, prior, ctbl, 10 * sigma_x, hf))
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
(root / "ablate.json").write_text(json.dumps(RES, indent=1, default=float))
