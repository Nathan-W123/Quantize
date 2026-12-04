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
root = T / "roots" / f"tgt_{level}_{key}"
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
    _x = _me(mol, targets, prior, 100 * sigma_x)[0]
    MEX["x"] = np.asarray(_x, float)
    RES["ME_x100"] = score(mol, _x)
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


def hy(mol, isos, prior, ctbl, sigma_x, **kw):
    g = _hy(mol, isos, prior, ctbl, sigma_x, **kw)
    RES["HY"] = score(mol, g)
    hf = kw.get("hessian_fn")
    xh = np.asarray(hyb_variant(mol, isos, prior, ctbl, 100 * sigma_x, hf, conv_freq=0.01, tag="HY_x100"), float)
    RES["HY_x100"] = score(mol, xh)
    eng = OPT["HY_x100"].spectral
    xm = MEX["x"]
    tg = ME_IN["targets"]
    lines = []
    c2h = {"HY_x100": 0.0, "ME_x100": 0.0}
    dtarget = []
    for iso in eng.isotopologues:
        obs = np.asarray(iso["obs_constants"], float)
        sig = np.asarray(eng._effective_sigma(np.asarray(iso["sigma_constants"], float), iso), float)
        kw2 = dict(alpha_constants=iso.get("alpha_constants"), component_indices=iso.get("component_indices"),
                   delta_total_constants=iso.get("delta_total_constants"))
        for nm, x in (("HY_x100", xh), ("ME_x100", xm)):
            r = eng.residuals(x, np.asarray(iso["masses"], float), obs, **kw2)
            c2h[nm] += float(np.sum((r / sig) ** 2))
        # the hybrid's Be target vs ME's target for the same species/component
        r0 = eng.residuals(np.asarray(prior, float), np.asarray(iso["masses"], float), obs, **kw2)
        from backend.spectral.spectral import rotational_constants_mhz as _rc
        calc0 = np.asarray(_rc(np.asarray(prior, float), np.asarray(iso["masses"], float)), float)
        ci = iso.get("component_indices")
        calc0 = calc0[np.asarray(ci, int)] if ci is not None else calc0
        be_h = r0 + calc0
        for t in tg:
            if np.allclose(np.asarray(t["masses"]), np.asarray(iso["masses"], float)):
                k = list(ci).index(t["component"]) if ci is not None else t["component"]
                dtarget.append((iso.get("name"), t["component"], float(be_h[k] - t["value"]), float(t["sigma"])))
    print(f"  hybrid data chi2 (its own model + weights): HY_x100 {c2h['HY_x100']:.4f}  ME_x100 {c2h['ME_x100']:.4f}", file=sys.stderr)
    print(f"  hybrid Be target minus ME target (MHz), per row: " + ", ".join(f"{n}/{c}: {d:+.3f} (sigma {s_:.2f})" for n, c, d, s_ in dtarget), file=sys.stderr)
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
(root / "cf.json").write_text(json.dumps({"res": RES, "term": TERM}, indent=1, default=float))
