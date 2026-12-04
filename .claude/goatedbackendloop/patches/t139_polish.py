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
root = T / "roots" / f"pol_{level}_{key}"
(root / "output").mkdir(parents=True, exist_ok=True)
tc = root / "output" / f"theory_geometries_{TAG}.json"
if not tc.exists():
    _src = S / "t134" / "roots" / f"base_{level}_{key}" / "output"
    shutil.copy((_src if (VALID and _src.exists()) else REPO / "output") / f"theory_geometries_{TAG}.json", tc)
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


POL = {}


def hy(mol, isos, prior, ctbl, sigma_x, **kw):
    from scipy.optimize import minimize
    from scripts.mixed_estimation_baseline import rms_bond_error as _rb
    g = _hy(mol, isos, prior, ctbl, sigma_x, **kw)
    RES["HY"] = score(mol, g)
    hf = kw.get("hessian_fn")
    xh = np.asarray(hyb_variant(mol, isos, prior, ctbl, sigma_x, hf, tag="HY_base"), float)
    opt = OPT["HY_base"]
    n = xh.size
    masses = np.asarray(opt.spectral.isotopologues[0]["masses"], float)
    P = np.asarray(opt._rigid_mode_projector(xh, masses), float)
    Pi = opt._symmetry_projector(n)
    M = P if Pi is None else Pi @ P @ Pi
    w, V = np.linalg.eigh(0.5 * (M + M.T))
    B = V[:, w > 0.5]                                       # allowed internal (and symmetric) directions
    f0 = -float(opt.log_probability(xh, use_proxy=True))
    def f(z):
        return -float(opt.log_probability((xh.ravel() + B @ z).reshape(xh.shape), use_proxy=True)) - f0
    r1 = minimize(f, np.zeros(B.shape[1]), method="L-BFGS-B", options={"eps": 1e-5, "ftol": 1e-14, "gtol": 1e-10, "maxiter": 500})
    z1 = r1.x if r1.fun < 0 else np.zeros(B.shape[1])
    r2 = minimize(f, z1, method="Powell", options={"xtol": 1e-7, "ftol": 1e-13, "maxiter": 20000, "maxfev": 200000})
    r = r2 if r2.fun <= min(r1.fun, 0.0) else r1
    POL["methods"] = {"lbfgsb": [float(-r1.fun), int(r1.nit), str(r1.message)], "powell": [float(-r2.fun), int(r2.nit), bool(r2.success)]}
    xp = (xh.ravel() + B @ r.x).reshape(xh.shape)
    _, rw0 = opt.spectral.stacked(xh, want_jacobian=False); _, rw1 = opt.spectral.stacked(xp, want_jacobian=False)
    bh, bp = _rb(mol, xh, xh)[1], _rb(mol, xp, xh)[1]       # bond changes vs the stopped answer (mA)
    RES["HY_polished"] = score(mol, xp)
    POL.update(dlogp=-float(r.fun), n_dir=int(B.shape[1]), nit=int(r.nit), success=bool(r.success),
               chi2_data=(float(np.sum(rw0 ** 2)), float(np.sum(rw1 ** 2))),
               bond_shift_rms_ma=float(np.sqrt(np.mean(np.square(bp)))), bond_shift_max_ma=float(np.max(np.abs(bp))),
               sym=None if Pi is None else int(round(np.trace(Pi))))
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
print(f"  polish: dlogp {POL.get('dlogp', float('nan')):+.5f} over {POL.get('n_dir')} directions (sym rank {POL.get('sym')}), "
      f"{POL.get('nit')} its, success {POL.get('success')}; methods {POL.get('methods')}; data chi2 {POL.get('chi2_data')}; bonds move RMS "
      f"{POL.get('bond_shift_rms_ma', float('nan')):.3f} mA, max {POL.get('bond_shift_max_ma', float('nan')):.3f} mA")
for name, L in LINES.items():
    if not isinstance(L, dict):
        continue
    print(f"  line {name}: target {L['dist_ma']:.2f} mA RMS away; best t {L['best_t']:+.2f} dlogp {L['best_dlogp']:+.5f}; "
          + ", ".join(f"t{t:+.2f} {d:+.5f} ({b:.2f} mA)" for t, d, b in L['pts']))
(root / "pol.json").write_text(json.dumps({"res": RES, "term": TERM, "polish": POL}, indent=1, default=float))
