"""(T-140) Page item 24 through quantize run: after each start's Hessian refresh at its answer, polish the
answer to the best point of the fit's own objective (log p with the proxy energy, the objective the fit
minimises), over the directions the fit may move (its imposed symmetry, rigid-body motion removed).
No quantum call. Each polish appends one JSON line to <W>/logs/polish_<key>.jsonl (forked workers).
"""
import json
import os

import numpy as np
from scipy.optimize import minimize

from backend.quantize import MolecularOptimizer

_orig = MolecularOptimizer.refresh_hessian_at_answer
_LOG = None


def set_log(path):
    global _LOG
    _LOG = str(path)


def polish(opt, x):
    xh = np.asarray(x, dtype=float)
    n = xh.size
    masses = np.asarray(opt.spectral.isotopologues[0]["masses"], dtype=float)
    P = np.asarray(opt._rigid_mode_projector(xh, masses), dtype=float)
    Pi = opt._symmetry_projector(n)
    M = P if Pi is None else Pi @ P @ Pi
    w, V = np.linalg.eigh(0.5 * (M + M.T))
    B = V[:, w > 0.5]
    f0 = -float(opt.log_probability(xh, use_proxy=True))

    def f(z):
        return -float(opt.log_probability((xh.ravel() + B @ z).reshape(xh.shape), use_proxy=True)) - f0

    r1 = minimize(f, np.zeros(B.shape[1]), method="L-BFGS-B",
                  options={"eps": 1e-5, "ftol": 1e-14, "gtol": 1e-10, "maxiter": 500})
    z1 = r1.x if r1.fun < 0 else np.zeros(B.shape[1])
    r2 = minimize(f, z1, method="Powell", options={"xtol": 1e-7, "ftol": 1e-13, "maxiter": 20000, "maxfev": 200000})
    r = r2 if r2.fun <= min(r1.fun, 0.0) else r1
    if r.fun >= 0.0:
        return xh, {"dlogp": 0.0, "moved_max_ang": 0.0, "lbfgsb": str(r1.message), "powell": bool(r2.success)}
    xp = (xh.ravel() + B @ r.x).reshape(xh.shape)
    return xp, {"dlogp": float(-r.fun), "moved_max_ang": float(np.max(np.abs(xp - xh))),
                "lbfgsb": str(r1.message), "powell": bool(r2.success), "n_dir": int(B.shape[1])}


def refresh_then_polish(self, *a, **k):
    out = _orig(self, *a, **k)
    try:
        x0 = np.asarray(self.coords, dtype=float).copy()
        xp, info = polish(self, x0)
        self.coords = np.asarray(xp, dtype=float)
    except Exception as exc:  # a failed polish must not lose the fit
        info = {"error": f"{type(exc).__name__}: {exc}"}
    if _LOG:
        with open(_LOG, "a") as fh:
            fh.write(json.dumps(dict(info, pid=os.getpid())) + "\n")
    return out


MolecularOptimizer.refresh_hessian_at_answer = refresh_then_polish
