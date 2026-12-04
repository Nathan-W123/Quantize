"""(T-136) The benchmark's base row for one CALIBRATION molecule at HEAD, in a scratch root,
with the ME and hybrid answers captured. Measure only.

    python bench_cal.py <level: hf|b3lyp> <key>

scripts/accuracy_upgrades_benchmark.main() unchanged except: _ROOT -> t136/roots/<level>_<key>
(results file, lock, theory cache = a copy of the repository's), HESSIAN_CACHE_DIR -> the shared
scratch cache, code_vintage -> HEAD + t136; mixed_estimation_fit and hybrid_fit wrapped only to
record their answers (and the hybrid's chi2-rescale checks) in <root>/capture.json.
configs=base <key>. The repository is never written.
"""
import atexit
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
assert level in ("hf", "b3lyp")
METHOD, BASIS, TAG = (("b3lyp", "6-31g(d)", "b3lyp_6-31gd") if level == "b3lyp" else ("hf", "6-31g", "hf_6-31g"))
root = T / "roots" / f"{level}_{key}"
(root / "output").mkdir(parents=True, exist_ok=True)
tc = root / "output" / f"theory_geometries_{TAG}.json"
if not tc.exists():
    shutil.copy(REPO / "output" / f"theory_geometries_{TAG}.json", tc)
sys.path[:0] = [str(REPO / ".github"), str(REPO)]
sys.argv = [sys.argv[0], f"method={METHOD}", f"basis={BASIS}", "configs=base", key]
import dev.pyscf_backend  # noqa: E402,F401
import scripts.accuracy_upgrades_benchmark as AUB  # noqa: E402
head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
AUB._ROOT = root
AUB.HESSIAN_CACHE_DIR = (S / "t114" / "t107" / level / "hcache").resolve()
AUB.code_vintage = lambda: f"{head}+t136-base"
CAP = []
_me, _hy = AUB.mixed_estimation_fit, AUB.hybrid_fit


def me(mol, targets, prior, sigma_x):
    g, chi2 = _me(mol, targets, prior, sigma_x)
    CAP.append({"key": mol.key, "leg": "me", "coords": np.asarray(g).tolist(), "chi2": chi2,
                "prior": np.asarray(prior).tolist(), "sigma_x": float(sigma_x),
                "targets": [{k: (np.asarray(v).tolist() if isinstance(v, np.ndarray) else v) for k, v in t.items()}
                            for t in targets]})
    return g, chi2


def hy(mol, isos, prior, ctbl, sigma_x, **kw):
    info = kw.get("info")
    if info is None:
        info = {}
        kw["info"] = info
    g = _hy(mol, isos, prior, ctbl, sigma_x, **kw)
    CAP.append({"key": mol.key, "leg": "hybrid", "coords": np.asarray(g).tolist(), "info": info,
                "sigma_x": float(sigma_x)})
    return g


AUB.mixed_estimation_fit, AUB.hybrid_fit = me, hy
atexit.register(lambda: (root / "capture.json").write_text(json.dumps(CAP, default=str)))
AUB.main()
