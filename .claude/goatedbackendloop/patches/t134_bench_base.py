"""(T-134) The benchmark's base row for one held-out molecule, in a scratch root. Measure only.

    python bench_base.py <level: hf|b3lyp> <key>

scripts/accuracy_upgrades_benchmark.main() unchanged except: _ROOT -> t134/roots/base_<level>_<key>
(results file, lock and theory cache there; the theory cache a copy of t130/root's, whose 22
repository keys equal the repository's and which adds pyridine, maleic anhydride and benzene),
HESSIAN_CACHE_DIR -> the shared scratch Hessian cache, code_vintage -> HEAD + t134.
configs=base scored=validation <key>. The repository is never written.
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

T = Path(__file__).resolve().parent
S = T.parent
REPO = Path("/home/user/Quantize")
level, key = sys.argv[1:3]
assert level in ("hf", "b3lyp")
METHOD, BASIS, TAG = (("b3lyp", "6-31g(d)", "b3lyp_6-31gd") if level == "b3lyp" else ("hf", "6-31g", "hf_6-31g"))
root = T / "roots" / f"base_{level}_{key}"
(root / "output").mkdir(parents=True, exist_ok=True)
tc = root / "output" / f"theory_geometries_{TAG}.json"
if not tc.exists():
    src = json.loads((S / "t130" / "root" / "output" / f"theory_geometries_{TAG}.json").read_text())
    repo = json.loads((REPO / "output" / f"theory_geometries_{TAG}.json").read_text())
    assert all(src[k] == repo[k] for k in repo), "scratch theory cache differs from the repository's"
    keep = {k: src[k] for k in list(repo) + ["pyridine", "maleic_anhydride", "benzene"]}
    tc.write_text(json.dumps(keep, indent=2))
sys.path[:0] = [str(REPO / ".github"), str(REPO)]
sys.argv = [sys.argv[0], f"method={METHOD}", f"basis={BASIS}", "configs=base", "scored=validation", key]
import dev.pyscf_backend  # noqa: E402,F401
import scripts.accuracy_upgrades_benchmark as AUB  # noqa: E402
head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
AUB._ROOT = root
AUB.HESSIAN_CACHE_DIR = (S / "t114" / "t107" / level / "hcache").resolve()
AUB.code_vintage = lambda: f"{head}+t134-base"
AUB.main()
