"""(T-123) Theory minima of the C=C / C-C calibration entries, into t122's SCRATCH copy of the theory cache.

    QLEVEL=hf|b3lyp python theory_cc.py

Same route as t116/theory_cs.py: point the benchmark's _ROOT at t122/root and run its
own theory_geometries() on the new entries (same optimiser, start geometry,
measure_offsets), then its conformer check (usable_calibration). The repository's
cache is never written; every existing entry of the copy is checked unchanged.
"""
import json
import os
import sys
from pathlib import Path

T = Path(__file__).resolve().parent
REPO = Path("/home/user/Quantize")
sys.path[:0] = [str(T / "ccref"), str(REPO / ".github"), str(REPO)]
LEVEL = os.environ.get("QLEVEL", "hf")
METHOD, BASIS, TAG = (("b3lyp", "6-31g(d)", "b3lyp_6-31gd") if LEVEL == "b3lyp" else ("hf", "6-31g", "hf_6-31g"))
saved = sys.argv
sys.argv = [saved[0], f"method={METHOD}", f"basis={BASIS}"]
import dev.pyscf_backend  # noqa: E402,F401
import scripts.accuracy_upgrades_benchmark as AUB  # noqa: E402
sys.argv = saved
from ccref import CALIBRATION_CC  # noqa: E402

root = T / "root"
dst = root / "output" / f"theory_geometries_{TAG}.json"
before = json.loads(dst.read_text())
AUB._ROOT = root
theory = AUB.theory_geometries(CALIBRATION_CC)
keep = AUB.usable_calibration(CALIBRATION_CC, theory)
print(f"{METHOD}/{BASIS}: kept {[m.key for m in keep]}")
for m in CALIBRATION_CC:
    th = theory[m.key]
    ic_t = m.internal_coordinates(th["coords"])
    ic_r = m.internal_coordinates(m.geometry)
    print(f"  {m.key:<16} rmsd {AUB.aligned_rmsd(th['coords'], m.geometry):.3f} A   "
          + "  ".join(f"{b}: theory {ic_t[b]:.4f} ref {ic_r[b]:.4f} offset {1e3 * (ic_t[b] - ic_r[b]):+.2f} mA"
                      for b in m.bonds))
after = json.loads(dst.read_text())
assert all(after[k] == before[k] for k in before), "an existing cache entry changed"
orig = json.loads((REPO / "output" / f"theory_geometries_{TAG}.json").read_text())
assert all(after[k] == orig[k] for k in orig), "a repository entry differs in the copy"
print("existing entries unchanged:", len(before), "; added:", sorted(set(after) - set(before)))
