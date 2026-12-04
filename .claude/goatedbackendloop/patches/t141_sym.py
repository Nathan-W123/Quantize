"""T-141 (N74): which point group does each quantize run start get under symmetry: auto, and which start did
the default runs report? Replicates run_generic's starts (rng_seed 42, 3 starts, N(0, 0.03 A) jitter, atom 0
anchored) from each run's start geometry, detects each start's group (backend.symmetry.detect_symmetry, the
'auto' path), and reads best_idx and the reported widths from existing outputs:
  held out    t140/h_P/<level>/out/base_<key>.json  (current code)
  calibration t107/<level>/out/base_<key>.json      (2026-11-29 code)
"""
import json
import sys
from pathlib import Path

import numpy as np

S = Path(__file__).resolve().parent.parent
REPO = Path("/home/user/Quantize")
sys.path[:0] = [str(REPO / ".github"), str(REPO)]
from backend.symmetry import detect_symmetry  # noqa: E402
_argv = sys.argv
sys.argv = [sys.argv[0], "method=hf", "basis=6-31g"]
import dev.pyscf_backend  # noqa: E402,F401
import scripts.accuracy_upgrades_benchmark as AUB  # noqa: E402
sys.argv = _argv

HELD = ["formaldehyde", "thioformaldehyde", "ketene", "sulfur_dioxide", "formic_acid", "aziridine", "acrolein",
        "maleic_anhydride", "benzene", "pyridine", "pyrimidine", "thiophene", "thiazole"]
CAL = ["water", "ozone", "formyl_fluoride", "fluoroacetylene", "isocyanic_acid", "vinyl_fluoride",
       "chlorofluoromethane", "fluoroethane", "acetyl_fluoride"]


def starts_for(x0, n=3, seed=42):
    rng = np.random.default_rng(seed)
    out = [x0.copy()]
    for _ in range(n - 1):
        j = rng.normal(0.0, 0.03, size=x0.shape)
        j[0] = 0.0
        out.append(x0 + j)
    return out


def run_geometry(level, key, held):
    """The start geometry the run used: its theory minimum, from the cache that harness read."""
    tag = "b3lyp_6-31gd" if level == "b3lyp" else "hf_6-31g"
    src = (S / "t130" / "root" / "output" / f"theory_geometries_{tag}.json") if held else \
          (REPO / "output" / f"theory_geometries_{tag}.json")
    d = json.loads(src.read_text())[key]
    coords = d["coords"] if isinstance(d, dict) else d
    elems = d.get("elems") if isinstance(d, dict) else None
    return np.asarray(coords, float), elems


rows = []
for level in ("hf", "b3lyp"):
    for group, keys, base in (("held", HELD, S / "t140" / "h_P" / level / "out"), ("cal", CAL, S / "t107" / level / "out")):
        for key in keys:
            f = base / f"base_{key}.json"
            if not f.exists():
                continue
            run = json.loads(f.read_text())
            x0, elems = run_geometry(level, key, group == "held")
            if elems is None:
                from dev.validation_references import VALIDATION_SET
                pool = list(AUB.scored_molecules()) + list(VALIDATION_SET)
                elems = list(next(m for m in pool if m.key == key).elems)
            pgs = [detect_symmetry(elems, s)[0] for s in starts_for(x0)]
            pg_ans = detect_symmetry(elems, np.asarray(run["coords"], float))[0]
            sds = [r.get("sd_ma") for r in (run.get("z_ref") or {}).get("rows", []) if r.get("sd_ma")]
            best = int(run["best_idx"])
            pos = [s["idx"] for s in run["starts"]].index(best)
            rows.append({"level": level, "set": group, "key": key, "start_groups": pgs, "reported_start": best,
                         "reported_group": pgs[pos], "lower_than_start1": pgs[pos] != pgs[0],
                         "answer_group_detected": pg_ans,
                         "start_bond_rms": [round(s["bond_rms_ma"], 3) for s in run["starts"]],
                         "median_bond_sd_ma": float(np.median(sds)) if sds else None})
for r in rows:
    print(f"{r['level']:5s} {r['set']:4s} {r['key']:20s} starts {r['start_groups']} reported {r['reported_start']} "
          f"({r['reported_group']}){'  <-- LOWER' if r['lower_than_start1'] else ''}  answer {r['answer_group_detected']}  "
          f"bond RMS per start {r['start_bond_rms']}  median sd {r['median_bond_sd_ma']}")
n_low_any = sum(r["start_groups"][1] != r["start_groups"][0] or r["start_groups"][2] != r["start_groups"][0] for r in rows)
print(f"\nruns {len(rows)}; runs where a jittered start lost symmetry {n_low_any}; reported a lower-symmetry start "
      f"{sum(r['lower_than_start1'] for r in rows)}")
(Path(__file__).resolve().parent / "sym141.json").write_text(json.dumps(rows, indent=1))
