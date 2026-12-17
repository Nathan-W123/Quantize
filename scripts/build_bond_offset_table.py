"""Build the per-level bond-class offset table that ``quantize run`` ships with.

    python scripts/build_bond_offset_table.py method=hf basis=6-31g
    python scripts/build_bond_offset_table.py method=b3lyp "basis=6-31g(d)"

Writes (merges) one level into
``.github/backend/spectral/data/bond_offsets_by_level.json``.

The offsets are exactly the benchmark's (scripts/accuracy_upgrades_benchmark.py):
the pool is the nine scored benchmark molecules plus the calibration-only
references whose theory minimum at this level is the reference's conformer
(``usable_calibration``); each class's offset is the mean over the pool of
theory-minus-reference bond length (``offsets_pool`` and
``leave_one_out_offsets`` with no molecule left out). No held-out validation
molecule (dev/validation_references.py) is ever in the pool; the script
refuses to write a table that contains one.

The theory minima come from the benchmark's own cache,
output/theory_geometries_<tag>.json, computed by its ``theory_geometries``
when missing (the same optimisation the benchmark runs). The table records the
pool, each class's member count and molecules, the code commit and the PySCF
version, so a regenerated table can be compared with the shipped one
(dev/tests/test_bond_offset_tilt.py does that whenever the cache exists).
"""
from __future__ import annotations

import contextlib
import datetime
import io
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TABLE = ROOT / ".github" / "backend" / "spectral" / "data" / "bond_offsets_by_level.json"


def build_level():
    """The table entry for the level the benchmark module was imported at."""
    import numpy as np
    import scripts.accuracy_upgrades_benchmark as AUB
    from dev.monofluoro_references import CALIBRATION_ONLY
    from dev.validation_references import VALIDATION_SET

    pool = AUB.benchmark_pool()
    theory = AUB.theory_geometries(list(pool) + list(CALIBRATION_ONLY))
    with contextlib.redirect_stdout(io.StringIO()) as buf:
        calibration = AUB.usable_calibration(list(CALIBRATION_ONLY), theory)
    keys = [m.key for m in list(pool) + list(calibration)]
    held_out = sorted(set(keys) & {m.key for m in VALIDATION_SET})
    if held_out:
        raise SystemExit(f"refusing to write a table whose pool holds held-out molecules: {held_out}")
    per_molecule = AUB.offsets_pool(theory, keys)
    members: dict[str, list[float]] = defaultdict(list)
    who: dict[str, list[str]] = defaultdict(list)
    for key, by_class in per_molecule.items():
        for cls, errs in by_class.items():
            members[cls].extend(float(e) for e in errs)
            who[cls].extend([key] * len(errs))
    classes = {cls: {"offset_ang": float(np.mean(v)), "n": len(v), "members": sorted(set(who[cls])),
                     "spread_ang": float(np.std(v))}
               for cls, v in sorted(members.items())}
    return {
        "method": AUB.METHOD, "basis": AUB.BASIS,
        "classes": classes,
        "pool": keys,
        "calibration_left_out": buf.getvalue().strip(),
        "theory_cache": f"output/theory_geometries_{AUB.METHOD}_{AUB.BASIS}".replace("(", "").replace(")", "")
                        + ".json",
    }


def main():
    sys.path[:0] = [str(ROOT / ".github"), str(ROOT)]
    args = [a for a in sys.argv[1:] if a.startswith(("method=", "basis="))]
    if len(args) != 2:
        raise SystemExit(__doc__)
    sys.argv = [sys.argv[0]] + args
    import dev.pyscf_backend  # noqa: F401  registers pyscf_hf
    import pyscf
    entry = build_level()
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True).stdout.strip() or "unknown"
    entry["generated"] = {"date": datetime.date.today().isoformat(), "commit": commit,
                          "pyscf": pyscf.__version__}
    table = json.loads(TABLE.read_text()) if TABLE.exists() else {"levels": {}}
    table["about"] = ("Bond-class offsets (theory minus reference bond length, Angstrom) per level, "
                      "from scripts/build_bond_offset_table.py; read by backend.spectral.bond_offset_tilt.")
    level_key = f"{entry['method'].strip().lower()}/{entry['basis'].strip().lower()}"
    table["levels"][level_key] = entry
    TABLE.parent.mkdir(parents=True, exist_ok=True)
    TABLE.write_text(json.dumps(table, indent=1, sort_keys=True) + "\n")
    print(f"{level_key}: pool {entry['pool']}")
    for cls, c in entry["classes"].items():
        print(f"  {cls:6s} {1e3 * c['offset_ang']:+8.2f} mA  n={c['n']:2d}  {c['members']}")


if __name__ == "__main__":
    main()
