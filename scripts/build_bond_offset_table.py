"""Build the per-level bond-class offset table that ``quantize run`` ships with.

    python scripts/build_bond_offset_table.py method=hf basis=6-31g
    python scripts/build_bond_offset_table.py method=b3lyp "basis=6-31g(d)"

Writes (merges) one level into
``.github/backend/spectral/data/bond_offsets_by_level.json``.

Every offset is measured against an EQUILIBRIUM structure (decision D-493). The
pool is:

  - the scored benchmark molecules that have an r_e or r_e^SE structure inside the
    reference bar (vinyl fluoride, chlorofluoromethane, water, ozone). The five
    with only r_s or effective structures are left out: those lengths carry a
    vibrational shift as large as the bias being measured;
  - the calibration-only references (dev.monofluoro_references.CALIBRATION_ONLY);
  - every qualifying molecule of Piccardo et al. 2015 (dev.offset_references).

A calibration reference counts only if its theory minimum at this level is the
reference's conformer (``usable_calibration``). Each class's offset is the mean
over the pool's bonds of theory-minus-r_e length. No held-out validation molecule
(dev/validation_references.py) is ever in the pool; the script refuses to write a
table that contains one. scripts/accuracy_upgrades_benchmark.py keeps its own
earlier pool (its README tables were run with it), so its offsets differ.

The theory minima come from the benchmark's own cache,
output/theory_geometries_<tag>.json, computed by its ``theory_geometries``
when missing (the same optimisation the benchmark runs). The table records the
pool, each class's member count, molecules and errors, the code commit and the PySCF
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


def equilibrium_errors(mol, theory_coords) -> dict[str, list[float]]:
    """Theory-minus-r_e length of each named bond (A), by class; empty when the
    molecule has no equilibrium structure inside the reference bar."""
    import numpy as np
    from backend.spectral.bond_offsets import bond_classes_of

    if mol.equilibrium_reference_quality() != "ok":
        return {}
    ref = mol.internal_coordinates(np.asarray(mol.equilibrium_geometry, dtype=float))
    got = mol.internal_coordinates(np.asarray(theory_coords, dtype=float))
    out: dict[str, list[float]] = defaultdict(list)
    for name, cls in bond_classes_of(mol).items():
        out[cls].append(float(got[name] - ref[name]))
    return dict(out)


def pool_molecules():
    """(scored molecules, calibration-only references) the rule admits."""
    import scripts.accuracy_upgrades_benchmark as AUB
    from dev.monofluoro_references import CALIBRATION_ONLY
    from dev.offset_references import CALIBRATION_RE

    scored = [m for m in AUB.benchmark_pool() if m.equilibrium_reference_quality() == "ok"]
    return scored, [*CALIBRATION_ONLY, *CALIBRATION_RE]


def table_from(theory, scored, calibration):
    """(classes, pool keys) of the class means over exactly these molecules."""
    import numpy as np

    errors: dict[str, dict[str, list[float]]] = defaultdict(dict)
    keys = []
    for m in [*scored, *calibration]:
        by_class = equilibrium_errors(m, theory[m.key]["coords"])
        if by_class:
            keys.append(m.key)
        for cls, errs in by_class.items():
            errors[cls][m.key] = errs
    classes = {}
    for cls, by_key in sorted(errors.items()):
        v = [e for errs in by_key.values() for e in errs]
        classes[cls] = {"offset_ang": float(np.mean(v)), "n": len(v), "members": sorted(by_key),
                        "spread_ang": float(np.std(v)), "errors_ang": dict(sorted(by_key.items()))}
    return classes, keys


def build_level():
    """The table entry for the level the benchmark module was imported at."""
    import scripts.accuracy_upgrades_benchmark as AUB
    from dev.validation_references import VALIDATION_SET

    scored, references = pool_molecules()
    theory = AUB.theory_geometries([*scored, *references])
    with contextlib.redirect_stdout(io.StringIO()) as buf:
        calibration = AUB.usable_calibration(references, theory)
    classes, keys = table_from(theory, scored, calibration)
    held_out = sorted(set(keys) & {m.key for m in VALIDATION_SET})
    if held_out:
        raise SystemExit(f"refusing to write a table whose pool holds held-out molecules: {held_out}")
    return {
        "method": AUB.METHOD, "basis": AUB.BASIS,
        "classes": classes,
        "pool": keys,
        "reference": "r_e",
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
    table["about"] = ("Bond-class offsets (theory minus equilibrium bond length, Angstrom) per level, "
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
