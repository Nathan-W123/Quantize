"""The paper's supporting tables that need no fit: what each molecule is scored
against, the constants it is fitted to, and where every bond offset comes from.

    python -I scripts/paper_si.py [dest, default docs/paper/si]

Everything is read from the code the runs use (the molecule entries and the
shipped offsets table), so a table cannot differ from what was run:

- s2_molecules.csv   every scored molecule, the blind test's included: group, structure scored against, its
                     stated uncertainty, species and constants in each data set, sources
- s2_constants.csv   every rotational constant fitted (MHz) and its measurement uncertainty
- s3_offsets.csv     every pooled bond's theory-minus-reference error, with the class mean
- s3_pool.csv        every pool molecule: which levels use it, its bonds, its source
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_benchmark as pb  # noqa: E402
from paper_figures import LEVEL_NAME  # noqa: E402

DEST = pb.ROOT / "docs" / "paper" / "si"


def _write(path: Path, head, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(head)
        w.writerows(rows)


def _line(text) -> str:
    return " ".join(str(text or "").split())


def _digits(value, quoted: int) -> str:
    """The stored value in full, padded to its quoted decimals."""
    stored = len(repr(float(value)).partition(".")[2])
    return f"{float(value):.{max(stored, quoted)}f}"


def citations() -> dict:
    """{molecule: {"structure": [keys], "constants": [keys]}} into references.bib."""
    p = pb.ROOT / "docs" / "paper" / "molecule_sources.json"
    return json.loads(p.read_text()) if p.exists() else {}


def groups() -> dict:
    """The benchmark's score groups and, last, the blind test's molecules, which belong to none."""
    from dev.blind_references import BLIND_SET
    return {**pb.GROUPS, "blind_test": [m.key for m in BLIND_SET]}


def molecules(pool) -> tuple[list, list]:
    cite, rows, constants = citations(), [], []
    for group, keys in groups().items():
        for key in keys:
            m = pool[key]
            has_re = m.equilibrium_geometry is not None
            separate = has_re and m.geometry_re is not None
            isos = pb.isotopologue_inputs(m)
            sizes = {}
            for d in pb.DATA_SETS:
                try:
                    sub = pb.data_subset(m.elems, isos, d)
                    sizes[d] = f"{len(sub)} / {sum(len(it['components']) for it in sub)}"
                except ValueError:
                    sizes[d] = "none"
            c = cite.get(key, {})
            rows.append([group, key, m.formula, "equilibrium" if has_re else m.structure_type,
                         f"{m.geometry_re_uncertainty_ma:.2g}" if has_re and m.geometry_re_uncertainty_ma else "",
                         *[sizes[d] for d in pb.DATA_SETS],
                         _line(m.geometry_re_source if separate else m.structure_source), _line(m.constants_source),
                         "; ".join(c.get("structure", [])), "; ".join(c.get("constants", [])),
                         c.get("electronic_term", "") if has_re else "not an equilibrium structure",
                         c.get("predicates", "not looked up")])
            # The measurement part alone: the rest of the fit's weight comes from the
            # corrections each run computes, not from the data.
            for sp in m.species:
                for k in sp.component_indices:
                    constants.append([key, sp.label, "ABC"[k], _digits(sp.abc_mhz[k], sp.decimals[k]),
                                      f"{sp.measurement_sigma(k):.3g}"])
    return rows, constants


def offsets() -> tuple[list, list]:
    import scripts.build_bond_offset_table as BUILD
    from backend.spectral.bond_offsets import bond_classes_of
    scored, references = BUILD.pool_molecules()
    by_key = {m.key: m for m in [*scored, *references]}
    levels = json.loads((pb.ROOT / ".github" / "backend" / "spectral" / "data" / "bond_offsets_by_level.json")
                        .read_text())["levels"]
    name = {f"{m}/{b}": LEVEL_NAME[lv] for lv, (m, b) in pb.LEVELS.items()}
    rows, used, cite = [], {}, citations()
    for level, entry in levels.items():
        for k in entry["pool"]:
            used.setdefault(k, []).append(name[level])
        for cls, c in entry["classes"].items():
            for k, errs in c["errors_ang"].items():
                rows += [[name[level], cls, f"{1e3 * c['offset_ang']:.2f}", c["n"], k, f"{1e3 * e:.2f}"] for e in errs]
    pool = [[k, by_key[k].formula, "; ".join(used.get(k, [])) or "none",
             "; ".join(f"{b} ({cls})" for b, cls in bond_classes_of(by_key[k]).items()),
             _line(by_key[k].geometry_re_source if by_key[k].geometry_re is not None else by_key[k].structure_source),
             "; ".join(cite.get(k, {}).get("structure", []))]
            for k in by_key]
    return rows, pool


def main(argv) -> None:
    if len(argv) > 2:
        raise SystemExit(__doc__)
    dest = Path(argv[1]) if len(argv) == 2 else DEST
    _, _, aub = pb._setup("hf")
    mols, constants = molecules(pb.molecule_pool(aub))
    off, pool = offsets()
    _write(dest / "s2_molecules.csv",
           ["group", "molecule", "formula", "scored against", "stated bond uncertainty (mA)",
            *[f"{d} set: species / constants" for d in pb.DATA_SETS], "structure source", "constants source",
            "structure citation", "constants citation", "electronic term included in the structure",
            "predicates or fixed parameters in the structure's fit"], mols)
    _write(dest / "s2_constants.csv", ["molecule", "isotopologue", "constant", "B0 (MHz)", "measurement uncertainty (MHz)"],
           constants)
    _write(dest / "s3_offsets.csv", ["level", "class", "class offset (mA)", "bonds in class", "molecule",
                                     "theory minus reference (mA)"], off)
    _write(dest / "s3_pool.csv", ["molecule", "formula", "used at", "bonds pooled (class)", "source", "citation"], pool)
    held = [r for r in mols if r[1] in pb.HELD_OUT]
    n = [int(r[5].split(" / ")[0]) for r in held]
    print(f"{len(mols)} molecules, {len(constants)} constants; held out {len(held)}, {min(n)} to {max(n)} species; "
          f"{len(pool)} pool molecules, {len(off)} pooled errors")


if __name__ == "__main__":
    main(list(sys.argv))
