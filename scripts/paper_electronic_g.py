"""Rotational g tensors of the paper's molecules (docs/paper/electronic_g.json).

Diagonal elements along the principal axes A, B, C of every scored species, at
B3LYP/6-31G(d) with London orbitals (backend.spectral.electronic_g) and the
B3LYP/6-31G(d) minimum. paper_benchmark.py runs at both levels take the
electronic contribution to the rotational constants, -(m_e/m_p) g B, from here.

    python -I scripts/paper_electronic_g.py run <molecule> <out.json>
    python -I scripts/paper_electronic_g.py add <docs/paper/electronic_g.json> <out.json> ...

``run`` writes {molecule: {species: [g_A, g_B, g_C]}} and the CPU seconds;
``add`` puts molecules that the table does not hold into it and refuses to
change one it does.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_benchmark as pb  # noqa: E402


def compute(key: str) -> dict:
    method, basis, aub = pb._setup("b3lyp")
    from backend.spectral.electronic_g import g_tensors_for_isotopologues
    mol = pb.molecule_pool(aub)[key]
    x = pb.theory_minimum(aub, mol, method, basis)
    c0 = pb._cpu_seconds()
    g = g_tensors_for_isotopologues(list(mol.elems), x, pb.isotopologue_inputs(mol), method=method, basis=basis,
                                    implementation="giao")
    # A linear molecule has no A constant and an axis with no inertia: no element there.
    row = lambda t: [round(float(t[c]), 5) if np.isfinite(t[c]) else None for c in "ABC"]  # noqa: E731
    return {key: {name: row(t) for name, t in g.items()}, "seconds": round(pb._cpu_seconds() - c0, 1)}


def add(table: Path, parts: list) -> list:
    out, new = json.loads(table.read_text()), []
    for p in parts:
        for key, g in json.loads(Path(p).read_text()).items():
            if key == "seconds":
                continue
            if key in out and out[key] != g:
                raise SystemExit(f"{key} is in {table} with other values")
            new += [key] * (key not in out)
            out[key] = g
    head = {k: v for k, v in out.items() if k.startswith("_")}
    rows = [f" {json.dumps(k)}: {json.dumps(v)}" for k, v in [*head.items(), *sorted((k, v) for k, v in out.items() if k not in head)]]
    table.write_text("{\n" + ",\n".join(rows) + "\n}\n")
    return new


def main(argv) -> None:
    if len(argv) == 4 and argv[1] == "run":
        r = compute(argv[2])
        Path(argv[3]).write_text(json.dumps(r, indent=1) + "\n")
        print(json.dumps(r))
    elif len(argv) > 3 and argv[1] == "add":
        print("added:", ", ".join(add(Path(argv[2]), argv[3:])) or "nothing")
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(list(sys.argv))
