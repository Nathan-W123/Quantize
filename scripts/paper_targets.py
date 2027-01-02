"""How good the bond targets are before any fit: S1's list of every target and the paper's Tables 1 and 2
(their rows for the test molecules and for MP2).

    python -I scripts/paper_targets.py <results_dir> [dest, default docs/paper/si]

Reads the theory minimum and the targets each run saved; no fit and no fitted structure is read, so this
may be run before any score. Writes s1_targets.csv and prints the summary.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_benchmark as pb  # noqa: E402
import paper_controls as pc  # noqa: E402
import paper_prior_shape as ps  # noqa: E402
from paper_figures import LEVEL_NAME  # noqa: E402

DEST = pb.ROOT / "docs" / "paper" / "si"
#: columns of errors against the reference, mA
WHAT = ("theory", "offsets_before", "offsets", "mp2")


def _saved(folder: Path, level: str, key: str, arm: str):
    """(theory minimum, {(i, j): target}) of one full-data run, or None if it has not been run or has no targets."""
    path = folder / f"{level}_{key}_{arm}_inputs.npz"
    if not path.exists():
        return None
    run = json.loads((folder / f"{level}_{key}_{arm}.json").read_text())
    wanted = "mp2" if arm == "hybrid_mp2" else None
    with np.load(path, allow_pickle=False) as z:
        x = np.array(z["coords_theory"])
        applied = run["tilt"]["applied"] and run["tilt"].get("targets") == wanted and not run["tilt"].get("fallback_from")
        pairs = zip(z["tilt_pairs"], z["tilt_targets_ang"]) if applied else ()
        return x, {tuple(sorted(map(int, p))): float(t) for p, t in pairs}


def errors(folder: Path, level: str, mol) -> list:
    """One row per named bond: name, kind, class, reference (A) and the errors WHAT (mA; None: no such target).
    "offset" says whether the bond's class has one. Without one the target of a shifted surface is the theory
    length, which the ring step may still move; if no bond has one there is no shift and no target."""
    from backend.spectral.bond_offset_tilt import bond_class
    ref = mol.internal_coordinates(pb.reference_coords(mol))
    cls, mp2 = (_saved(folder, level, mol.key, arm) for arm in ("hybrid", "hybrid_mp2"))
    seen = cls or mp2
    if seen is None:
        return []
    x = seen[0]
    raw = {p: t for p, t in pc.targets_before_the_rings(level, mol, x).items() if cls and p in cls[1]}
    of = lambda pairs, table: (float(np.mean([table[tuple(sorted(p))] for p in pairs]))  # noqa: E731
                               if table and all(tuple(sorted(p)) in table for p in pairs) else None)
    out = []
    for name, pairs in mol.bonds.items():
        a, b = (mol.elems[i] for i in pairs[0])
        lengths = {"theory": float(np.mean([np.linalg.norm(x[i] - x[j]) for i, j in pairs])), "offsets_before": of(pairs, raw),
                   "offsets": of(pairs, cls and cls[1]), "mp2": of(pairs, mp2 and mp2[1])}
        out.append({"bond": name, "offset": pc.with_offset(level, a, b), "kind": "O-O" if (a, b) == ("O", "O") else ps.table_3_kind(a, b), "class": bond_class(a, b), "n": len(pairs), "reference": ref[name],
                    **{w: None if v is None else 1e3 * (v - ref[name]) for w, v in lengths.items()}})
    return out


def _rms(v) -> float:
    return float(np.sqrt(np.mean(np.square(v)))) if len(v) else float("nan")


def summary(found: dict) -> dict:
    """{row: value} from {molecule: rows}: a mean over molecules of each one's rms. Where all bonds count, one without
    a target counts at the theory length, as in the benchmark's own score."""
    kept = {k: r for k, r in found.items() if r}
    some = {k: r for k, r in kept.items() if any(b["offset"] and b["offsets"] is not None for b in r)}
    only = {k: [b for b in r if b["offset"]] for k, r in some.items()}
    mean = lambda rows, w, stay: float(np.mean([  # noqa: E731
        _rms([b[w] if b[w] is not None else b["theory"] for b in r if stay or b[w] is not None]) for r in rows.values()])) if rows else float("nan")
    whole = {k: r for k, r in kept.items() if all(b["mp2"] is not None for b in r)}
    return {f"theory, {len(kept)} molecules": mean(kept, "theory", True),
            f"class offsets before the ring step, {len(kept)} molecules, all bonds": mean(kept, "offsets_before", True),
            f"the same without the molecules that have no offset at all, {len(some)}": mean(some, "offsets_before", True),
            f"the same {len(some)}, only bonds with an offset, before the ring step": mean(only, "offsets_before", False),
            f"the same {len(some)}, only bonds with an offset, after the ring step": mean(only, "offsets", False),
            f"the same {len(some)}, all bonds, after the ring step": mean(some, "offsets", True),
            f"MP2, {len(whole)} molecules": mean(whole, "mp2", False)}


def by_kind(found: dict) -> dict:
    """{kind: {what: (number of named bonds, rms error)}} over the test molecules; class offsets: only bonds that have one."""
    rows = [b for r in found.values() for b in r]
    has = lambda b, k, w: b["kind"] == k and b[w] is not None and (b["offset"] or not w.startswith("offsets"))  # noqa: E731
    return {k: {w: (len(v := [b[w] for b in rows if has(b, k, w)]), _rms(v)) for w in WHAT} for k in dict.fromkeys([*ps.TABLE_3[:4], "O-O", ps.TABLE_3[4]]) if any(b["kind"] == k for b in rows)}


def main(argv) -> None:
    if len(argv) not in (2, 3):
        raise SystemExit(__doc__)
    folder, dest = Path(argv[1]), Path(argv[2]) if len(argv) == 3 else DEST
    mols, out = pc.molecules(), []
    for level in pb.LEVELS:
        found = {k: errors(folder, level, mols[k]) for k in pb.HELD_OUT}
        out += [[LEVEL_NAME[level], k, b["bond"], b["n"], b["class"], "yes" if b["offset"] else "no", f"{b['reference']:.5f}",
                 *("" if b[w] is None else f"{b[w]:.2f}" for w in WHAT)] for k, r in found.items() for b in r]
        missing = [k for k, r in found.items() if not r]
        print(f"\n## {LEVEL_NAME[level]}" + (f" (not run: {', '.join(missing)})" if missing else ""))
        if len(missing) == len(found):
            continue
        for name, v in summary(found).items():
            print(f"| {name} | {v:.1f} |")
        print("\n| kind of bond, test molecules | n | theory | n | before the ring step | n | class offsets | n | MP2 |")
        for k, r in by_kind(found).items():
            print(f"| {k} | " + " | ".join(f"{n} | {v:.1f}" if n else "0 | -" for n, v in r.values()) + " |")
        moved = sorted(((abs(b["offsets"] - b["offsets_before"]), k, b["bond"]) for k, r in found.items() for b in r if b["offsets_before"] is not None), reverse=True)
        print("\nmoved most by the ring step: " + ", ".join(f"{k} {b} {d:.1f} mA" for d, k, b in moved[:6]))
    dest.mkdir(parents=True, exist_ok=True)
    with open(dest / "s1_targets.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["level", "molecule", "bond", "equal bonds", "class", "class has an offset", "reference (A)", "theory minus reference (mA)",
                    "class target before the ring step", "class target used", "MP2 target"])
        w.writerows(out)


if __name__ == "__main__":
    main(list(sys.argv))
