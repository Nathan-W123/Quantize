"""S4: in which fits the exact second derivative of the data's part of the objective differs from the Gauss-Newton one.

    python -I scripts/paper_curvature.py <results_dir>

The program compares the two along the three softest symmetric directions and, where they differ by more than half,
takes the exact one for the reported standard deviations. Its message can be lost in a long list of warnings, so the
comparison is made again here from what each run saved: along every symmetric direction, and with what the change does
to the standard deviations of the bonds. No score is read.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_controls as pc  # noqa: E402
import paper_prior_shape as ps  # noqa: E402

SOFTEST = 3        # the directions the program tests
PART = 0.5         # and how much may be missing before it acts


def curvatures(inp) -> dict:
    """{"relative": (exact - Gauss-Newton) / Gauss-Newton of the whole objective along each eigendirection, softest first,
    "sd_change": the largest relative change of a bond's sd from the replaced ones}."""
    f = inp.data()
    half = lambda u: 0.5 * float(np.sum(f(u) ** 2))  # noqa: E731
    J = inp.information()
    w, V = np.linalg.eigh(J + inp.alpha * inp.H)
    exact = np.empty(len(w))
    for k, v in enumerate(V.T):
        h = float(np.clip(0.05 / np.sqrt(w[k]), 1e-5, 1e-3))
        second = lambda t: (half(t * v) - 2 * half(0 * v) + half(-t * v)) / t ** 2  # noqa: E731, B023
        exact[k] = (4 * second(h / 2) - second(h)) / 3 + inp.alpha * float(v @ inp.H @ v)
    relative = exact / w - 1
    used = np.where((np.arange(len(w)) < SOFTEST) & (np.abs(relative) > PART) & (exact > 0), exact, w)
    before, after = (ps.sd((V / q) @ V.T, inp.bonds) for q in (w, used))
    return {"relative": relative, "sd_change": float(np.max(np.abs(after / before - 1)))}


def table(folder: Path) -> str:
    pool, rows = pc.molecules(), []
    for p in sorted(folder.glob("*_inputs.npz")):
        run = json.loads(p.with_name(p.name.replace("_inputs.npz", ".json")).read_text())
        got = curvatures(pc.Inputs(p, pool[run["key"]].elems))
        rows.append((run, got["relative"], got["sd_change"]))
    lines = [f"{len(rows)} fits", "", "| level | molecule | data | targets | largest difference along the three softest directions | along the others | exact one used | largest change of a bond's sd |",
             "|---|---|---|---|---:|---:|---|---:|"]
    for run, rel, change in sorted(rows, key=lambda x: -np.abs(x[1][:SOFTEST]).max()):
        most = lambda v: f"{v[np.argmax(np.abs(v))]:+.0%}" if len(v) else "-"  # noqa: E731
        hit = np.abs(rel[:SOFTEST]) > PART
        lines.append(f"| {run['level']} | {run['key']} | {run.get('data', 'full')} | {'MP2' if run['arm'] == 'hybrid_mp2' else 'class offsets'} | {most(rel[:SOFTEST])} | {most(rel[SOFTEST:])} | "
                     f"{'yes' if hit.any() else 'no'} | {change:.0%} |")
    return "\n".join(lines)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    print(table(Path(sys.argv[1]).resolve()))
