"""S1: every result behind the paper's averages, one line per fit and one per bond.

    python -I scripts/paper_results.py <results_dir> [dest, default docs/paper/si] [prefix, default s1]

Writes <prefix>_results.csv (bond and angle errors of every method, molecule, level and data set, with both data
weightings where a refit exists) and <prefix>_bonds.csv (the hybrid's bonds: length, stated standard deviation, error).
A run that is in no average is listed with the reason. Reads the runs and their refits; computes nothing.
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
from paper_figures import LEVEL_NAME  # noqa: E402

DEST = pb.ROOT / "docs" / "paper" / "si"
#: The run's own legs, by arm: (name in the file, words).
LEGS = {"theory": [("theory", "theory minimum")],
        "hybrid": [("hybrid", "hybrid"), ("theory_offsets", "theory less class offsets, no fit"),
                   ("me_w", "separate predicates, as run"), ("me", "separate predicates, each constant weighted on its own, as run"),
                   ("me_raw", "the same about the uncorrected theory, as run")],
        "hybrid_mp2": [("hybrid_mp2", "hybrid"), ("targets_mp2", "MP2/cc-pVTZ bonds, no fit"),
                       ("me_w_mp2", "separate predicates, as run"), ("me_mp2", "separate predicates, each constant weighted on its own, as run")]}
WORDS = {"hybrid_quadratic": "hybrid, refitted on its quadratic surface", "hybrid_pool_size": "hybrid, widths of the pool's size",
         "matched_pool_size": "matched diagonal prior, widths of the pool's size",
         "one_hessian_unadjusted": "the frequency calculation only, targets before the ring step",
         "same_weights_unadjusted": "separate predicates, in symmetry, targets before the ring step", **{n: w for n, w, _ in pc.AGAINST}}
WEIGHTS = {"0.1%": "Eq. (7)", "shared": "shared-error"}


def reason(run: dict, group: str | None, used: dict) -> str:
    """Why the paper's averages leave this run out; empty if they do not. The blind test has averages of its own."""
    own = pb.leg_status(run, {"theory": "theory", "hybrid": "me_w", "hybrid_mp2": "me_w_mp2"}[run["arm"]])     # the baseline needs the targets too
    if own or group is None:
        return own or ""
    if run["key"] not in pb.HELD_OUT:
        return "not one of the 19 test molecules"
    # a theory minimum is one run for every data set
    sets = [ks for (lv, d), ks in used.items() if lv == run["level"] and (run["arm"] == "theory" or d == run.get("data", "full"))]
    return "" if any(run["key"] in ks for ks in sets) else "another fit the averages need is missing or not valid for this molecule and level"


def results(folder: Path) -> tuple[list, list]:
    group = {k: g for g, ks in pb.GROUPS.items() for k in ks}
    fits, bonds = [], []
    controls = {k: c for k, (c, _) in pc.load(folder).items()}          # refuses refits of other runs or other scripts
    used = pc.compared(folder)
    for run in sorted(pb.load_results(folder), key=lambda r: (list(pb.LEVELS).index(r["level"]), r["key"], r["arm"], r.get("data", "full"))):
        data, arm = run.get("data", "full"), run["arm"]
        if arm not in LEGS:                              # the ablation has its own table
            continue
        who = [LEVEL_NAME[run["level"]], data, run["key"], group.get(run["key"], "blind_test"), {"theory": "-", "hybrid": "class offsets"}.get(arm, "MP2")]
        why = reason(run, group.get(run["key"]), used)

        def line(words, weights, s):
            turn = s.get("angle_rms_deg")
            fits.append([*who, words, weights, f"{s['bond_rms_ma']:.3f}", "" if turn is None else f"{turn:.4f}", why])
        for name, words in LEGS[arm]:
            if name in run:
                line(words, "Eq. (7)" if name in (arm, "me_w", "me_w_mp2") and arm != "theory" else
                     "each on its own" if name.startswith("me") else "-", run[name])
        c = controls.get((run["level"], run["key"], arm, data))
        for name, by in (c["fits"] if c else {}).items():
            for w in WEIGHTS:
                if w in by and (w == "0.1%" or not name.startswith("classic")):
                    line(WORDS[name], "each on its own" if name.startswith("classic") else WEIGHTS[w], by[w])
        if arm != "theory" and run[arm].get("per_bond"):
            x = np.asarray(run[arm]["coords"], float) if run[arm].get("coords") else None
            for b in run[arm]["per_bond"]:
                i, j = b["pair"]
                bonds.append([*who, b["bond"], f"{i}-{j}", "" if x is None else f"{np.linalg.norm(x[i] - x[j]):.5f}",
                              "" if b.get("sd_ma") is None else f"{b['sd_ma']:.2f}", f"{b['err_ma']:+.2f}", why])
    return fits, bonds


def main(argv) -> None:
    if len(argv) not in (2, 3, 4):
        raise SystemExit(__doc__)
    dest, prefix = Path(argv[2]) if len(argv) > 2 else DEST, argv[3] if len(argv) > 3 else "s1"
    fits, bonds = results(Path(argv[1]))
    dest.mkdir(parents=True, exist_ok=True)
    head = ["level", "data", "molecule", "group", "bond targets"]
    for name, cols, rows in (("results", ["method", "data weights", "bond rms (mA)", "angle rms (deg)", "in no average because"], fits),
                             ("bonds", ["bond", "atoms", "length (A)", "stated standard deviation (mA)", "error (mA)", "in no average because"], bonds)):
        with open(dest / f"{prefix}_{name}.csv", "w", newline="") as f:
            csv.writer(f, lineterminator="\n").writerows([head + cols, *rows])
    print(f"{len(fits)} fits, {len(bonds)} bonds")


if __name__ == "__main__":
    main(list(sys.argv))
