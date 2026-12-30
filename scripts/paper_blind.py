"""The paper's blind test (D-516): six molecules nobody had looked at, listed before any run, scored once.

    python -I scripts/paper_blind.py fit <blind_dir>                 (paper_controls' refits of their runs)
    python -I scripts/paper_blind.py table <blind_dir> [<main_dir>]  (beside the same numbers for the 19)

The runs are ``paper_benchmark.py run`` with the settings of the main runs, in a
folder of their own. The table gives every method of the paper's Table 6: mean
bond error, the hybrid's difference from each, 95% intervals, and no verdict. The
six are never averaged with the 19. A molecule without a valid fit is named and
is missing from every mean of its level; it is not replaced."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [p for p in (str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent)) if p not in sys.path]
import paper_benchmark as pb  # noqa: E402
import paper_controls as pc  # noqa: E402

#: (words, the run that has it, what): a leg of that run, None for its hybrid, or the place and name of a refit; the last two with their weights.
METHODS = [("theory minimum", "theory", "theory"),
           ("bond lengths corrected by class offsets, no fit", "hybrid", "theory_offsets"),
           ("MP2/cc-pVTZ minimum", "hybrid_mp2", "theory_mp2")]
for _arm, _targets in (("hybrid", "class offsets"), ("hybrid_mp2", "MP2")):
    for _w, _words in (("0.1%", "Eq. (7)"), ("shared", "shared-error weights")):
        _say = f"{_targets}, {_words}"
        METHODS += [(f"hybrid; {_say}", _arm, None, _w),
                    (f"separate predicates, in symmetry; {_say}", _arm, ("fits", "same_weights"), _w),
                    (f"separate predicates, as run; {_say}", _arm, ("free_baseline", "same_weights"), _w)]
        if _arm == "hybrid":
            METHODS += [(f"separate predicates, one width per kind of bond; {_say}", _arm, ("fits", "class_widths"), _w),
                        (f"the constants alone; {_words}", _arm, ("fits", "none"), _w)]
        else:
            METHODS += [(f"separate predicates, MP2's angles too; {_say}", _arm, ("fits", "same_weights_mp2_angles"), _w)]
        METHODS += [(f"matched diagonal prior; {_say}", _arm, ("fits", "matched"), _w)]
METHODS += [("separate predicates, each constant weighted on its own; class offsets", "hybrid", ("fits", "classic"), "0.1%"),
            ("tight predicates on uncorrected MP2 values", "hybrid_mp2", ("fits", "practised"), "0.1%")]


def blind_keys() -> tuple:
    sys.path[:0] = [p for p in (str(pb.ROOT), str(pb.ROOT / ".github")) if p not in sys.path]
    from dev.blind_references import BLIND_SET
    return tuple(m.key for m in BLIND_SET)


def error(got: dict, runs: dict, level: str, key: str, method: tuple) -> float:
    """The bond RMS error (mA) of one method, nan where the run has no valid one."""
    _, arm, what, *w = method
    run = runs.get((level, key, arm))
    if isinstance(what, str):
        return run[what]["bond_rms_ma"] if pb.leg_status(run, what) is None else np.nan
    if (level, key, arm, "full") not in got or pb.leg_status(run, "me_w" if arm == "hybrid" else "me_w_mp2"):    # also: the targets were not used
        return np.nan
    c = got[level, key, arm, "full"][0]
    if what is None:                                             # the hybrid: the run's own answer, or its refit with the other weights
        return run[arm]["bond_rms_ma"] if w[0] == "0.1%" else c["fits"]["hybrid_quadratic"][w[0]]["bond_rms_ma"]
    return c[what[0]].get(what[1], {}).get(w[0], {}).get("bond_rms_ma", np.nan)


def errors(folder: Path, level: str, keys) -> dict:
    """{method: its error for each of ``keys``}."""
    got = pc.load(folder)
    runs = {(r["level"], r["key"], r["arm"]): r for r in pb.load_full_results(folder)}
    return {m: np.array([error(got, runs, level, k, m) for k in keys], float) for m in METHODS}


def hybrid_of(method: tuple) -> tuple:
    """The hybrid a method is set against: the same targets and weights."""
    arm, w = ("hybrid_mp2" if method[1] == "hybrid_mp2" else "hybrid"), (method[3] if len(method) > 3 else "0.1%")
    return next(m for m in METHODS if m[1] == arm and m[2] is None and m[3] == w)


def summary(e: dict, keep) -> dict:
    """{method: (n, mean, difference of its hybrid from it, interval)} over the molecules ``keep`` marks. A method some of
    them lack (the constants alone do not always fix every bond) is averaged over those that have it, and n says so."""
    import paper_figures as pf
    out = {}
    for m, v in e.items():
        h = e[hybrid_of(m)]
        use = keep & np.isfinite(v) & np.isfinite(h)
        d = (h - v)[use]
        out[m] = (int(use.sum()), float(v[use].mean()) if use.any() else np.nan, float(d.mean()) if use.any() else np.nan,
                  pf.interval(d) if len(d) > 2 and m[2] is not None else None)
    return out


def table(folder: Path, main: Path | None = None) -> str:
    import paper_figures as pf
    from dev.blind_references import COARSE
    keys = blind_keys()
    lines = ["The blind test (D-516): bond RMS error (mA). The difference is the hybrid with the same targets and weights minus the method, so negative favours the hybrid. "
             "95% intervals over the molecules, no verdict."]
    for level in pb.LEVELS:
        e = errors(folder, level, keys)
        hybrids = np.array([e[m] for m in METHODS if m[2] is None])
        ok = np.isfinite(hybrids).all(axis=0)
        fine = ok & np.array([k not in COARSE for k in keys])
        if not ok.any():
            lines += ["", f"## {level}: nothing to show"]
            continue
        sets = [(f"the {ok.sum()}", summary(e, ok)), (f"without {' and '.join(COARSE)} ({fine.sum()})", summary(e, fine))]
        if main is not None:
            theirs = pf.valid_rows(main)[1][level]               # the very ones the main tables average
            sets.append((f"the main test molecules ({len(theirs)})", summary(errors(main, level, theirs), np.ones(len(theirs), bool))))
        lines += ["", f"## {level}", "", "| method | " + " | ".join(f"{w}: n | mean | difference (95% interval)" for w, _ in sets) + " |", "|---|" + "---:|---:|---|" * len(sets)]
        for m in METHODS:
            cells = []
            for _, s in sets:
                n, mean, d, span = s[m]
                cells.append(f"{n} | {mean:.2f} | " + ("" if m[2] is None else f"{d:+.2f}" + (" ({:+.2f} to {:+.2f})".format(*span) if span else "")) if n else "0 | - | ")
            lines.append(f"| {m[0]} | " + " | ".join(cells) + " |")
        lines += ["", "| each molecule | " + " | ".join(keys) + " |", "|---|" + "---:|" * len(keys)]
        lines += [f"| {m[0]} | " + " | ".join(f"{v:.2f}" if np.isfinite(v) else "-" for v in e[m]) + " |" for m in METHODS]
        if not ok.all():
            lines += ["", "No valid fit, so in no mean: " + ", ".join(k for k, o in zip(keys, ok) if not o)]
    return "\n".join(lines)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "fit":
        pc.fit_all(Path(sys.argv[2]).resolve(), blind_keys())
    elif len(sys.argv) in (3, 4) and sys.argv[1] == "table":
        pb._setup("hf")
        print(table(*(Path(p).resolve() for p in sys.argv[2:])))
    else:
        raise SystemExit(__doc__)
