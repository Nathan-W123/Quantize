"""The paper's blind test (D-516): six molecules nobody had looked at, listed before any run, scored once.

    python -I scripts/paper_blind.py fit <blind_dir> [processes]     (paper_controls' refits of their runs)
    python -I scripts/paper_blind.py table <blind_dir> [<main_dir>]  (beside the same numbers for the 19)

The runs are ``paper_benchmark.py run`` with the settings of the main runs, in a
folder of their own. The table gives every method of the paper's Table 6: mean
bond and angle error, the hybrid's difference from each in bond error, 95%
intervals, and no verdict. The six are never averaged with the 19. A molecule
without a valid fit is named with the reason and is missing from every mean of its
level; it is not replaced. One without a matched diagonal prior (a nearly linear
angle, D-521) is missing from that prior's rows alone."""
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
            METHODS += [(f"separate predicates, one width per kind of bond, in symmetry; {_say}", _arm, ("fits", "class_widths"), _w),
                        (f"the constants alone; {_words}", _arm, ("fits", "none"), _w)]
        else:
            METHODS += [(f"separate predicates, MP2's angles too, in symmetry; {_say}", _arm, ("fits", "same_weights_mp2_angles"), _w),
                        (f"separate predicates, MP2's angles too, as run; {_say}", _arm, ("free_baseline", "same_weights_mp2_angles"), _w)]
        METHODS += [(f"matched diagonal prior; {_say}", _arm, ("fits", "matched"), _w)]
        if _arm == "hybrid":                                     # question 1(b) again, both priors at the size of the pool's errors (D-518)
            METHODS += [(f"hybrid at the size of the errors; {_say}", _arm, ("fits", "hybrid_pool_size"), _w),
                        (f"matched diagonal prior at the size of the errors; {_say}", _arm, ("fits", "matched_pool_size"), _w)]
METHODS += [("separate predicates, each constant weighted on its own; class offsets", "hybrid", ("fits", "classic"), "0.1%"),
            ("tight predicates on uncorrected MP2 values", "hybrid_mp2", ("fits", "practised"), "0.1%")]


def blind_keys() -> tuple:
    sys.path[:0] = [p for p in (str(pb.ROOT), str(pb.ROOT / ".github")) if p not in sys.path]
    from dev.blind_references import BLIND_SET
    return tuple(m.key for m in BLIND_SET)


def why_not(runs: dict, level: str, key: str) -> list:
    """Why a molecule has no valid hybrid, one reason per kind of target."""
    legs = {"hybrid": ("class offsets", "me_w"), "hybrid_mp2": ("MP2 targets", "me_w_mp2")}           # those legs also say if the targets were used
    return [f"{words}: {bad}" for arm, (words, leg) in legs.items() if (bad := pb.leg_status(runs.get((level, key, arm)), leg))]


def error(got: dict, runs: dict, level: str, key: str, method: tuple, of: str = "bond_rms_ma") -> float:
    """The bond RMS error (mA) of one method, or its ``angle_rms_deg``; nan where the run has no valid one, and for the angles of
    the class offsets alone, which are bond lengths only."""
    _, arm, what, *w = method
    run = runs.get((level, key, arm))
    if isinstance(what, str):
        return run[what].get(of, np.nan) if pb.leg_status(run, what) is None else np.nan
    if pb.leg_status(run, "me_w" if arm == "hybrid" else "me_w_mp2"):
        return np.nan
    if (level, key, arm, "full") not in got:
        raise SystemExit(f"{level} {key} {arm}: a valid run without its refits; run 'fit' first")
    c = got[level, key, arm, "full"][0]
    if what is None:                                             # the hybrid: the run's own answer, or its refit with the other weights
        return run[arm][of] if w[0] == "0.1%" else c["fits"]["hybrid_quadratic"][w[0]][of]
    return c[what[0]].get(what[1], {}).get(w[0], {}).get(of, np.nan)


def read(folder: Path) -> tuple:
    """(refits, runs) of a folder."""
    return pc.load(folder), {(r["level"], r["key"], r["arm"]): r for r in pb.load_full_results(folder)}


def errors(folder: tuple, level: str, keys, of: str = "bond_rms_ma") -> dict:
    """{method: its error for each of ``keys``}."""
    return {m: np.array([error(*folder, level, k, m, of) for k in keys], float) for m in METHODS}


def hybrid_of(method: tuple) -> tuple:
    """The hybrid a method is set against: the same targets, weights and size of the prior."""
    arm, w = ("hybrid_mp2" if method[1] == "hybrid_mp2" else "hybrid"), (method[3] if len(method) > 3 else "0.1%")
    what = ("fits", "hybrid_pool_size") if method[2] and method[2][1] in ("hybrid_pool_size", "matched_pool_size") else None
    return next(m for m in METHODS if m[1] == arm and m[2] == what and m[3] == w)


def summary(e: dict, angles: dict, keep) -> dict:
    """{method: (n, mean bond error, mean angle error, difference of its hybrid from it in bond error, interval)} over the molecules
    ``keep`` marks. A method some of them lack (the constants alone do not always fix every bond) is averaged over those that have
    it, and n says so."""
    import paper_figures as pf
    out = {}
    for m, v in e.items():
        h = e[hybrid_of(m)]
        use = keep & np.isfinite(v) & np.isfinite(h)
        d = (h - v)[use]
        out[m] = (int(use.sum()), *(float(q[use].mean()) if use.any() else np.nan for q in (v, angles[m])), float(d.mean()) if use.any() else np.nan,
                  pf.interval(d) if len(d) > 2 and m != hybrid_of(m) else None)
    return out


def provenance(blind: dict, main: dict) -> list:
    """Which commits the runs come from, refusing blind runs whose settings are not those of the main runs."""
    first = lambda runs: next(r for k, r in runs.items() if k[2] != "theory")  # noqa: E731
    a, b = first(blind), first(main)
    for name in ("exact_step", "electronic_term"):
        if a.get(name) != b.get(name):
            raise SystemExit(f"the blind runs have {name} = {a.get(name)}, the main runs {b.get(name)}")
    c, m = a["provenance"]["commit"], b["provenance"]["commit"]
    changed = pb._git("diff", "--name-only", f"{m}..{c}", "--", ".github", "runner") if c != m else ""
    return [f"Blind runs: commit {c}. Main runs: commit {m}. Engine files changed between them: {', '.join(changed.split()) or 'none'}."]


def table(folder: Path, main: Path | None = None) -> str:
    import paper_figures as pf
    from dev.blind_references import COARSE
    keys, blind = blind_keys(), read(folder)
    theirs = None if main is None else read(main)
    lines = ["The blind test (D-516): bond RMS error (mA). The difference is the hybrid with the same targets and weights minus the method, so negative favours the hybrid. "
             "95% intervals over the molecules, no verdict.", *(provenance(blind[1], theirs[1]) if theirs else [])]
    for level in pb.LEVELS:
        e, angles = errors(blind, level, keys), errors(blind, level, keys, "angle_rms_deg")
        hybrids = np.array([e[m] for m in METHODS if m[2] is None])
        ok = np.isfinite(hybrids).all(axis=0)
        fine = ok & np.array([k not in COARSE for k in keys])
        lines += ["", f"## {level}" + ("" if ok.any() else ": nothing to show")]
        if ok.any():
            sets = [(f"the {ok.sum()}", summary(e, angles, ok)), (f"without {' and '.join(COARSE)} ({fine.sum()})", summary(e, angles, fine))]
            if theirs:
                use = pf.valid_rows(main)[1][level]              # the very ones the main tables average
                sets.append((f"the main test molecules ({len(use)})",
                             summary(errors(theirs, level, use), errors(theirs, level, use, "angle_rms_deg"), np.ones(len(use), bool))))
            lines += ["", "| method | " + " | ".join(f"{w}: n | bonds, mean | angles, mean (deg) | difference (95% interval)" for w, _ in sets) + " |",
                      "|---|" + "---:|---:|---:|---|" * len(sets)]
            for m in METHODS:
                cells = []
                for _, s in sets:
                    n, mean, angle, d, span = s[m]
                    cells.append(f"{n} | {mean:.2f} | {f'{angle:.2f}' if np.isfinite(angle) else '-'} | " + ("" if m == hybrid_of(m) else f"{d:+.2f}" + (" ({:+.2f} to {:+.2f})".format(*span) if span else ""))
                                 if n else "0 | - | - | ")
                lines.append(f"| {m[0]} | " + " | ".join(cells) + " |")
            lines += ["", "| each molecule | " + " | ".join(keys) + " |", "|---|" + "---:|" * len(keys)]
            lines += [f"| {m[0]} | " + " | ".join(f"{v:.2f}" if np.isfinite(v) else "-" for v in e[m]) + " |" for m in METHODS]
        if not ok.all():
            lines += ["", "No valid fit, so in no mean:", *(f"- {k} ({'; '.join(why_not(blind[1], level, k))})" for k, o in zip(keys, ok) if not o)]
        bare = [k for k in keys if any((level, k, arm, "full") in blind[0] and not blind[0][level, k, arm, "full"][0]["matched_exists"] for arm in ("hybrid", "hybrid_mp2"))]
        if bare:
            lines += ["", f"No matched diagonal prior, because of a nearly linear angle: {', '.join(bare)}"]
    return "\n".join(lines)


if __name__ == "__main__":
    if len(sys.argv) in (3, 4) and sys.argv[1] == "fit":
        pc.fit_all(Path(sys.argv[2]).resolve(), blind_keys(), int((*sys.argv, 1)[3]))
    elif len(sys.argv) in (3, 4) and sys.argv[1] == "table":
        pb._setup("hf")
        print(table(*(Path(p).resolve() for p in sys.argv[2:])))
    else:
        raise SystemExit(__doc__)
