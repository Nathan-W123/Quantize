"""The paper's figures, paired comparisons and per-molecule tables (T-238).

Reads finished results only (scripts/paper_benchmark.py's JSON files, one
commit, clean tree) and runs no quantum chemistry:

    python -I scripts/paper_figures.py all     <out_dir> <dest_dir>      every full-data item below
    python -I scripts/paper_figures.py paired  <out_dir>                 the main comparison (D-499)
    python -I scripts/paper_figures.py partial <partial_dir> <dest_dir>  the comparison on sparse data, as run
    python -I scripts/paper_figures.py scarce  <out_dir> <partial_dir> <dest_dir>  the sparse-data figure and its table
                                                                         (after paper_controls.py fit on both folders)
    python -I scripts/paper_figures.py sparse  <out_dir> <partial_dir> <dest_dir> [hf|b3lyp]  the mean error against the data set, and its table
    python -I scripts/paper_figures.py errors  <out_dir> <dest_dir>      fig_errors alone (the bond error of each molecule)
                                                                         (all, sparse and errors need paper_controls.py fit first too)
    python -I scripts/paper_figures.py method  <dest_dir>                the drawing of the method (no results in it)
    python -I scripts/paper_figures.py molecules <dest_dir>              the drawings of the test molecules (no results in them)

``all`` writes fig_errors, fig_cost and fig_widths (PDF and PNG), si_molecules.csv
(every leg's bond and angle RMS), si_bonds.csv (each bond's error under each
method, with the hybrid's width) and paired.txt.

THE MAIN COMPARISON (rule D-499, written before the results). Over the held-out
molecules valid at a level: the mean paired difference in bond RMS between the
hybrid and each baseline, with a 95% interval: at each end the wider of the
paired t interval and the paired bootstrap's (which alone runs narrow for so few
molecules). "More accurate" is printed only when it lies wholly below zero.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_benchmark as pb  # noqa: E402

LEVEL_NAME = {"hf": "HF/6-31G", "b3lyp": "B3LYP/6-31G(d)"}
MOLECULE_NAME = {
    "aziridine": "aziridine", "acrolein": "acrolein", "pyridine": "pyridine", "oxazole": "oxazole", "furan": "furan",
    "cyclopropanone": "cyclopropanone", "triazole_124": "1,2,4-triazole", "pyrimidine": "pyrimidine",
    "thiazole": "thiazole", "thiophene": "thiophene", "formaldehyde": "formaldehyde", "formic_acid": "formic acid",
    "ketene": "ketene", "sulfur_dioxide": "sulfur dioxide", "thioformaldehyde": "thioformaldehyde",
    "benzene": "benzene", "maleic_anhydride": "maleic anhydride", "hydrazoic_acid": "hydrazoic acid",
    "dimethyl_ether": "dimethyl ether"}
#: One entity, one colour and marker, in every figure. Theory is context, so grey.
STYLE = {"theory": ("#8a8a8a", "|", "theory alone"), "me_w": ("#f47230", "s", "separate predicates"),
         "class_widths": ("#a34a12", "v", "separate predicates, class widths"),
         "hybrid": ("#257de0", "o", "hybrid fit, class offsets"), "hybrid_mp2": ("#00b894", "^", "hybrid fit, MP2 targets"),
         "ccsdt": ("#191919", "D", "CCSD(T)/cc-pVTZ")}
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
#: (arm, leg, baseline leg, words): what the hybrid is compared with on full data.
PAIRS = [("hybrid", "me_w", "class offsets", "separate predicates, same data weights"),
         ("hybrid", "me", "class offsets", "separate predicates, own weights"),
         ("hybrid", "me_raw", "class offsets", "separate predicates about the uncorrected theory"),
         ("hybrid", "theory_offsets", "class offsets", "the bond targets alone"),
         ("hybrid_mp2", "me_w_mp2", "MP2 targets", "separate predicates, same data weights"),
         ("hybrid_mp2", "me_mp2", "MP2 targets", "separate predicates, own weights"),
         ("hybrid_mp2", "theory_mp2", "MP2 targets", "the MP2 minimum alone")]
#: (arm, separate predicates with the same data weights as run, the targets alone, words): the panels of Figures 2 and 3.
TARGETS = [("hybrid", "me_w", "theory_offsets", "class offsets"), ("hybrid_mp2", "me_w_mp2", "theory_mp2", "MP2 targets")]
TARGETS_ALONE, IN_SYMMETRY = "targets alone, no fit", "separate predicates, held in symmetry"
#: The data sets as the figures name and order them, from little data to much.
DATA_NAME = {"parent": "parent alone", "natural": "single\nsubstitution", "full": "full set"}
RESAMPLES, SEED = 20000, 20261229


def interval(d, conf=0.95) -> tuple[float, float]:
    """The ``conf`` interval of the mean of ``d``: the wider, at each end, of the t
    interval and the seeded percentile bootstrap."""
    from scipy.stats import t
    d, n = np.asarray(d, float), len(d)
    boot = np.percentile(d[np.random.default_rng(SEED).integers(0, n, (RESAMPLES, n))].mean(axis=1), [50 * (1 - conf), 50 * (1 + conf)])
    half = t.ppf(0.5 * (1 + conf), n - 1) * d.std(ddof=1) / np.sqrt(n)
    return float(min(boot[0], d.mean() - half)), float(max(boot[1], d.mean() + half))


def paired(a, b) -> dict:
    """The paired comparison of errors ``a`` against ``b`` over the same molecules (D-499)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d, n = a - b, len(a)
    out = {"n": n, "better": int((d < 0).sum()), "mean": float(d.mean()) if n else float("nan")}
    if n < 3:
        return {**out, "low": float("nan"), "high": float("nan"), "ratio": float("nan"),
                "ratio_low": float("nan"), "ratio_high": float("nan"), "verdict": "too few molecules",
                "influential": None, "mean_without": float("nan"), "verdict_without": None}
    low, high = interval(d)
    lr = np.log(a / b)
    rlow, rhigh = np.exp(interval(lr))
    i = int(np.argmax(np.abs(d - d.mean())))
    rest = np.delete(d, i)
    low2, high2 = interval(rest)
    return {**out, "low": low, "high": high, "ratio": float(np.exp(lr.mean())),
            "ratio_low": float(rlow), "ratio_high": float(rhigh), "verdict": verdict(low, high),
            "influential": i, "mean_without": float(rest.mean()), "low_without": low2, "high_without": high2,
            "verdict_without": verdict(low2, high2)}


def verdict(low, high) -> str:
    if high < 0:
        return "more accurate"
    return "less accurate" if low > 0 else "not distinguishable"


def valid_rows(out_dir: Path):
    """({(level, key, arm): row}, {level: held-out molecules with every leg}, all rows)."""
    rows = pb.load_full_results(out_dir)
    by = {(r["level"], r["key"], r["arm"]): r for r in rows}
    return by, {lv: pb.complete_keys(by, lv, pb.HELD_OUT)[0] for lv in pb.LEVELS}, rows


def refits(folder: Path, runs: list) -> dict:
    """{(level, key, arm, data): its fits} for every run of ``runs``, from the *_controls.json that paper_controls.py
    fit writes beside them. Refuses when one is missing or is not of that run: the fits of the runs themselves (the
    predicates "as run") never stand in for it. Refits without the repeat of the fit as run (``free_baseline``) are
    interim: they are used, but paper_controls.load cannot check them, and a line says so."""
    import paper_controls as pc
    have = {(c["level"], c["key"], c["arm"], c["data"]): c for c in (json.loads(p.read_text()) for p in sorted(folder.glob("*_controls.json")))}
    need = {(r["level"], r["key"], r["arm"], r.get("data", "full")): r for r in runs}
    if missing := [" ".join(k) for k in need if k not in have]:
        raise SystemExit(f"{folder}: {len(missing)} of {len(need)} runs have no refit ({', '.join(missing[:3])}{', ...' if missing[3:] else ''}): "
                         "run 'paper_controls.py fit' on that folder first")
    for k, r in need.items():
        if have[k]["commit"] != r["provenance"]["commit"] or abs(have[k]["fits"]["hybrid_quadratic"]["0.1%"]["bond_rms_ma"] - r[r["arm"]]["bond_rms_ma"]) > pc.CHECK_MA:
            raise SystemExit(f"{folder}: the refit of {' '.join(k)} does not belong to the run beside it")
    if interim := sum(not c.get("free_baseline") for c in have.values()):
        print(f"{folder}: {interim} of {len(have)} refits are interim, without the repeat of the fit as run")
    else:
        pc.load(folder)
    return {k: have[k]["fits"] for k in need}


HEAD = ["| level | targets | against | n | better on | mean difference, mA | 95% interval | ratio of errors | "
        "95% interval | without the most influential molecule |",
        "|---|---|---|---:|---:|---:|---|---:|---|---|"]


def _paired_line(level, targets, against, p, keys) -> str:
    who = "-" if p["influential"] is None else (f"{p['mean_without']:+.2f}, {p['low_without']:+.2f} to {p['high_without']:+.2f} "
                                                f"(without {MOLECULE_NAME[keys[p['influential']]]})")
    return (f"| {LEVEL_NAME[level]} | {targets} | {against} | {p['n']} | {p['better']} | {p['mean']:+.3f} | "
            f"{p['low']:+.3f} to {p['high']:+.3f} | {p['ratio']:.2f} | {p['ratio_low']:.2f} to {p['ratio_high']:.2f} | "
            f"{who} |")


def paired_table(out_dir: Path) -> str:
    by, ok, rows = valid_rows(out_dir)
    commit = rows[0]["provenance"]["commit"] if rows else "-"
    lines = [f"commit {commit}. The hybrid against each baseline, bond RMS, held-out molecules with every leg "
             "(D-499: the main comparison is 'separate predicates, same data weights'). The intervals are not corrected "
             "for their number and carry no verdict: those are in paper_controls.py's table.", "", *HEAD]
    for level, keys in ok.items():
        for arm, base, targets, words in PAIRS if keys else ():
            a = [by[(level, k, arm)][arm]["bond_rms_ma"] for k in keys]
            b = [by[(level, k, arm)][base]["bond_rms_ma"] for k in keys]
            lines.append(_paired_line(level, targets, words, paired(a, b), keys))
    return "\n".join(lines)


def _figure(n, width=6.9, height=3.6, rows=1, **kw):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 8, "axes.edgecolor": GRID, "axes.linewidth": 0.8,
                         "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK,
                         "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
                         "axes.axisbelow": True})
    return plt.subplots(rows, n, figsize=(width, height), squeeze=False, layout="constrained", **kw)


def _mark(ax, x, y, who, **kw):
    colour, marker, label = STYLE[who]
    ring = {} if marker == "|" else {"markeredgecolor": "white", "markeredgewidth": 0.8}
    size = {"|": 8, "o": 6, "s": 5.5, "^": 6.5, "v": 6.5, "D": 5}[marker]
    ax.plot(x, y, marker, **{"color": colour, "markersize": size, "label": label, "linestyle": "none", **ring, **kw})


def _save(fig, dest: Path, name: str):
    import matplotlib.pyplot as plt
    dest.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest / f"{name}.pdf")
    fig.savefig(dest / f"{name}.png", dpi=200)
    plt.close(fig)


def _legend(fig, ncols: int):
    """One entry per name, over every panel."""
    first = {}
    for ax in fig.axes:
        for h, name in zip(*ax.get_legend_handles_labels()):
            first.setdefault(name, h)
    fig.legend(first.values(), first.keys(), loc="outside upper left", ncols=ncols, frameon=False, columnspacing=1.4, handletextpad=0.5)


def _log_ticks(axis):
    from matplotlib.ticker import FuncFormatter, NullFormatter
    axis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}" if v < 1e3 else f"{v:,.0f}"))
    axis.set_minor_formatter(NullFormatter())


#: The drawings of the test molecules, in the order of Sec. 3.6. Bonds: atom numbers of the reference with "-" single,
#: "=" double. View: atoms a, b, c and three angles in degrees: a to b points along the first (from the x axis), c lies
#: to the left of it, and the drawing is then tipped about the horizontal and turned about the vertical axis.
STRUCTURES = {
    "aziridine": ("0-1 0-2 1-2 0-3 1-4 1-5 2-6 2-7", (1, 2, 0), (0, -40, 0)),
    "cyclopropanone": ("0-1 0-2 1-2 0=3 1-4 1-5 2-6 2-7", (1, 2, 0), (0, -40, 0)),
    "furan": ("0-1 1=2 2-3 3=4 4-0 1-5 2-6 3-7 4-8", (2, 3, 0), (180, 0, 0)),
    "thiophene": ("0-1 1=2 2-3 3=4 4-0 1-5 2-6 3-7 4-8", (2, 3, 0), (180, 0, 0)),
    "oxazole": ("0-1 1=2 2-3 3=4 4-0 1-5 3-6 4-7", (2, 3, 0), (180, 0, 0)),
    "thiazole": ("0-1 1=2 2-3 3=4 4-0 1-5 3-6 4-7", (2, 3, 0), (180, 0, 0)),
    "triazole_124": ("0-1 1=2 2-3 3=4 4-0 0-5 2-6 4-7", (2, 3, 0), (180, 0, 0)),
    "maleic_anhydride": ("0=1 1-2 2-3 3-4 4-0 4=5 2=6 0-7 1-8", (0, 1, 3), (180, 0, 0)),
    "benzene": ("0=1 1-2 2=3 3-4 4=5 5-0 0-6 1-7 2-8 3-9 4-10 5-11", (3, 0, 1), (90, 0, 0)),
    "pyridine": ("0=1 1-2 2=3 3-4 4=5 5-0 1-6 2-7 3-8 4-9 5-10", (3, 0, 1), (270, 0, 0)),
    "pyrimidine": ("0=1 1-2 2=3 3-4 4=5 5-0 1-6 3-7 4-8 5-9", (4, 1, 0), (270, 0, 0)),
    "formaldehyde": ("0=1 0-2 0-3", (0, 1, 2), (90, 0, 0)),
    "thioformaldehyde": ("0=1 0-2 0-3", (0, 1, 2), (90, 0, 0)),
    "ketene": ("0=1 0=2 1-3 1-4", (1, 2, 3), (0, 0, 0)),
    "formic_acid": ("0=1 0-2 0-3 2-4", (0, 1, 3), (90, 0, 0)),
    "acrolein": ("0-1 1=2 0=3 0-4 1-5 2-6 2-7", (3, 2, 4), (0, 0, 0)),
    "sulfur_dioxide": ("0=1 0=2", (1, 2, 0), (0, 0, 0)),
    "hydrazoic_acid": ("0=1 1=2 0-3", (0, 2, 3), (0, 0, 0)),
    "dimethyl_ether": ("0-1 0-2 1-3 1-4 1-5 2-6 2-7 2-8", (1, 2, 0), (0, 0, 30))}
#: Formal charges of the drawn structures; every other atom is neutral.
CHARGES = {"hydrazoic_acid": {1: 1, 2: -1}}


def bond_orders(key: str) -> dict:
    """{(atom, atom): order} of a test molecule as drawn."""
    return {tuple(map(int, b.split(s))): n for b in STRUCTURES[key][0].split() for s, n in (("-", 1), ("=", 2)) if s in b}


def drawn(key: str, coords) -> np.ndarray:
    """(x, y, height) of every atom, in angstrom: x and y are the drawing's, and the height above the plane of the
    view's three atoms (positive on the reader's side) is taken before the molecule is tipped and turned."""
    from scipy.spatial.transform import Rotation
    _, (a, b, c), angles = STRUCTURES[key]
    along = coords[b] - coords[a]
    normal = np.cross(along, coords[c] - coords[a])
    axes = np.array([along, np.cross(normal, along), normal])
    flat = (coords - coords[a]) @ (axes / np.linalg.norm(axes, axis=1)[:, None]).T
    xy = Rotation.from_euler("zxy", angles, degrees=True).apply(flat)[:, :2]
    return np.column_stack([xy - (xy.min(axis=0) + xy.max(axis=0)) / 2, flat[:, 2]])


def _bond(ax, p, q, order, cut, colour, inner=None, depth=0.0):
    """One bond from ``p`` to ``q``, cut short by ``cut`` at either end to leave room for a letter. A double bond has its
    second line on the side of the point ``inner``, or both lines beside the axis without one. A bond that leaves
    the plane towards the reader (``depth`` in angstrom) is a wedge, one that goes away is hashed."""
    d = (q - p) / np.linalg.norm(q - p)
    side, p, q = np.array([-d[1], d[0]]), p + cut[0] * d, q - cut[1] * d
    line = lambda a, b, width=0.9: ax.plot(*np.array([a, b]).T, color=colour, linewidth=width, solid_capstyle="round", zorder=2 if colour == INK else 1)  # noqa: E731
    if depth > 0.3:
        ax.fill(*np.array([p, q + 0.13 * side, q - 0.13 * side]).T, color=colour, linewidth=0)
    elif depth < -0.3:
        for s in np.linspace(0.1, 1, 6):
            line(p + s * (q - p) + 0.13 * s * side, p + s * (q - p) - 0.13 * s * side, 0.7)
    elif order == 2 and inner is not None:
        line(p, q)
        shift = 0.2 * np.sign((inner - p) @ side) * side
        line(p + 0.16 * d + shift, q - 0.16 * d + shift)
    else:
        for s in {1: (0,), 2: (-0.09, 0.09)}[order]:
            line(p + s * side, q + s * side)


def fig_molecules(dest: Path, mols: dict | None = None):
    """fig_molecules: the test molecules, drawn from their reference structures to one scale (data units are angstrom)."""
    if mols is None:
        import paper_controls as pc
        mols = pc.molecules()
    columns, wide, light = 7, 5.1, "#8a8a8a"
    shapes = {k: drawn(k, pb.reference_coords(mols[k])) for k in STRUCTURES}
    rows = [list(shapes)[i:i + columns] for i in range(0, len(shapes), columns)]
    halves = [max(shapes[k][:, 1].max() for k in row) for row in rows]
    tall = [2 * h + 2.0 for h in halves]
    fig, axes = _figure(1, height=6.9 * sum(tall) / (columns * wide))
    ax = axes[0][0]
    for r, row in enumerate(rows):
        for c, k in enumerate(row):
            middle = np.array([(c + 0.5) * wide, -sum(tall[:r]) - halves[r] - 0.4])
            elems, orders, charges, xy = mols[k].elems, bond_orders(k), CHARGES.get(k, {}), shapes[k][:, :2] + middle
            # Carbon has no letter, but for one between two double bonds in line, which would be lost in them.
            letter = [e != "C" or sum(n == 2 for b, n in orders.items() if i in b) == 2 for i, e in enumerate(elems)]
            cut = [(0.26 if e == "H" else 0.33) if shown else 0.0 for e, shown in zip(elems, letter)]
            for (i, j), order in orders.items():
                beyond = [[xy[n] for b in orders if m in b for n in b if n not in (i, j) and elems[n] != "H"] for m in (i, j)]
                _bond(ax, xy[i], xy[j], order, (cut[i], cut[j]), light if elems[j] == "H" else INK,
                      np.mean(sum(beyond, []), axis=0) if all(beyond) else None, shapes[k][j, 2] - shapes[k][i, 2] if elems[j] == "H" else 0.0)
            for i, e in enumerate(elems):
                if letter[i]:
                    ax.text(*xy[i], e, color=light if e == "H" else INK, fontsize=6.5 if e == "H" else 8, ha="center", va="center_baseline")
                if i in charges:
                    ax.text(*xy[i] + (0.4, 0.42), {1: "+", -1: "\N{MINUS SIGN}"}[charges[i]], fontsize=6.5, ha="center", va="center")
            ax.text(middle[0], middle[1] - halves[r] - 0.95, MOLECULE_NAME[k], ha="center", va="center", fontsize=7.5)
    x, y = (columns - 0.5) * wide, -sum(tall) + tall[-1] / 2
    ax.plot([x - 0.5, x + 0.5], [y, y], color=INK, linewidth=0.9)
    ax.text(x, y - 0.55, "1 Å", ha="center", va="center", fontsize=7.5)
    ax.set(xlim=(0, columns * wide), ylim=(-sum(tall), 0), aspect="equal")
    ax.axis("off")
    _save(fig, dest, "fig_molecules")


def fig_errors(by, ok, dest: Path, out_dir: Path):
    """The bond error of each held-out molecule with the full data and the weights of Eq. (7): separate predicates held
    in symmetry (squares; the refits beside the runs) and the hybrid on the same targets. One scale in every panel, and one order of the molecules: the hybrid's error less that of
    separate predicates in the first panel. A fit that is not valid leaves its molecule out of that panel only."""
    panels = [(lv, arm, base, words) for arm, base, _, words in TARGETS for lv in pb.LEVELS if ok[lv]]
    runs = [{k: r for k in pb.HELD_OUT if (r := by.get((lv, k, arm))) and not any(pb.leg_status(r, leg) for leg in (base, arm))}
            for lv, arm, base, _ in panels]
    fits = refits(out_dir, [r for rs in runs for r in rs.values()])
    pair = [{k: (fits[lv, k, arm, "full"]["same_weights"]["0.1%"]["bond_rms_ma"], r[arm]["bond_rms_ma"]) for k, r in rs.items()}
            for (lv, arm, _, _), rs in zip(panels, runs)]
    keys = sorted((k for k in pb.HELD_OUT if any(k in p for p in pair)),
                  key=lambda k: pair[0][k][1] - pair[0][k][0] if k in pair[0] else np.inf)
    ends = [np.ceil(max(map(max, p.values())) + 0.3) for p in pair]
    fig, axes = _figure(len(panels), height=0.19 * len(keys) + 1.15, sharey=True, width_ratios=[e + 0.4 for e in ends])
    for ax, (lv, arm, _, words), p, end in zip(axes[0], panels, pair, ends):
        at = [i for i, k in enumerate(keys) if k in p]
        a, b = np.array([p[keys[i]] for i in at]).T
        ax.hlines(at, a, b, color="#b5b5b5", linewidth=1.4, zorder=1)
        _mark(ax, a, at, "me_w", clip_on=False, zorder=2, markersize=7, label=IN_SYMMETRY)           # larger, so that it shows behind an equal value
        _mark(ax, b, at, arm, clip_on=False, zorder=3, markersize=5.5 if arm == "hybrid" else 6)
        for i in set(range(len(keys))) - set(at):
            ax.text(end / 2, i, "left out", color=MUTED, ha="center", va="center", fontsize=7, bbox={"facecolor": "white", "linewidth": 0, "pad": 1.5})
        ax.set(xlim=(-0.4, end), xticks=np.arange(0, end + 0.1, 2))
        ax.set_xticks(np.arange(0, end), minor=True)
        ax.set_title(f"{words},\n{LEVEL_NAME[lv]}", loc="left", fontsize=8)
        ax.grid(axis="both", which="both", color=GRID, linewidth=0.6)
        ax.tick_params(which="both", length=0)
    axes[0][0].set_yticks(range(len(keys)), [MOLECULE_NAME[k] for k in keys])
    axes[0][0].set_ylim(len(keys) - 0.4, -0.6)
    fig.supxlabel("bond error, mÅ", fontsize=8)
    _legend(fig, 3)
    _save(fig, dest, "fig_errors")


def fig_cost(by, ok, dest: Path, ccsdt=(), hessian_dir: Path | None = None):
    """Bond error against CPU seconds from nothing to the answer. Hollow marks are the improved bond
    lengths without a fit: class offsets cost nothing beyond the theory minimum, MP2 its own search.
    Separate predicates need the theory minimum, the corrections and a least-squares fit; every fit of the
    constants also needs the electronic term. The predicates are drawn
    if every molecule's Hessian was timed (paper_controls.py hessians)."""
    import paper_controls as pc
    levels = [lv for lv in pb.LEVELS if ok[lv]]
    fig, axes = _figure(len(levels), height=3.4, sharey=True, sharex=True)
    for ax, lv in zip(axes[0], levels):
        start = {k: by[(lv, k, "theory")]["theory_seconds"]["cpu"] for k in ok[lv]}
        extra = {k: pb.electronic_cost(by, lv, k) for k in ok[lv]}
        if bad := [k for k, v in extra.items() if not np.isfinite(v)]:
            raise SystemExit(f"{lv}: no time of the electronic term for {', '.join(bad)}: paper_electronic_g.py run and add")
        _mark(ax, list(start.values()), [by[(lv, k, "theory")]["theory"]["bond_rms_ma"] for k in ok[lv]], "theory")
        for arm in ("hybrid", "hybrid_mp2"):
            rs = [by[(lv, k, arm)] for k in ok[lv]]
            _mark(ax, [start[r["key"]] + extra[r["key"]] + r["fit_seconds"]["cpu"] for r in rs], [r[arm]["bond_rms_ma"] for r in rs], arm)
            bare = "theory_offsets" if arm == "hybrid" else "theory_mp2"
            _mark(ax, [start[r["key"]] + (0.0 if arm == "hybrid" else r["theory_mp2"]["seconds"]["cpu"]) for r in rs],
                  [r[bare]["bond_rms_ma"] for r in rs], arm, markerfacecolor="white", markeredgecolor=STYLE[arm][0], markeredgewidth=1.2,
                  label="class offsets, no fit" if arm == "hybrid" else "MP2, no fit")
        timed = {k: dest_h for k in ok[lv] if (dest_h := (hessian_dir or Path()) / f"{lv}_{k}_theory_hessian.npz").exists()}
        if hessian_dir and len(timed) == len(ok[lv]):
            rs = [by[(lv, k, "hybrid")] for k in ok[lv]]
            _mark(ax, [start[r["key"]] + extra[r["key"]] + pc.corrections_seconds(timed[r["key"]]) + r["me_seconds"]["me_w"]["cpu"] for r in rs],
                  [r["me_w"]["bond_rms_ma"] for r in rs], "me_w")
        cc = [c for c in ccsdt if c["key"] in pb.HELD_OUT and c["ccsdt"].get("converged")]
        if cc:
            _mark(ax, [c["total_seconds"]["cpu"] for c in cc], [c["ccsdt"]["bond_rms_ma"] for c in cc], "ccsdt")
        ax.set_xscale("log")
        ax.set_yscale("log")
        _log_ticks(ax.yaxis)
        _log_ticks(ax.xaxis)
        ax.set_title(LEVEL_NAME[lv], loc="left", fontsize=9)
        ax.set_xlabel("CPU seconds, one thread (log scale)")
        ax.grid(color=GRID, linewidth=0.6)
        ax.tick_params(length=0)
    axes[0][0].set_ylabel("bond error, mÅ (log scale)")
    _legend(fig, 4)
    _save(fig, dest, "fig_cost")


def named_z(run: dict, arm="hybrid") -> dict:
    """{bond name: (|error| / reported width, one of its atom pairs)}, the rms over a name's equal bonds."""
    seen = {}
    for b in run[arm].get("per_bond") or []:
        if b.get("sd_ma"):
            seen.setdefault(b["bond"], []).append((abs(b["err_ma"]) / b["sd_ma"], b["pair"]))
    return {n: (float(np.sqrt(np.mean([z ** 2 for z, _ in v]))), v[0][1]) for n, v in seen.items()}


def bond_z(by, keys, level, arm="hybrid"):
    """|error| / reported width of every named bond (once per class of equal bonds)."""
    return np.sort([z for k in keys for z, _ in named_z(by[(level, k, arm)], arm).values()])


def fig_widths(by, ok, dest: Path):
    """The share of bonds within z widths, against a normal error's."""
    from math import erf
    levels = [lv for lv in pb.LEVELS if ok[lv]]
    fig, axes = _figure(1, width=3.4, height=2.9)
    ax, x = axes[0][0], np.linspace(0, 3.5, 200)
    ax.plot(x, [erf(v / np.sqrt(2)) for v in x], color=MUTED, linewidth=1.2, dashes=(5, 3),
            label="widths exactly right")
    # Both curves are the hybrid's, so both are its blue, light and dark.
    for lv, colour, dash in zip(levels, ("#257de0", "#0f3d78"), ("-", (0, (6, 1.5)))):
        z = bond_z(by, ok[lv], lv)
        if len(z):
            ax.step([0, *z, 3.5], [0, *(np.arange(1, len(z) + 1) / len(z)), 1.0], where="post", color=colour,
                    linewidth=1.8, linestyle=dash, label=f"{LEVEL_NAME[lv]}, {len(z)} bonds")
    ax.set_xlim(0, 3.5)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("|error| / reported width")
    ax.set_ylabel("share of bonds within")
    ax.grid(color=GRID, linewidth=0.6)
    ax.tick_params(length=0)
    ax.legend(loc="lower right", frameon=False, fontsize=7.5)
    _save(fig, dest, "fig_widths")


def si_tables(by, rows, dest: Path):
    """si_molecules.csv and si_bonds.csv: everything the means are made of."""
    group = {k: g for g, ks in pb.GROUPS.items() for k in ks}
    dest.mkdir(parents=True, exist_ok=True)
    keys = [k for ks in pb.GROUPS.values() for k in ks if any(r["key"] == k for r in rows)]
    with open(dest / "si_molecules.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["level", "group", "molecule", "constants", "scored against", "counted", "why not",
                    *[f"{n}: bond RMS (mA)" for _, _, n in pb.LEGS],
                    *[f"{n}: angle RMS (deg)" for _, _, n in pb.LEGS], "hybrid z rms", "hybrid (MP2) z rms"])
        for lv in pb.LEVELS:
            for k in keys:
                if not any((lv, k, a) in by for a in pb.ARMS):
                    continue
                ok, dropped = pb.complete_keys(by, lv, [k])
                row = by.get((lv, k, "hybrid")) or by.get((lv, k, "hybrid_mp2")) or by.get((lv, k, "theory"))
                cell = lambda leg, arm, f: _num(((by.get((lv, k, arm)) or {}).get(leg) or {}).get(f))  # noqa: E731
                w.writerow([LEVEL_NAME[lv], group.get(k, "other"), k, row.get("me_n_constants", ""), row["reference"],
                            "yes" if ok else "no", "; ".join(f"{a}: {b}" for a, b in dropped.get(k, [])),
                            *[cell(leg, arm, "bond_rms_ma") for leg, arm, _ in pb.LEGS],
                            *[cell(leg, arm, "angle_rms_deg") for leg, arm, _ in pb.LEGS],
                            cell("hybrid", "hybrid", "rms_z"), cell("hybrid_mp2", "hybrid_mp2", "rms_z")])
    with open(dest / "si_bonds.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["level", "molecule", "bond", *[f"{n}: error (mA)" for _, _, n in pb.LEGS],
                    "hybrid width (mA)", "hybrid (MP2) width (mA)"])
        for lv in pb.LEVELS:
            for k in keys:
                have = {(leg, arm): ((by.get((lv, k, arm)) or {}).get(leg) or {}).get("bond_err_ma") or {}
                        for leg, arm, _ in pb.LEGS}
                sd = {}
                for arm in ("hybrid", "hybrid_mp2"):
                    for b in ((by.get((lv, k, arm)) or {}).get(arm) or {}).get("per_bond") or []:
                        sd.setdefault((arm, b["bond"]), []).append(b["sd_ma"])
                for bond in dict.fromkeys(b for e in have.values() for b in e):
                    w.writerow([LEVEL_NAME[lv], k, bond, *[_num(have[(leg, arm)].get(bond)) for leg, arm, _ in pb.LEGS],
                                *[_num(np.mean(sd[(a, bond)]) if (a, bond) in sd else None)
                                  for a in ("hybrid", "hybrid_mp2")]])


def _num(v):
    return "" if v is None or not np.isfinite(v) else f"{float(v):.3f}"


def partial_rows(partial_dir: Path):
    """({(level, key, arm, data): row}, {level: (data sets, molecules valid in all of them)}); the
    rule of paper_benchmark.partial_table, so the figure and that table count the same molecules."""
    rows = pb.load_results(partial_dir)
    if any(r["arm"] in pb.BOWL_OF for r in rows):
        raise SystemExit("ablation runs do not belong in the thin-data folder")
    by = {(r["level"], r["key"], r["arm"], "full" if r["arm"] == "theory" else r.get("data", "full")): r for r in rows}
    out = {}
    for lv in pb.LEVELS:
        sets = [d for d in pb.DATA_SETS if any(k[0] == lv and k[2] != "theory" and k[3] == d for k in by)]
        ok = [key for key in pb.HELD_OUT if sets and not any(
            pb.leg_status(by.get((lv, key, arm, "full" if arm == "theory" else d)), leg)
            for d in sets for leg, arm, _ in pb.PARTIAL_LEGS)]
        out[lv] = (sets, ok)
    return by, out


def partial_text(partial_dir: Path) -> str:
    """The paired table of the sparse data sets as run, with the weights of Eq. (7)."""
    by, valid = partial_rows(partial_dir)
    commit = next(iter(by.values()))["provenance"]["commit"] if by else "-"
    lines = [f"commit {commit}. Scarce data: the hybrid against each baseline (rule D-499).", "",
             HEAD[0].replace("| level |", "| level | data |"), HEAD[1] + "---|"]
    levels = [lv for lv in pb.LEVELS if valid[lv][1]]
    for lv in levels:
        sets, ok = valid[lv]
        for d in sets:
            for arm, targets, base, words in pb.PARTIAL_PAIRS:
                a = [by[(lv, k, arm, d)][arm]["bond_rms_ma"] for k in ok]
                b = [by[(lv, k, arm, d)][base]["bond_rms_ma"] for k in ok]
                line = _paired_line(lv, targets, words, paired(a, b), ok)
                lines.append(line.replace(f"| {LEVEL_NAME[lv]} |", f"| {LEVEL_NAME[lv]} | {d} |", 1))
    return "\n".join(lines)


def scarce_errors(controls: list, runs: list, weights: str) -> dict:
    """{method: (bond RMS of every molecule, the same over its bonds to hydrogen)} for one level and data
    set, class offsets. With Eq. (7) the hybrid's and the predicates' numbers are the runs' own."""
    own, out = weights == "0.1%", {}
    for who, fit in (("theory", None), ("me_w", "same_weights"), ("class_widths", "class_widths"), ("hybrid", "hybrid_quadratic")):
        if fit is None:
            legs = [r["theory_offsets"] for r in runs]
        elif own and who != "class_widths":
            legs = [r[who] for r in runs]
        else:
            legs = [c["fits"][fit][weights] for c in controls]
        out[who] = tuple(np.array([np.sqrt(np.mean([v ** 2 for b, v in x["bond_err_ma"].items() if all_ or b in r["xh_bonds"]] or [np.nan]))
                                   for x, r in zip(legs, runs)]) for all_ in (True, False))
    return out


def _against_data(ax, sets: list, mean: dict, title: str, **predicates):
    """Mean errors {STYLE name: one value per data set}; those of the targets alone ("theory") are the dashed line.
    ``predicates`` go to the marks of separate predicates."""
    for who, v in mean.items():
        if who == "theory":
            ax.plot(range(len(sets)), v, color=MUTED, linewidth=1.2, dashes=(5, 3), label=TARGETS_ALONE)
        else:
            ax.plot(range(len(sets)), v, color=STYLE[who][0], linewidth=1.8, zorder=2)
            _mark(ax, range(len(sets)), v, who, zorder=3, **(predicates if who == "me_w" else {}))
    ax.set_xticks(range(len(sets)), [DATA_NAME[d] for d in sets])
    ax.set_xlim(-0.3, len(sets) - 0.7)
    ax.set_title(title, loc="left", fontsize=8.5)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.tick_params(length=0)
    if ax.get_subplotspec().is_first_col():
        ax.set_ylabel("mean bond error, mÅ")


def scarce(full_dir: Path, partial_dir: Path, dest: Path) -> str:
    """fig_scarce: mean bond error as isotopologues are taken away, shared-error weights above and
    Eq. (7) below; returns its table, bonds to hydrogen apart. One set of molecules per level."""
    import paper_controls as pc
    got, use = pc.load(full_dir), {k: v for k, v in pc.compared(full_dir).items() if k[1] == "full"}
    late, late_use = pc.load(partial_dir), {k: v for k, v in pc.compared(partial_dir).items() if k[1] != "full"}
    got, use = {**late, **got}, {**use, **late_use}
    commits = {c["commit"] for c, _ in got.values()}
    if len(commits) != 1:
        raise SystemExit(f"runs of {len(commits)} commits: {', '.join(sorted(commits))}")
    sets = {lv: [d for d in DATA_NAME if use.get((lv, d))] for lv in pb.LEVELS}
    keys = {lv: [k for k in pb.HELD_OUT if ds and all(k in use[lv, d] for d in ds)] for lv, ds in sets.items()}
    levels = [lv for lv in pb.LEVELS if keys[lv] and len(sets[lv]) > 1]
    if not levels:
        return "no level has both full and sparse data"
    names = {"theory": TARGETS_ALONE, **{w: STYLE[w][2] for w in ("me_w", "class_widths", "hybrid")}}
    lines = [f"commit {commits.pop()}. Mean bond RMS, mA (class offsets); in brackets, over bonds to hydrogen only.", "",
             "| level | weights | data | n | " + " | ".join(names.values()) + " |", "|---|---|---|---:|" + "---:|" * len(names)]
    fig, axes = _figure(len(levels), height=5.2, rows=2, sharey="col", sharex=True)
    for col, lv in enumerate(levels):
        for row, (w, words) in enumerate((("shared", "shared-error weights"), ("0.1%", "weights of Eq. (7)"))):
            ax, mean = axes[row][col], {who: [] for who in names}
            for d in sets[lv]:
                e = scarce_errors(*map(list, zip(*(got[lv, k, "hybrid", d] for k in keys[lv]))), w)
                for who, (every, _) in e.items():
                    mean[who].append(every.mean())
                lines.append(f"| {LEVEL_NAME[lv]} | {words} | {DATA_NAME[d].replace(chr(10), ' ')} | {len(keys[lv])} | "
                             + " | ".join(f"{e[who][0].mean():.3f} ({np.nanmean(e[who][1]):.3f})" for who in names) + " |")
            _against_data(ax, sets[lv], mean, f"{LEVEL_NAME[lv]}, {len(keys[lv])} molecules, {words}")
        axes[0][col].set_ylim(bottom=0)
    _legend(fig, 2)
    _save(fig, dest, "fig_scarce")
    return "\n".join(lines)


def fig_sparse_sets(full_dir: Path, partial_dir: Path, dest: Path, level: str = "hf") -> str:
    """fig_sparse_sets (for B3LYP fig_sparse_sets_b3lyp): mean bond error against the data set at one level, a column for
    each data weighting, over the same molecules at every point; returns its table. Separate predicates are the refits
    held in symmetry; the hybrid is the run's own with Eq. (7) and its refit with shared-error weights. Refuses until
    every run has its file: theory and both fits of every held-out molecule with the full data, and of all but benzene
    (whose source prints one constant where the program needs three) with each sparse set."""
    full, full_ok, _ = valid_rows(full_dir)
    thin, thin_ok = partial_rows(partial_dir)
    commits = {r["provenance"]["commit"] for r in [*full.values(), *thin.values()]}
    if len(commits) != 1:
        raise SystemExit(f"runs of {len(commits)} commits: {', '.join(sorted(commits))}")
    have = [(level, k, arm) in full for k in pb.HELD_OUT for arm in ("theory", "hybrid", "hybrid_mp2")]
    have += [(level, k, *run) in thin for k in pb.HELD_OUT if k != "benzene"
             for run in (("theory", "full"), *((arm, d) for arm, *_ in TARGETS for d in ("parent", "natural")))]
    if not all(have):
        raise SystemExit(f"{LEVEL_NAME[level]}: {have.count(False)} of the {len(have)} runs the figure needs have no result file yet")
    keys = [k for k in full_ok[level] if k in thin_ok[level][1]]
    runs = {(arm, d): [full[level, k, arm] if d == "full" else thin[level, k, arm, d] for k in keys] for arm, *_ in TARGETS for d in DATA_NAME}
    fits = {k: f for folder, whole in ((full_dir, True), (partial_dir, False))
            for k, f in refits(folder, [r for (_, d), rs in runs.items() if (d == "full") == whole for r in rs]).items()}
    lines = [f"commit {commits.pop()}. {LEVEL_NAME[level]}, mean bond RMS over the same {len(keys)} molecules, mA. Separate predicates held in symmetry. "
             "The intervals are not corrected for their number.", "",
             "| targets | weights | data | targets alone | separate predicates | hybrid fit | hybrid less separate predicates (95%) | hybrid closer on |",
             "|---|---|---|---:|---:|---:|---|---:|"]
    fig, axes = _figure(2, height=4.8, rows=2, sharey=True, sharex=True)
    for row, (arm, _, alone, words) in enumerate(TARGETS):
        for col, (w, weights) in enumerate((("0.1%", "weights of Eq. (7)"), ("shared", "shared-error weights"))):
            mean = {"theory": [], "me_w": [], arm: []}
            for d in DATA_NAME:
                own = [fits[level, k, arm, d] for k in keys]
                bare = "targets_mp2" if arm == "hybrid_mp2" and d != "full" else alone       # a sparse run keeps the targets, not their search
                e = [np.array([x["bond_rms_ma"] for x in legs]) for legs in (
                    [r[bare] for r in runs[arm, d]], [f["same_weights"][w] for f in own],
                    [r[arm] for r in runs[arm, d]] if w == "0.1%" else [f["hybrid_quadratic"][w] for f in own])]
                for who, v in zip(mean, e):
                    mean[who].append(v.mean())
                p = paired(e[2], e[1])
                lines.append(f"| {words} | {weights} | {DATA_NAME[d].replace(chr(10), ' ')} | " + " | ".join(f"{v.mean():.3f}" for v in e)
                             + f" | {p['mean']:+.2f} ({p['low']:+.2f} to {p['high']:+.2f}) | {p['better']} |")
            _against_data(axes[row][col], list(DATA_NAME), mean, f"{LEVEL_NAME[level]}, {words}, {weights}", label=IN_SYMMETRY, markersize=7)
    axes[0][0].set_ylim(bottom=0)
    _legend(fig, 2)
    _save(fig, dest, "fig_sparse_sets" + _suffix(level))
    return "\n".join(lines)


def _suffix(level: str) -> str:
    return "" if level == "hf" else f"_{level}"


def fig_method(dest: Path) -> dict:
    """fig_method: a drawing of the method on a made-up molecule with one bond and one angle.
    The curves and answers are computed, not sketched, but the numbers are invented."""
    fig, axes = _figure(2, height=3.1)
    a, b = axes[0]
    # (a) a Morse bond E(r) and E'(r) = E - tau r, with tau set to put the minimum at the target.
    depth, k, r0, target = 1.0, 2.0, 0.0, -0.16
    energy = lambda r: depth * (1 - np.exp(-k * (r - r0))) ** 2  # noqa: E731
    tau = 2 * depth * k * (1 - np.exp(-k * (target - r0))) * np.exp(-k * (target - r0))
    r = np.linspace(-0.42, 0.42, 400)
    shifted = energy(r) - tau * r
    shifted -= shifted.min()
    a.plot(r, energy(r), color=STYLE["theory"][0], linewidth=1.8, dashes=(5, 3))
    a.plot(r, shifted, color=STYLE["hybrid"][0], linewidth=2)
    for x, c in ((r0, STYLE["theory"][0]), (target, STYLE["hybrid"][0])):
        a.plot([x, x], [-0.075, 0], color=c, linewidth=1.2)
    a.annotate("", (target, -0.05), (r0, -0.05), arrowprops={"arrowstyle": "->", "color": INK, "linewidth": 1})
    a.text(target - 0.015, -0.05, "target length", ha="right", va="center", color=INK)
    a.text(r0 + 0.015, -0.05, "theory's minimum", ha="left", va="center", color=INK)
    a.text(0.42, energy(0.42) - 0.03, "E", ha="right", va="top", color=INK)
    at = float(r[np.nonzero(shifted > 0.6)[0][-1] if shifted[-1] < 0.6 else np.nonzero((r > target) & (shifted > 0.6))[0][0]])
    a.text(at + 0.03, 0.6, "E′ = E − τr", ha="left", va="center", color=INK)
    a.set(xlabel="bond length", ylabel="energy", ylim=(-0.1, 0.85), xlim=(-0.44, 0.44))
    a.set_title("(a) Moving the minimum of the surface", loc="left", fontsize=9)
    # (b) the two priors at 1 and 2 sd, a band of structures the constants allow, and the two answers.
    sd, rho = np.array([1.0, 1.0]), -0.4        # about the strongest bond-angle correlation in the test molecules (paper_controls.py correlations)
    full = np.outer(sd, sd) * np.array([[1, rho], [rho, 1]])
    diagonal = np.diag(sd ** 2)
    n, c, width = np.array([1.0, 0.45]) / np.hypot(1.0, 0.45), 1.15, 0.12
    answer = {}
    for who, C in (("me_w", diagonal), ("hybrid", full)):
        w, v = np.linalg.eigh(C)
        s = np.linspace(0, 2 * np.pi, 200)
        for m, alpha in ((1, 1.0), (2, 0.45)):
            e = (v * np.sqrt(w)) @ np.array([np.cos(s), np.sin(s)]) * m
            b.plot(*e, color=STYLE[who][0], linewidth=1.6, alpha=alpha)
        P = np.linalg.inv(C) + np.outer(n, n) / width ** 2
        answer[who] = np.linalg.solve(P, n * c / width ** 2)
    line = np.array([-2.7, 2.8])
    mid, d = (c / n[0] - line * n[1] / n[0]), width / n[0]
    b.fill_betweenx(line, mid - d, mid + d, color="#d9d9d9", linewidth=0, zorder=0)
    b.plot(0, 0, "+", color=INK, markersize=8)
    for who in answer:
        _mark(b, *[[v] for v in answer[who]], who, zorder=5)
    line_to = {"arrowstyle": "-", "color": MUTED, "linewidth": 0.7}
    b.annotate("allowed by\nthe constants", (mid[1], 2.4), (2.75, 2.4), va="center", color=INK, arrowprops=line_to)
    b.annotate("separate predicates:\nwidths without\ncorrelation", answer["me_w"], (2.75, 0.9), va="center", color=INK, arrowprops=line_to)
    b.annotate("inverse Hessian:\nthe same widths\nwith correlation", answer["hybrid"], (2.75, -0.9), va="center", color=INK,
               arrowprops=line_to)
    b.set(xlabel="bond length", ylabel="angle", xlim=(-2.4, 5.0), ylim=(-2.7, 2.8))
    b.set_title("(b) Two priors, the same constants", loc="left", fontsize=9)
    for ax in (a, b):
        ax.set_xticks([])
        ax.set_yticks([])
    _save(fig, dest, "fig_method")
    return {"minimum": float(r[np.argmin(shifted)]), "target": target, "answers": answer, "normal": n, "offset": c}


def main(argv) -> None:
    if len(argv) == 4 and argv[1] == "all":
        out, dest = Path(argv[2]), Path(argv[3])
        by, ok, rows = valid_rows(out)
        si_tables(by, rows, dest)
        if any(ok.values()):
            fig_errors(by, ok, dest, out)
            fig_cost(by, ok, dest, pb.load_ccsdt(out, rows[0]["provenance"]["commit"]), out)
            fig_widths(by, ok, dest)
        text = paired_table(out)
        (dest / "paired.txt").write_text(text + "\n")
        print(text)
    elif len(argv) == 4 and argv[1] == "errors":
        fig_errors(*valid_rows(Path(argv[2]))[:2], Path(argv[3]), Path(argv[2]))
    elif len(argv) == 3 and argv[1] in ("method", "molecules"):
        {"method": fig_method, "molecules": fig_molecules}[argv[1]](Path(argv[2]))
    elif len(argv) == 3 and argv[1] == "paired":
        print(paired_table(Path(argv[2])))
    elif len(argv) == 4 and argv[1] == "partial":
        text = partial_text(Path(argv[2]))
        (Path(argv[3]) / "paired_scarce.txt").write_text(text + "\n")
        print(text)
    elif len(argv) == 5 and argv[1] == "scarce":
        text = scarce(*map(Path, argv[2:5]))
        (Path(argv[4]) / "scarce.txt").write_text(text + "\n")
        print(text)
    elif argv[1:2] == ["sparse"] and (len(argv) == 5 or len(argv) == 6 and argv[5] in pb.LEVELS):
        text = fig_sparse_sets(*map(Path, argv[2:5]), *argv[5:])
        (Path(argv[4]) / f"sparse{_suffix((argv[5:] or ['hf'])[0])}.txt").write_text(text + "\n")
        print(text)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(list(sys.argv))
