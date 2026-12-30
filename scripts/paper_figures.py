"""The paper's figures, paired comparisons and per-molecule tables (T-238).

Reads finished results only (scripts/paper_benchmark.py's JSON files, one
commit, clean tree) and runs no quantum chemistry:

    python -I scripts/paper_figures.py all     <out_dir> <dest_dir>      every full-data item below
    python -I scripts/paper_figures.py paired  <out_dir>                 the main comparison (D-499)
    python -I scripts/paper_figures.py partial <partial_dir> <dest_dir>  the comparison on reduced data, as run
    python -I scripts/paper_figures.py scarce  <out_dir> <partial_dir> <dest_dir>  the reduced-data figure and its table
                                                                         (after paper_controls.py fit on both folders)
    python -I scripts/paper_figures.py method  <dest_dir>                the drawing of the method (no results in it)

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


def _log_ticks(axis):
    from matplotlib.ticker import FuncFormatter, NullFormatter
    axis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}" if v < 1e3 else f"{v:,.0f}"))
    axis.set_minor_formatter(NullFormatter())


def fig_errors(by, ok, dest: Path):
    """Each held-out molecule's bond error: theory, separate predicates, the hybrid."""
    levels = [lv for lv in pb.LEVELS if ok[lv]]
    keys = [k for k in pb.HELD_OUT if any(k in ok[lv] for lv in levels)]
    fig, axes = _figure(len(levels), height=0.24 * len(keys) + 1.1, sharey=True, sharex=True)
    for ax, lv in zip(axes[0], levels):
        for i, k in enumerate(keys):
            if k not in ok[lv]:
                ax.text(0.5, i, "left out (see text)", transform=ax.get_yaxis_transform(), color=MUTED, ha="center",
                        va="center", fontsize=7)
                continue
            r = by[(lv, k, "hybrid")]
            for who, v in (("theory", by[(lv, k, "theory")]["theory"]), ("me_w", r["me_w"]), ("hybrid", r["hybrid"])):
                _mark(ax, v["bond_rms_ma"], i, who, clip_on=False)
        ax.set_xscale("log")
        _log_ticks(ax.xaxis)
        ax.set_title(LEVEL_NAME[lv], loc="left", fontsize=9)
        ax.set_xlabel("bond RMS error, mÅ (log scale)")
        ax.grid(axis="both", color=GRID, linewidth=0.6)
        ax.tick_params(length=0)
    axes[0][0].set_yticks(range(len(keys)), [MOLECULE_NAME[k] for k in keys])
    axes[0][0].invert_yaxis()
    h, names = axes[0][0].get_legend_handles_labels()
    first = {n: a for a, n in zip(h, names)}
    fig.legend(first.values(), first.keys(), loc="outside upper left", ncols=3, frameon=False)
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
    axes[0][0].set_ylabel("bond RMS error, mÅ (log scale)")
    h, names = axes[0][0].get_legend_handles_labels()
    fig.legend(h, names, loc="outside upper left", ncols=4, frameon=False)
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
    """The paired table of the reduced data sets as run, with the weights of Eq. (7)."""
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
    sets = {lv: [d for d in pb.DATA_SETS if use.get((lv, d))] for lv in pb.LEVELS}
    keys = {lv: [k for k in pb.HELD_OUT if ds and all(k in use[lv, d] for d in ds)] for lv, ds in sets.items()}
    levels = [lv for lv in pb.LEVELS if keys[lv] and len(sets[lv]) > 1]
    if not levels:
        return "no level has both full and reduced data"
    names = {"theory": "bond targets alone", **{w: STYLE[w][2] for w in ("me_w", "class_widths", "hybrid")}}
    lines = [f"commit {commits.pop()}. Mean bond RMS, mA (class offsets); in brackets, over bonds to hydrogen only.", "",
             "| level | weights | data | n | " + " | ".join(names.values()) + " |", "|---|---|---|---:|" + "---:|" * len(names)]
    fig, axes = _figure(len(levels), height=5.2, rows=2, sharey="col", sharex=True)
    ticks = {"full": "full set", "natural": "single\nsubstitution", "parent": "parent only"}
    for col, lv in enumerate(levels):
        for row, (w, words) in enumerate((("shared", "shared-error weights"), ("0.1%", "weights of Eq. (7)"))):
            ax, mean = axes[row][col], {who: [] for who in names}
            for d in sets[lv]:
                e = scarce_errors(*map(list, zip(*(got[lv, k, "hybrid", d] for k in keys[lv]))), w)
                for who, (every, _) in e.items():
                    mean[who].append(every.mean())
                lines.append(f"| {LEVEL_NAME[lv]} | {words} | {ticks[d].replace(chr(10), ' ')} | {len(keys[lv])} | "
                             + " | ".join(f"{e[who][0].mean():.3f} ({np.nanmean(e[who][1]):.3f})" for who in names) + " |")
            ax.axhline(mean["theory"][0], color=MUTED, linewidth=1.2, dashes=(5, 3), label=names["theory"])
            for who in ("me_w", "class_widths", "hybrid"):
                ax.plot(range(len(sets[lv])), mean[who], color=STYLE[who][0], linewidth=1.8, zorder=2)
                _mark(ax, range(len(sets[lv])), mean[who], who, zorder=3)
            ax.set_xticks(range(len(sets[lv])), [ticks[d] for d in sets[lv]])
            ax.set_xlim(-0.3, len(sets[lv]) - 0.7)
            ax.set_ylim(bottom=0)
            ax.set_title(f"{LEVEL_NAME[lv]}, {len(keys[lv])} molecules, {words}", loc="left", fontsize=8.5)
            ax.grid(axis="y", color=GRID, linewidth=0.6)
            ax.tick_params(length=0)
            if col == 0:
                ax.set_ylabel("mean bond RMS error, mÅ")
    h, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(h, labels, loc="outside upper left", ncols=2, frameon=False)
    _save(fig, dest, "fig_scarce")
    return "\n".join(lines)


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
            fig_errors(by, ok, dest)
            fig_cost(by, ok, dest, pb.load_ccsdt(out, rows[0]["provenance"]["commit"]), out)
            fig_widths(by, ok, dest)
        text = paired_table(out)
        (dest / "paired.txt").write_text(text + "\n")
        print(text)
    elif len(argv) == 3 and argv[1] == "method":
        fig_method(Path(argv[2]))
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
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(list(sys.argv))
