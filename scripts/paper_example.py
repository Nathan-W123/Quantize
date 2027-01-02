"""The paper's Table 5: one molecule from its measured constants to its bond lengths and angles (T-238, D-529).

    python -I scripts/paper_example.py <full_dir> <sparse_dir> [hf|b3lyp]

Reads finished results only: scripts/paper_benchmark.py's JSON files, the *_inputs.npz and the *_controls.json of
scripts/paper_controls.py beside them. No quantum step. Prints the two parts of the table as Markdown, the species of each
data set, and the numbers the text needs.

Separate predicates are the paper's main version, held in symmetry (the refit "same_weights" with the weights of Eq. 7).

THE RULE (D-529). Among the molecules of the main sparse comparison (HF, single
substitution, class offsets, weights of Eq. 7) the one whose difference in bond RMS error, hybrid minus separate
predicates, is the median one. With an even number of molecules there are two middle ones, and the one less
favourable to the hybrid is taken. The molecule is always picked at HF; the level only says which results are shown. The
rule was written for the predicates as run; which molecule those give is printed too.

Before anything is printed, every structure with saved coordinates is measured again and must agree with the reference
plus the stored error, and every RMS with its own bonds. The refits save no coordinates, so that of the separate
predicates is done again from the saved arrays and must give the stored errors; it is then repeated without each
angle predicate in turn. The runs save the hybrid's standard deviations for bonds only. Those of the angles are computed
here from the saved arrays, and the same formula must return the saved ones of the bonds.
"""
from __future__ import annotations

import contextlib
import io
import json
import re
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_benchmark as pb  # noqa: E402
import paper_controls as pc  # noqa: E402
import paper_figures as pf  # noqa: E402

RULE_LEVEL, RULE_DATA = "hf", "natural"
SETS = {"parent": "Parent alone", "natural": "Single substitution", "full": "Full data"}
#: (part of the table, structure, arm, leg, data set) in the order of the rows; the reference comes first.
ROWS = [("", "theory minimum", "theory", "theory", "full"), ("", "bond targets", "hybrid", "theory_offsets", "natural"),
        *((part, name, "hybrid", leg, d) for d, part in SETS.items()
          for name, leg in (("separate predicates", "held"), ("hybrid fit", "hybrid")))]
#: the refit that is the leg "held", and its weights, as paper_controls.py names them
HELD = ("same_weights", "0.1%")
DASH = "–"
#: the standard deviation of a vibrational correction over the summed magnitudes of its three parts (Sec. 3.3)
SHARE = 0.15


def median_case(differences: dict) -> str:
    """The key of the median difference; of the two middle ones of an even number, the larger difference."""
    if not differences:
        raise SystemExit("no molecule to choose from")
    return sorted(differences, key=lambda k: (differences[k], k))[len(differences) // 2]


def load(full_dir: Path, sparse_dir: Path) -> tuple[dict, list]:
    """({(level, key, arm, data): (run, its folder)}, the molecules of the main sparse comparison)."""
    sparse, valid = pf.partial_rows(sparse_dir)
    full, _, _ = pf.valid_rows(full_dir)
    runs = {k: (r, sparse_dir) for k, r in sparse.items() if k[2] != "theory"}
    runs |= {(*k, "full"): (r, full_dir) for k, r in full.items()}
    commits = {r["provenance"]["commit"] for r, _ in runs.values()}
    if len(commits) != 1:
        raise SystemExit(f"runs of {len(commits)} commits: {', '.join(sorted(commits))}")
    return runs, valid[RULE_LEVEL][1]


def add_refits(runs: dict, needed: list) -> int:
    """Give each of the runs ``needed`` [(level, key, arm, data)] the leg "held" from the *_controls.json beside it. Returns how
    many of these files do not say which version of the scripts made them (those of another version are refused)."""
    lost, unsigned = [], 0
    for k in needed:
        if k not in runs:
            raise SystemExit(f"{' '.join(k)}: no run of the hybrid yet")
        run, folder = runs[k]
        path = folder / ("_".join((k[0], k[1], k[2], *(() if k[3] == "full" else (k[3],)))) + "_controls.json")
        if not path.exists():
            lost.append(str(path))
            continue
        c = json.loads(path.read_text())
        if (c["level"], c["key"], c["arm"], c["data"]) != k or c["commit"] != run["provenance"]["commit"]:
            raise SystemExit(f"{path.name}: the refits of another run")
        if c.get("scripts", pc.SCRIPTS) != pc.SCRIPTS:
            raise SystemExit(f"{path.name}: made by another version of the scripts; run 'paper_controls.py fit' again")
        unsigned += "scripts" not in c
        run["held"] = c["fits"][HELD[0]][HELD[1]]
    if lost:
        raise SystemExit(f"{len(lost)} of {len(needed)} files with the separate predicates held in symmetry are missing "
                         f"(make them with 'paper_controls.py fit <folder>'), the first: {lost[0]}")
    return unsigned


def differences(runs: dict, keys: list, separate: str = "held") -> dict:
    """{molecule: hybrid minus separate predicates, bond RMS in mA}, in the comparison of the rule; "me_w" is the fit as run."""
    of = lambda k, leg: runs[RULE_LEVEL, k, "hybrid", RULE_DATA][0][leg]["bond_rms_ma"]  # noqa: E731
    return {k: of(k, "hybrid") - of(k, separate) for k in keys}


def inputs(runs: dict, level: str, mol, data: str) -> pc.Inputs:
    """The saved arrays of a hybrid run, which must be that run's own."""
    run, folder = runs[level, mol.key, "hybrid", data]
    inp = pc.Inputs(folder / run["fit_inputs"], mol.elems)
    if not np.allclose(inp.x, run["hybrid"]["coords"], atol=1e-9):
        raise SystemExit(f"{level} {mol.key} {data}: the saved arrays belong to another fit")
    if len(inp.z["target_mhz"]) != run["me_n_constants"] or len(inp.z["masses"]) != len(run["data_species"]):
        raise SystemExit(f"{level} {mol.key} {data}: the saved arrays hold other species or constants than the run")
    return inp


def checked(mol, name: str, leg: dict, needs_coords: bool) -> dict:
    """{bond or angle: value}, A and degrees, from the reference and the stored errors, once they pass the checks."""
    ref = mol.internal_coordinates(pb.reference_coords(mol))
    err = leg["bond_err_ma"]
    if set(err) != set(mol.bonds):
        raise SystemExit(f"{mol.key}, {name}: errors of other bonds than the molecule's")
    if abs(np.sqrt(np.mean(np.square(list(err.values())))) - leg["bond_rms_ma"]) > 1e-6:
        raise SystemExit(f"{mol.key}, {name}: the RMS error is not that of its bonds")
    out = {**{b: ref[b] + 1e-3 * e for b, e in err.items()}, **{a: ref[a] + e for a, e in (leg.get("angle_err_deg") or {}).items()}}
    if needs_coords:
        if "coords" not in leg:
            raise SystemExit(f"{mol.key}, {name}: no coordinates")
        again = mol.internal_coordinates(leg["coords"])
        if set(again) != set(out) or max(abs(again[q] - v) for q, v in out.items()) > 1e-6:
            raise SystemExit(f"{mol.key}, {name}: the coordinates do not give the stored errors")
    return out


def rows_over(inp: pc.Inputs, groups, row) -> np.ndarray:
    """The mean over equal bonds or angles of their derivative along the symmetric displacements at the answer."""
    return inp.V.T @ np.mean([row(inp.x, g) for g in groups], axis=0)


def deviations(inp: pc.Inputs, mol) -> dict:
    """{bond or angle: the hybrid's standard deviation}, A and degrees: the Gaussian posterior at the answer, whose
    covariance is the inverse of alpha H + J' Sigma^-1 J over the displacements that keep the symmetry."""
    C = np.linalg.inv(inp.alpha * inp.H + inp.information())
    r = {**{b: rows_over(inp, g, lambda x, m: pc.ps.bond_row(x, *m)) for b, g in mol.bonds.items()},
         **{a: rows_over(inp, g, pc.ps.angle_row) for a, g in (mol.angles or {}).items()}}
    return {q: float(np.sqrt(v @ C @ v)) for q, v in r.items()}


def structures(runs: dict, level: str, mol, arrays: dict) -> list:
    """One dict per row: part and name, the values, the hybrid's standard deviations (A, degrees), the RMS error, the data."""
    missing = [f"{arm} {data}" for _, _, arm, leg, data in ROWS
               if pb.leg_status(runs.get((level, mol.key, arm, data), (None,))[0], "me_w" if leg == "held" else leg) is not None]
    if missing:
        raise SystemExit(f"{level} {mol.key}: no valid run for {', '.join(dict.fromkeys(missing))}")
    targets = [runs[level, mol.key, "hybrid", d][0]["theory_offsets"]["bond_err_ma"] for d in pb.DATA_SETS]
    if max(abs(t[b] - targets[0][b]) for t in targets for b in mol.bonds) > 0.01:
        raise SystemExit(f"{level} {mol.key}: the data sets were fitted with different bond targets")
    out = []
    for part, name, arm, leg, data in ROWS:
        run, where = runs[level, mol.key, arm, data][0], f"{part} {name}".strip()
        row = {"part": part, "name": name, "data": data, "values": checked(mol, where, run[leg], leg in ("theory", "hybrid")), "sd": {},
               "rms": run[leg]["bond_rms_ma"]}
        if part:
            row |= {"species": run["data_species"], "constants": run["me_n_constants"]}
            if (len(row["species"]) == 1) != (data == "parent"):
                raise SystemExit(f"{mol.key}, {where}: {len(row['species'])} species")
        if leg == "hybrid":
            row["sd"] = deviations(arrays[data], mol)
            for b in run[leg]["per_bond"]:
                if tuple(b["pair"]) not in {tuple(sorted(p)) for p in mol.bonds[b["bond"]]}:
                    raise SystemExit(f"{mol.key}, {where}: {b['bond']} is not the bond between atoms {b['pair']}")
                if abs(1e3 * row["sd"][b["bond"]] / b["sd_ma"] - 1) > 1e-3:
                    raise SystemExit(f"{mol.key}, {where}: the formula does not return the stored standard deviation of {b['bond']}")
        out.append(row)
    return out


def separate_again(inp: pc.Inputs, mol, run: dict) -> dict:
    """{None or the angle left out: bond_rms_ma, bond_err_ma, angle_err_deg, and strain, each predicate's misfit in its widths}:
    the separate predicates held in symmetry, which must give the stored errors, and without each angle predicate in turn."""
    z = inp.z
    pairs = {tuple(sorted(map(int, p))): float(t) for p, t in zip(z["tilt_pairs"], z["tilt_targets_ang"])}
    centres, _ = pb.bond_centres(mol, z["coords_theory"], pairs)
    at, width = {**mol.internal_coordinates(z["coords_theory"]), **centres}, dict(pc.predicate_widths(inp, mol))
    out = {}
    for left in (None, *(mol.angles or {})):
        used = replace(mol, angles={a: t for a, t in (mol.angles or {}).items() if a != left})
        x = inp.fit(inp.data(1e-3), pc.benchmark_prior(inp, used, centres))
        got = mol.internal_coordinates(x)
        out[left] = dict(pb.score_coords(mol, x), strain={q: (got[q] - at[q]) / width[q] for q in width})
        if left is None and (max(abs(out[None]["bond_err_ma"][b] - e) for b, e in run["held"]["bond_err_ma"].items()) > 0.01
                             or max(abs(out[None]["angle_err_deg"][a] - e) for a, e in run["held"]["angle_err_deg"].items()) > 0.01):
            raise SystemExit(f"{mol.key}, {run['data']}: the separate predicates, fitted again, do not give the stored errors")
    return out


def constants(inp: pc.Inputs, mol) -> list:
    """The parent's constants, MHz: [(A, B or C, measured, vibration, electrons, Born-Oppenheimer, used, sd in Eq. 7, summed
    magnitudes of the harmonic, Coriolis and anharmonic parts of the vibration)].
    The runs save the sum and the electronic part. The Born-Oppenheimer term is the engine's, computed again; what is left is
    the vibrational correction."""
    from backend.spectral.correction_models import bob_delta_b, get_builtin_bob_params
    with contextlib.redirect_stdout(io.StringIO()):
        u = get_builtin_bob_params(list(mol.elems))
    z, out = inp.z, []
    main = np.array([pb.MAIN_ISOTOPE[e] for e in mol.elems])
    parent = [i for i, m in enumerate(z["masses"]) if (np.round(m) == main).all()]
    measured, stated = inp.measured_mhz(mol), getattr(mol.species[0], "measured_sigma_mhz", None)
    for i in np.flatnonzero(z["constant_species"] == parent[0]):
        a = int(z["constant_axis"][i])
        bo, width = bob_delta_b(list(mol.elems), list(z["masses"][parent[0]]), "ABC"[a], u, measured[i])
        # The run's own uncertainty of the measured constant holds the width of this term, so it shows that the run had it.
        if stated is not None and not mol.species[0].subs and abs(np.hypot(stated[a], width) / z["sigma_stated_mhz"][i] - 1) > 1e-3:
            raise SystemExit(f"{mol.key}: the run did not use this Born-Oppenheimer term")
        out.append(("ABC"[a], measured[i], z["target_mhz"][i] - measured[i] - z["electronic_mhz"][i] - bo, z["electronic_mhz"][i], bo,
                    z["target_mhz"][i], float(np.sqrt(z["cov_mhz2"][i, i])), z["sigma_correction_mhz"][i] / SHARE))
    return out


def constants_alone(inp: pc.Inputs, mol) -> dict:
    """What the constants say without any prior, Eq. (7): the free bond lengths and angles, the combinations of them that are
    fixed, and the standard deviation (A) they leave each bond, if they fix all. Linear, about the hybrid's answer."""
    F = inp.information()
    w = np.linalg.eigvalsh(F)
    fixed = int((w > 1e-9 * w[-1]).sum())
    name = {tuple(sorted(p)): n for n, pairs in mol.bonds.items() for p in pairs}
    sd = {name[tuple(sorted(m))]: float(s) for (m, _), s in zip(inp.bonds, pc.ps.sd(np.linalg.inv(F), inp.bonds))} if fixed == len(w) else {}
    return {"free": len(w), "fixed": fixed, "sd": sd}


def signed(v: float, digits: int = 2) -> str:
    return f"{v:+.{digits}f}".replace("-", "−")


def printed(name: str) -> str:
    return name.replace("-", DASH)


def species(names: list) -> str:
    """Isotope numbers raised: H13COOH is H¹³COOH."""
    up = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")
    return ", ".join(re.sub(r"(13|15|17|18|33|34|37)(?=[CNOS])", lambda m: m[0].translate(up), n) for n in names)


def constants_table(rows: list) -> list:
    return ["| | measured, B₀ | vibration | electrons | Born–Oppenheimer | used, Bₑ | standard deviation in the fit |", "|---|" + "---:|" * 6,
            *(f"| {c} | {b0:.3f} | {signed(vib)} | {signed(el)} | {signed(bo)} | {be:.2f} | {sd:.0f} |" for c, b0, vib, el, bo, be, sd, _ in rows)]


def structure_table(mol, rows: list) -> list:
    ref = mol.internal_coordinates(pb.reference_coords(mol))
    names = [*mol.bonds, *(mol.angles or {})]

    def cell(row, q):
        digits = 4 if q in mol.bonds else 2
        if q not in row["values"]:
            return DASH
        return f"{row['values'][q]:.{digits}f}" + (f"({10 ** digits * row['sd'][q]:.0f})" if q in row["sd"] else "")
    line = lambda first, cells, last: f"| {first} | " + " | ".join(cells) + f" | {last} |"  # noqa: E731
    lines = [line("structure", [f"{printed(q)}, {'Å' if q in mol.bonds else '°'}" for q in names], "bond error, mÅ"), "|---|" + "---:|" * (len(names) + 1),
             line("reference", [cell({"values": ref, "sd": {}}, q) for q in names], DASH)]
    part = ""
    for row in rows:
        if row["part"] != part:
            part, n = row["part"], len(row["species"])
            lines.append(line(f"**{part} ({n} species)**", [""] * len(names), ""))
        lines.append(line(row["name"], [cell(row, q) for q in names], f"{row['rms']:.1f}"))
    return lines


def check_table(lines: list, mol, rows: list) -> None:
    """Read the finished table back. Each row must be the structure its name and its part of the table say, each column the
    bond or angle of its heading, and the printed bonds must give the printed error against the printed reference."""
    names = [*mol.bonds, *(mol.angles or {})]
    cells = [[c.strip() for c in ln.strip("|").split("|")] for ln in lines]
    number = lambda s: float(s.partition("(")[0])  # noqa: E731
    if [h.partition(",")[0] for h in cells[0]] != ["structure", *map(printed, names), "bond error"] or cells[2][0] != "reference":
        raise SystemExit("the table's headings are not its columns")
    part, left, ref = "", list(rows), cells[2]
    for c in cells[2:]:
        if c[0].startswith("**"):
            part = c[0].strip("*").partition(" (")[0]
            continue
        row = {"values": mol.internal_coordinates(pb.reference_coords(mol))} if c is ref else left.pop(0) if left else {"part": None}
        if c is not ref and (part, c[0]) != (row["part"], row.get("name")):
            raise SystemExit(f"row '{part} {c[0]}' is not where it belongs")
        for q, v in zip(names, c[1:]):
            if (v == DASH) != (q not in row["values"]) or (v != DASH and abs(number(v) - row["values"][q]) > (6e-5 if q in mol.bonds else 6e-3)):
                raise SystemExit(f"row '{part} {c[0]}' does not hold its own {q}")
        e = [1e3 * (number(v) - number(r)) for q, v, r in zip(names, c[1:], ref[1:]) if q in mol.bonds]
        if (c[-1] == DASH) != (c is ref) or (c is not ref and abs(np.sqrt(np.mean(np.square(e))) - number(c[-1])) > 0.13):
            raise SystemExit(f"row '{part} {c[0]}' does not have its own error")
    if left:
        raise SystemExit("the table lacks a row")


def text_numbers(mol, rows: list, chosen: dict, alone: dict, again: dict) -> list:
    """The numbers quoted in the text: the rule's list, what the constants leave open, the errors of every row, how the two
    fits differ, and what each angle predicate does to the separate predicates."""
    ref = mol.internal_coordinates(pb.reference_coords(mol))
    lines = ["Hybrid minus separate predicates, bond RMS error, mÅ, sorted:"]
    lines += [f"  {i}. {pf.MOLECULE_NAME[k]} {signed(v, 3)}" + (" <- the median" if k == mol.key else "")
              for i, (k, v) in enumerate(sorted(chosen.items(), key=lambda kv: (kv[1], kv[0])), 1)]
    for d, a in alone.items():
        lines.append(f"Constants alone, {SETS[d]}: {a['fixed']} of {a['free']} directions fixed" + (
            "; they leave " + ", ".join(f"{printed(b)} {1e3 * s:.0f}" for b, s in a["sd"].items()) + " mÅ" if a["sd"] else ""))
    lines.append("Errors, mÅ and degrees (in brackets: in the hybrid's standard deviations):")
    for r in rows:
        err = {q: v - ref[q] for q, v in r["values"].items()}
        lines.append(f"  {r['part']} {r['name']}:".replace("   ", "  ") + "".join(
            f" {printed(q)} {signed(e * (1e3 if q in mol.bonds else 1))}" + (f" ({signed(e / r['sd'][q])})" if r["sd"] else "") for q, e in err.items()))
    for d, part in SETS.items():
        sp, hy = (next(r for r in rows if r["data"] == d and r["part"] and bool(r["sd"]) == h) for h in (False, True))
        lines.append(f"  {part}, hybrid minus separate:" + "".join(
            f" {printed(b)} {signed(1e3 * (hy['values'][b] - sp['values'][b]))} ({abs(hy['values'][b] - sp['values'][b]) / hy['sd'][b]:.2f} sd)" for b in mol.bonds))
    lines.append("Separate predicates fitted again, bond RMS error, mÅ, and the misfit of the angle predicates in their widths:")
    for d, fits in again.items():
        for left, f in fits.items():
            lines.append(f"  {SETS[d]}, {'all predicates' if left is None else 'without ' + printed(left)}: {f['bond_rms_ma']:.2f};" + "".join(
                f" {printed(a)} {signed(f['strain'][a])}" for a in mol.angles or {}))
    return lines


def example(full_dir: Path, sparse_dir: Path, level: str = "hf") -> str:
    runs, keys = load(full_dir, sparse_dir)
    of_rule = [(RULE_LEVEL, k, "hybrid", RULE_DATA) for k in keys]
    unsigned = add_refits(runs, of_rule)
    chosen = differences(runs, keys)
    mol = pc.molecules()[median_case(chosen)]
    unsigned += add_refits(runs, [k for d in SETS if (k := (level, mol.key, "hybrid", d)) not in of_rule])
    inp = {d: inputs(runs, level, mol, d) for d in SETS}
    rows = structures(runs, level, mol, inp)
    table = structure_table(mol, rows)
    check_table(table, mol, rows)
    again = {d: separate_again(i, mol, runs[level, mol.key, "hybrid", d][0]) for d, i in inp.items()}
    means = [np.mean([runs[RULE_LEVEL, k, "hybrid", RULE_DATA][0][leg]["bond_rms_ma"] for k in keys]) for leg in ("held", "hybrid")]
    a = constants(inp["parent"], mol)
    return "\n".join([f"{mol.name}, {pf.LEVEL_NAME[level]}", "", "(a) The parent's constants, MHz", "", *constants_table(a), "",
                      "Vibrational corrections and the summed magnitudes of their parts, MHz: " + "; ".join(f"{r[0]} {signed(r[2])} and {r[-1]:.0f}" for r in a), "",
                      "(b) The structure", "", *table, "",
                      *(f"{r['part']}, {r['constants']} constants: {species(r['species'])}" for r in rows if r["sd"]), "",
                      f"{len(keys)} molecules in the rule's comparison; mean bond RMS error {means[0]:.2f} (separate predicates) and {means[1]:.2f} (hybrid) mÅ",
                      f"With separate predicates as run the rule picks {pf.MOLECULE_NAME[median_case(differences(runs, keys, 'me_w'))]}",
                      *([f"{unsigned} files of refits do not say which version of paper_controls.py made them"] if unsigned else []),
                      *text_numbers(mol, rows, chosen, {d: constants_alone(i, mol) for d, i in inp.items()}, again)])


def main(argv) -> None:
    if len(argv) not in (3, 4) or (len(argv) == 4 and argv[3] not in pb.LEVELS):
        raise SystemExit(__doc__)
    print(example(Path(argv[1]), Path(argv[2]), *argv[3:]))


if __name__ == "__main__":
    main(list(sys.argv))
