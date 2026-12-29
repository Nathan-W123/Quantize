"""Paper benchmark: every table from one commit and one script (T-238, D-484).

Each run scores one molecule at one level against its reference equilibrium
structure (r_e^SE where published) and records the commit, the package
versions, the threads and the wall and CPU seconds. Nothing is cached, so the
times are those of a fresh run on this machine. Three runs per molecule and
level, each its own process:

  theory      the level's own minimum: theory alone.
  hybrid      ``quantize run``'s default path (runner.run_generic, the same
              config a user gets), started at that minimum. From the same run:
              theory_offsets  the minimum with each bond at the target the
                              run tilted the surface to (theory plus the
                              bond-class offsets; bonds only),
              me              mixed estimation on the run's own corrected
                              constants (the values and sigmas the hybrid
                              fitted), predicates centred on those targets,
              me_raw          the same with predicates centred on the
                              minimum (classic mixed estimation).
  hybrid_mp2  the same with ``bond_targets: mp2`` (the targets come from the
              molecule's own MP2(fc)/cc-pVTZ minimum; no calibration). From
              the same run: theory_mp2 (that MP2 minimum alone; its time is
              the reference search's) and me_mp2 (predicates centred on its
              bond lengths).

Mixed estimation uses scripts.mixed_estimation_baseline's predicate widths
(_SIGMA_X_BY_LEVEL, angles scaled by _ANGLE_SIGMA_PER_ANG) and its symmetry
equalities; only the predicate centres and the fitted constants differ here.

    python -I scripts/paper_benchmark.py run <molecule> <hf|b3lyp> <theory|hybrid|hybrid_mp2> <out_dir>
    python -I scripts/paper_benchmark.py table <out_dir>
    python -I scripts/paper_benchmark.py molecules

Run it from a clean checkout of the commit being reported: the result records
``git rev-parse HEAD`` and whether the tree was dirty, and ``table`` refuses
to mix commits.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parent.parent
LEVELS = {"hf": ("hf", "6-31g"), "b3lyp": ("b3lyp", "6-31g(d)")}
ARMS = ("theory", "hybrid", "hybrid_mp2")

#: Score groups for the tables. "held_out_ten" and "pool_nine" are the T-231
#: benchmark's split; "out_of_sample" were added after every setting was
#: chosen; "calibration" are the README's nine (in the offsets pool, so their
#: offsets rows are in-sample); "new" are molecules added for the paper.
GROUPS = {
    "held_out_ten": ["aziridine", "acrolein", "pyridine", "oxazole", "furan", "cyclopropanone",
                     "triazole_124", "pyrimidine", "thiazole", "thiophene"],
    "pool_nine": ["chlorofluoromethane", "formaldehyde", "formic_acid", "ketene", "ozone",
                  "sulfur_dioxide", "thioformaldehyde", "vinyl_fluoride", "water"],
    "out_of_sample": ["benzene", "maleic_anhydride", "hydrazoic_acid"],
    "calibration_extra": ["acetyl_fluoride", "fluoroethane", "formyl_fluoride", "fluoroacetylene",
                          "isocyanic_acid"],
    # Added for the paper (D-485): the first held-out molecule with internal rotors.
    "flexible": ["dimethyl_ether"],
}


def _cpu_seconds() -> float:
    s, c = resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN)
    return s.ru_utime + s.ru_stime + c.ru_utime + c.ru_stime


def _git(*args) -> str:
    try:
        return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def provenance() -> dict:
    import pyscf
    import scipy
    dirty = _git("status", "--porcelain", "--untracked-files=no")
    return {"commit": _git("rev-parse", "HEAD"), "dirty": bool(dirty) and dirty != "unknown",
            "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "pyscf": pyscf.__version__, "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
            "cpu_count": os.cpu_count(), "machine": platform.machine()}


def _setup(level: str):
    """Import the engine for ``level``. The benchmark modules read the level
    from sys.argv at import, so it is set first (as their own CLIs do)."""
    method, basis = LEVELS[level]
    for p in (ROOT / ".github", ROOT):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    argv = sys.argv
    sys.argv = [argv[0], f"method={method}", f"basis={basis}"]
    try:
        import dev.pyscf_backend  # noqa: F401  (registers "pyscf_hf")
        import scripts.accuracy_upgrades_benchmark as aub
    finally:
        sys.argv = argv
    if (aub.METHOD, aub.BASIS) != (method, basis):
        raise RuntimeError(f"scripts.accuracy_upgrades_benchmark was imported at {aub.METHOD}/{aub.BASIS}; "
                           f"run one level per process")
    return method, basis, aub


def molecule_pool(aub) -> dict:
    from dev.validation_references import VALIDATION_SET
    pool = {m.key: m for m in list(aub.benchmark_pool()) + list(VALIDATION_SET)}
    return pool


def reference_coords(mol) -> np.ndarray:
    eq = getattr(mol, "equilibrium_geometry", None)
    return np.asarray(eq if eq is not None else mol.geometry, dtype=float)


def score_coords(mol, coords) -> dict:
    from scripts.mixed_estimation_baseline import rms_angle_error, rms_bond_error
    ref = reference_coords(mol)
    b, berr = rms_bond_error(mol, coords, ref)
    a, aerr = rms_angle_error(mol, coords, ref)
    return {"bond_rms_ma": b, "angle_rms_deg": a, "bond_err_ma": dict(zip(mol.bonds, berr)),
            "angle_err_deg": dict(zip(mol.angles or {}, aerr))}


def score_bond_centres(mol, centres: dict) -> dict:
    """Bond RMS (mA) of per-name bond lengths, against the reference."""
    ref = mol.internal_coordinates(reference_coords(mol))
    errs = {k: 1e3 * (centres[k] - ref[k]) for k in mol.bonds}
    return {"bond_rms_ma": float(np.sqrt(np.mean(np.square(list(errs.values()))))), "bond_err_ma": errs}


def bond_centres(mol, theory_coords, pair_targets: dict) -> tuple[dict, list]:
    """Per-name bond centres: the mean target over a name's pairs, from
    ``pair_targets`` {(i, j) sorted: length A}; a name with an untargeted pair
    keeps the theory value for that pair. Returns (centres, untargeted names)."""
    x = np.asarray(theory_coords, dtype=float)
    out, missing = {}, []
    for name, pairs in mol.bonds.items():
        vals = []
        for i, j in pairs:
            t = pair_targets.get((min(i, j), max(i, j)))
            if t is None:
                missing.append(name)
                t = float(np.linalg.norm(x[j] - x[i]))
            vals.append(float(t))
        out[name] = float(np.mean(vals))
    return out, sorted(set(missing))


def me_fit(mol, targets, theory_coords, sigma_p_ang, centres=None):
    """scripts.mixed_estimation_baseline.mixed_estimation_fit with the bond
    predicates' centres replaced by ``centres`` (per bond name, A) where given.
    The angle predicates and the symmetry equalities stay at the theory
    minimum, as there."""
    from backend.spectral.centrifugal_distortion import rotational_constants_mhz
    from scripts.mixed_estimation_baseline import _ANGLE_SIGMA_PER_ANG, _SYMMETRY_STIFFNESS
    theory = np.asarray(theory_coords, dtype=float)
    ref_int = dict(mol.internal_coordinates(theory))
    if centres:
        ref_int.update({k: float(v) for k, v in centres.items() if k in mol.bonds})
    bond_names, angle_names = list(mol.bonds), list(mol.angles or {})
    sigma_a = sigma_p_ang * _ANGLE_SIGMA_PER_ANG

    def members(c):
        b = {n: [float(np.linalg.norm(c[j] - c[i])) for i, j in mol.bonds[n]] for n in bond_names}
        a = {}
        for n in angle_names:
            vals = []
            for i, j, k in mol.angles[n]:
                u, v = c[i] - c[j], c[k] - c[j]
                cs = u @ v / (np.linalg.norm(u) * np.linalg.norm(v))
                vals.append(float(np.degrees(np.arccos(np.clip(cs, -1.0, 1.0)))))
            a[n] = vals
        return b, a

    theory_b, theory_a = members(theory)

    def equalities(got, ref, sigma):
        out = []
        for n, vals in got.items():
            if len(vals) > 1:
                d = np.asarray(vals) - np.asarray(ref[n])
                out.extend(_SYMMETRY_STIFFNESS * (d - d.mean()) / sigma)
        return out

    def residuals(flat):
        c = flat.reshape(-1, 3)
        res = [(float(rotational_constants_mhz(c, t["masses"])[t["component"]]) - t["value"]) / t["sigma"]
               for t in targets]
        got = mol.internal_coordinates(c)
        res += [(got[n] - ref_int[n]) / sigma_p_ang for n in bond_names]
        res += [(got[n] - ref_int[n]) / sigma_a for n in angle_names]
        gb, ga = members(c)
        res += equalities(gb, theory_b, sigma_p_ang)
        res += equalities(ga, theory_a, sigma_a)
        return np.asarray(res, dtype=float)

    sol = least_squares(residuals, theory.ravel(), method="trf", xtol=1e-12, ftol=1e-12, max_nfev=4000)
    return sol.x.reshape(-1, 3)


def theory_minimum(aub, mol, method, basis):
    """The level's minimum, computed fresh (scripts.accuracy_upgrades_benchmark
    caches it on disk; that cache is not read here)."""
    from backend.registry import get_backend
    from scripts.monofluoro_benchmark import start_geometry
    backend = get_backend("pyscf_hf")(elems=list(mol.elems), method=method, basis=basis)
    with contextlib.redirect_stdout(io.StringIO()):
        return np.asarray(backend.optimise(start_geometry(mol)), dtype=float)


def isotopologue_inputs(mol):
    from scripts.monofluoro_benchmark import build_isotopologues
    isos = []
    for it in build_isotopologues(mol):
        comps = ["ABC"[i] for i in it["component_indices"]]
        isos.append({"name": it["name"], "masses": list(map(float, it["masses"])), "components": comps,
                     "obs_b0_mhz": it["obs_constants"], "sigma_mhz": it["sigma_constants"],
                     "alpha_mhz": [0.0] * len(comps),
                     "sigma_systematic_mhz": it["sigma_systematic_constants"],
                     "sigma_includes_systematic": True})
    return isos


def run_hybrid(mol, method, basis, start, isos, mp2: bool) -> dict:
    """quantize run's default path at ``start``. Each MP2 reference search is
    recorded (it runs in this process, before the starts) so the MP2 minimum
    can be scored; the starts run in worker processes, so the constants the
    fit used are read from the best start's spectral snapshot instead."""
    import backend.spectral.bond_offset_tilt as bot
    from runner.run_generic import main as run_generic
    from runner.usability import validate_config
    searches = []
    ref0 = bot.reference_minimum

    def ref_rec(*a, **k):
        r = ref0(*a, **k)
        searches.append(r)
        return r

    cfg = {"name": f"paper_{mol.key}", "elements": list(mol.elems),
           "geometry": {"method": "coords", "coords_angstrom": np.asarray(start).tolist()},
           "isotopologues": isos,
           "quantum": {"backend": "pyscf_hf", "method": method, "basis": basis},
           "rovibrational_corrections": {"harmonic_from_hessian": True, "anharmonic_from_hessian": True},
           "preset": "BALANCED",
           "output": {"root": str(Path(os.environ.get("PAPER_RUN_ROOT", "/tmp")) / "paper_runs"),
                      "artifacts": False}}
    if mp2:
        cfg["bond_targets"] = "mp2"
    validate_config(cfg)
    bot.reference_minimum = ref_rec
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            res = run_generic(cfg, refresh_hessian=True)
    finally:
        bot.reference_minimum = ref0
    best = res["best"]
    x = np.asarray(best["coords"], dtype=float)
    return {"res": res, "coords": x, "searches": searches, "log": buf.getvalue()}


def widths_and_z(mol, best, x) -> dict:
    import re
    post = best.get("posterior") or {}
    widths = {}
    for nm, kind, se in zip(post.get("names", []), post.get("kinds", []), post.get("std_err", [])):
        m = re.match(r"bond (\d+)-(\d+)", nm)
        if kind == "bond" and m:
            widths[(int(m.group(1)) - 1, int(m.group(2)) - 1)] = float(se)
    ref = reference_coords(mol)
    rows, zs = [], []
    for name, pairs in mol.bonds.items():
        for i, j in pairs:
            a, b = min(i, j), max(i, j)
            e = 1e3 * float(np.linalg.norm(x[j] - x[i]) - np.linalg.norm(ref[j] - ref[i]))
            w = widths.get((a, b))
            rows.append({"bond": name, "pair": [a, b], "err_ma": e, "sd_ma": None if w is None else 1e3 * w})
            if w:
                zs.append(e / (1e3 * w))
    return {"per_bond": rows, "rms_z": float(np.sqrt(np.mean(np.square(zs)))) if zs else None,
            "max_abs_z": float(max(abs(z) for z in zs)) if zs else None,
            "median_sd_ma": 1e3 * float(np.median(list(widths.values()))) if widths else None}


def me_targets(best) -> list:
    """The constants the hybrid fitted, as its best start left them
    (multistart's spectral snapshot: corrected values and their sigmas)."""
    out = []
    for iso in best.get("spectral_isotopologues_snapshot") or []:
        m = np.asarray(iso["masses"], dtype=float)
        for k, v, s in zip(iso["component_indices"], iso["obs_constants"], iso["sigma_constants"]):
            out.append({"masses": m, "component": int(k), "value": float(v), "sigma": float(s) if s > 0 else 1.0})
    return out


def run(key: str, level: str, arm: str, out_dir: Path) -> dict:
    assert level in LEVELS and arm in ARMS, (level, arm)
    method, basis, aub = _setup(level)
    pool = molecule_pool(aub)
    mol = pool[key]
    out = {"key": key, "level": level, "method": method, "basis": basis, "arm": arm,
           "provenance": provenance(), "reference": "equilibrium_geometry"
           if getattr(mol, "equilibrium_geometry", None) is not None else "geometry"}
    w0, c0 = time.time(), _cpu_seconds()
    th = theory_minimum(aub, mol, method, basis)
    out["theory_seconds"] = {"wall": time.time() - w0, "cpu": _cpu_seconds() - c0}
    if arm == "theory":
        out["theory"] = dict(score_coords(mol, th), coords=th.tolist())
    else:
        isos = isotopologue_inputs(mol)
        w1, c1 = time.time(), _cpu_seconds()
        h = run_hybrid(mol, method, basis, th, isos, mp2=(arm == "hybrid_mp2"))
        out["fit_seconds"] = {"wall": time.time() - w1, "cpu": _cpu_seconds() - c1}
        best, x = h["res"]["best"], h["coords"]
        out[arm] = dict(score_coords(mol, x), **widths_and_z(mol, best, x), coords=x.tolist())
        rows = ((h["res"].get("bond_offsets") or {}).get("bonds")) or []
        pair_t = {tuple(sorted(map(int, r["pair"]))): float(r["target_ang"]) for r in rows
                  if r.get("target_ang") is not None}
        centres, missing = bond_centres(mol, th, pair_t)
        out["tilt"] = {"applied": (h["res"].get("bond_offsets") or {}).get("applied"), "n_pairs": len(pair_t),
                       "untargeted_bonds": missing}
        tg = me_targets(best)
        out["me_n_constants"] = len(tg)
        sig = float(aub.SIGMA_X_ANG)
        pre = "" if arm == "hybrid" else "_mp2"
        if arm == "hybrid":
            out["theory_offsets"] = score_bond_centres(mol, centres)
            if tg:
                out["me_raw"] = score_coords(mol, me_fit(mol, tg, th, sig))
        else:
            conv = [s for s in h["searches"] if s.get("converged")]
            if conv:
                xm = np.asarray(conv[-1]["coords_ang"], dtype=float)
                out["theory_mp2"] = dict(score_coords(mol, xm), coords=xm.tolist(),
                                         seconds_wall=float(conv[-1]["seconds"]),
                                         gradient_calls=int(conv[-1]["gradient_calls"]))
            out["mp2_searches"] = len(h["searches"])
        if tg:
            out["me" + pre] = score_coords(mol, me_fit(mol, tg, th, sig, centres=centres))
        out["me_sigma_p_ang"] = sig
        out["best_start"] = best.get("idx")
        out["n_iterations"] = best.get("n_iterations")
    out["total_seconds"] = {"wall": time.time() - w0, "cpu": _cpu_seconds() - c0}
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / f"{level}_{key}_{arm}.json"
    tmp = p.with_suffix(f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(out, indent=1, default=str))
    os.replace(tmp, p)
    return out


def table(out_dir: Path) -> str:
    rows = [json.loads(p.read_text()) for p in sorted(out_dir.glob("*.json"))]
    commits = {(r["provenance"]["commit"], r["provenance"]["dirty"]) for r in rows}
    if len(commits) > 1:
        raise SystemExit(f"results come from more than one commit: {sorted(commits)}")
    legs = [("theory", "theory", "theory"), ("theory_offsets", "hybrid", "theory+offsets"),
            ("me_raw", "hybrid", "ME (theory)"), ("me", "hybrid", "ME (offsets)"), ("hybrid", "hybrid", "hybrid"),
            ("theory_mp2", "hybrid_mp2", "MP2/cc-pVTZ"), ("me_mp2", "hybrid_mp2", "ME (MP2)"),
            ("hybrid_mp2", "hybrid_mp2", "hybrid (MP2 targets)")]
    by = {(r["level"], r["key"], r["arm"]): r for r in rows}
    lines = [f"commit {sorted(commits)[0][0] if commits else '-'}; bond RMS against the reference, mA "
             f"(mean over each group's molecules with every leg present)", ""]
    for level in LEVELS:
        lines.append(f"## {level}")
        lines.append("| group | n | " + " | ".join(lbl for _, _, lbl in legs) + " |")
        lines.append("|---|---:|" + "---:|" * len(legs))
        for g, keys in list(GROUPS.items()) + [("new", sorted({r["key"] for r in rows} - set(sum(GROUPS.values(), []))))]:
            vals = {lbl: [] for _, _, lbl in legs}
            n = 0
            for k in keys:
                got = [by.get((level, k, arm), {}).get(leg) for leg, arm, _ in legs]
                if any(v is None for v in got):
                    continue
                n += 1
                for (_, _, lbl), v in zip(legs, got):
                    vals[lbl].append(v["bond_rms_ma"])
            if n:
                lines.append(f"| {g} | {n} | " + " | ".join(f"{np.mean(vals[lbl]):.3f}" for _, _, lbl in legs) + " |")
        lines.append("")
    return "\n".join(lines)


def main(argv) -> None:
    if len(argv) >= 2 and argv[1] == "run" and len(argv) == 6:
        r = run(argv[2], argv[3], argv[4], Path(argv[5]))
        leg = r.get(r["arm"]) or {}
        print(f"RESULT {r['level']} {r['key']} {r['arm']}: bond {leg.get('bond_rms_ma', float('nan')):.3f} mA, "
              f"{r['total_seconds']['wall']:.0f} s wall, {r['total_seconds']['cpu']:.0f} s cpu")
    elif len(argv) == 3 and argv[1] == "table":
        print(table(Path(argv[2])))
    elif len(argv) == 2 and argv[1] == "molecules":
        _, _, aub = _setup("hf")
        print(" ".join(sorted(molecule_pool(aub))))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(list(sys.argv))
