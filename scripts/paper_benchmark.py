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
Two data terms: "me", "me_raw", "me_mp2" weight each constant by its own sigma,
as published mixed estimation does; "me_w", "me_w_mp2" use the hybrid's own
data term (its rotational rows, weighted with the covariance correlated across
isotopologues that quantize run uses by default, D-292), so the hybrid against
me_w differs only in the prior: the Hessian-weighted surface against diagonal
predicates.

A leg is reported only when it measures what its column says: the offsets
legs need the tilt applied, the MP2 legs need the MP2 targets applied (not a
fallback to class offsets) and theory_mp2 a converged search; ``table`` lists
every leg it leaves out and why. ``table`` refuses dirty trees, mixed commits
and a commit that changed during a run.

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

#: Score groups. "calibration" are the molecules in the shipped offsets pool
#: (bond_offsets_by_level.json, both levels): their offsets legs are in-sample.
#: Every other group is held out of that pool. "held_out_ten" is T-231's ten;
#: "out_of_sample" were added after every setting was chosen; "flexible" was
#: added for the paper (D-485).
GROUPS = {
    "held_out_ten": ["aziridine", "acrolein", "pyridine", "oxazole", "furan", "cyclopropanone",
                     "triazole_124", "pyrimidine", "thiazole", "thiophene"],
    "held_out_five": ["formaldehyde", "formic_acid", "ketene", "sulfur_dioxide", "thioformaldehyde"],
    "out_of_sample": ["benzene", "maleic_anhydride", "hydrazoic_acid"],
    "flexible": ["dimethyl_ether"],
    "calibration": ["acetyl_fluoride", "chlorofluoromethane", "fluoroacetylene", "fluoroethane",
                    "formyl_fluoride", "isocyanic_acid", "ozone", "vinyl_fluoride", "water"],
}
HELD_OUT = [k for g in ("held_out_ten", "held_out_five", "out_of_sample", "flexible") for k in GROUPS[g]]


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
            "cpu_count": os.cpu_count(), "machine": platform.machine(),
            "load_average": list(os.getloadavg())}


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


def me_fit(mol, targets, theory_coords, sigma_p_ang, centres=None, data_rows=None):
    """scripts.mixed_estimation_baseline.mixed_estimation_fit with the bond
    predicates' centres replaced by ``centres`` (per bond name, A) where given.
    The angle predicates and the symmetry equalities stay at the theory
    minimum, as there. ``data_rows`` (coords -> weighted residual rows)
    replaces the per-constant data term, e.g. by the hybrid's own."""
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
        if data_rows is not None:
            res = [float(v) for v in np.asarray(data_rows(c), dtype=float).ravel()]
        else:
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


def theory_minimum(aub, mol, method, basis, info: dict | None = None):
    """The level's minimum, computed fresh (scripts.accuracy_upgrades_benchmark
    caches it on disk; that cache is not read here). ``info``, if given,
    receives the optimiser's record and its warnings."""
    from backend.registry import get_backend
    from scripts.monofluoro_benchmark import start_geometry
    backend = get_backend("pyscf_hf")(elems=list(mol.elems), method=method, basis=basis)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        x = np.asarray(backend.optimise(start_geometry(mol)), dtype=float)
    if info is not None:
        info["optimise"] = getattr(backend, "last_optimise", None)
        info["warnings"] = warning_lines(buf.getvalue())
    return x


def warning_lines(log: str, limit: int = 40) -> list:
    """The log's WARNING and fallback lines, at most ``limit``."""
    keep = [ln.strip() for ln in log.splitlines()
            if "WARNING" in ln or "falling back" in ln or "untilted" in ln]
    return keep[:limit] + ([f"... {len(keep) - limit} more"] if len(keep) > limit else [])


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


def run_hybrid(mol, method, basis, start, isos, mp2: bool, run_dir: Path) -> dict:
    """quantize run's default path at ``start``, in its own run directory (as
    the CLI's prepare_run_directory gives each run). With the pyscf backend the
    starts run one after another in this process, so each MP2 reference search
    is timed and kept (to score the MP2 minimum), and each start's optimiser is
    kept: the best one's spectral model gives the hybrid's own data term."""
    import backend.spectral.bond_offset_tilt as bot
    from backend.quantize import MolecularOptimizer
    from runner.run_generic import main as run_generic
    from runner.usability import validate_config
    searches, opts = [], []
    ref0, init0 = bot.reference_minimum, MolecularOptimizer.__init__

    def ref_rec(*a, **k):
        w, c = time.time(), _cpu_seconds()
        r = ref0(*a, **k)
        searches.append(dict(r, wall_s=time.time() - w, cpu_s=_cpu_seconds() - c))
        return r

    def init_rec(self, *a, **k):
        init0(self, *a, **k)
        opts.append(self)

    cfg = {"name": f"paper_{mol.key}", "elements": list(mol.elems),
           "geometry": {"method": "coords", "coords_angstrom": np.asarray(start).tolist()},
           "isotopologues": isos,
           "quantum": {"backend": "pyscf_hf", "method": method, "basis": basis},
           "rovibrational_corrections": {"harmonic_from_hessian": True, "anharmonic_from_hessian": True},
           "preset": "BALANCED",
           "output": {"artifacts": False}}
    if mp2:
        cfg["bond_targets"] = "mp2"
    validate_config(cfg)
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg["_run_dir"] = str(run_dir.resolve())
    bot.reference_minimum, MolecularOptimizer.__init__ = ref_rec, init_rec
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            res = run_generic(cfg, refresh_hessian=True)
    finally:
        bot.reference_minimum, MolecularOptimizer.__init__ = ref0, init0
    best = res["best"]
    x = np.asarray(best["coords"], dtype=float)
    starts = sorted({Path(o.workdir).name for o in opts
                     if str(getattr(o, "workdir", "") or "") and Path(o.workdir).name.startswith("start_")})
    tag = f"start_{int(best.get('idx', -1)):02d}"
    mine = [o for o in opts if Path(getattr(o, "workdir", "")).name == tag]
    return {"res": res, "coords": x, "searches": searches, "log": buf.getvalue(), "starts": starts,
            "best_opt": mine[-1] if mine else None, "preset": cfg["preset"]}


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


def _timed(fn, *a, **k):
    w, c = time.time(), _cpu_seconds()
    r = fn(*a, **k)
    return r, {"wall": time.time() - w, "cpu": _cpu_seconds() - c}


def hybrid_data_rows(opt):
    """coords -> the hybrid's own weighted rotational rows (the best start's
    spectral model as it ended: its corrected constants, sigmas and, by
    default, the covariance correlated across isotopologues)."""
    spec = opt.spectral

    def rows(c):
        return spec.stacked(np.asarray(c, dtype=float), want_jacobian=False)[1]
    return rows


def run(key: str, level: str, arm: str, out_dir: Path) -> dict:
    assert level in LEVELS and arm in ARMS, (level, arm)
    method, basis, aub = _setup(level)
    pool = molecule_pool(aub)
    mol = pool[key]
    out = {"key": key, "level": level, "method": method, "basis": basis, "arm": arm,
           "provenance": provenance(), "reference": "equilibrium_geometry"
           if getattr(mol, "equilibrium_geometry", None) is not None else "geometry"}
    w0, c0 = time.time(), _cpu_seconds()
    tinfo = {}
    th = theory_minimum(aub, mol, method, basis, info=tinfo)
    out["theory_seconds"] = {"wall": time.time() - w0, "cpu": _cpu_seconds() - c0}
    out["theory_optimise"], out["theory_warnings"] = tinfo.get("optimise"), tinfo.get("warnings")
    if arm == "theory":
        out["theory"] = dict(score_coords(mol, th), coords=th.tolist())
    else:
        isos = isotopologue_inputs(mol)
        root = Path(os.environ.get("PAPER_RUN_ROOT") or (out_dir / "work"))
        w1, c1 = time.time(), _cpu_seconds()
        h = run_hybrid(mol, method, basis, th, isos, mp2=(arm == "hybrid_mp2"),
                       run_dir=root / f"{level}_{key}_{arm}_{os.getpid()}")
        out["fit_seconds"] = {"wall": time.time() - w1, "cpu": _cpu_seconds() - c1}
        res = h["res"]
        best, x = res["best"], h["coords"]
        out[arm] = dict(score_coords(mol, x), **widths_and_z(mol, best, x), coords=x.tolist())
        bo = res.get("bond_offsets") or {}
        rows = bo.get("bonds") or []
        pair_t = {tuple(sorted(map(int, r["pair"]))): float(r["target_ang"]) for r in rows
                  if r.get("target_ang") is not None}
        centres, missing = bond_centres(mol, th, pair_t)
        out["tilt"] = {k: bo.get(k) for k in ("setting", "level", "applied", "reason", "targets",
                                              "fallback_from", "uncovered_classes")}
        out["tilt"].update(n_pairs=len(pair_t), untargeted_bonds=missing)
        out["run"] = {"preset": h["preset"], "starts": h["starts"], "best_start": best.get("idx"),
                      "n_iterations": best.get("n_iterations"), "refresh_hessian": True,
                      "warnings": warning_lines(h["log"])}
        tg = me_targets(best)
        out["me_n_constants"] = len(tg)
        sig = float(aub.SIGMA_X_ANG)
        out["me_sigma_p_ang"] = sig
        rows_fn = hybrid_data_rows(h["best_opt"]) if h["best_opt"] is not None else None
        out["me_w_available"] = rows_fn is not None
        me_cost = {}
        pre = "" if arm == "hybrid" else "_mp2"
        if arm == "hybrid":
            out["theory_offsets"] = score_bond_centres(mol, centres)
            if tg:
                xr, me_cost["me_raw"] = _timed(me_fit, mol, tg, th, sig)
                out["me_raw"] = score_coords(mol, xr)
        else:
            conv = [s for s in h["searches"] if s.get("converged")]
            if conv:
                xm = np.asarray(conv[-1]["coords_ang"], dtype=float)
                out["theory_mp2"] = dict(score_coords(mol, xm), coords=xm.tolist(),
                                         seconds={"wall": float(conv[-1]["wall_s"]), "cpu": float(conv[-1]["cpu_s"])},
                                         gradient_calls=int(conv[-1]["gradient_calls"]))
            out["mp2_searches"] = [{"converged": bool(s.get("converged")), "wall": s["wall_s"], "cpu": s["cpu_s"],
                                    "gradient_calls": s.get("gradient_calls")} for s in h["searches"]]
        if tg:
            xe, me_cost["me" + pre] = _timed(me_fit, mol, tg, th, sig, centres=centres)
            out["me" + pre] = score_coords(mol, xe)
        if rows_fn is not None:
            xw, me_cost["me_w" + pre] = _timed(me_fit, mol, tg, th, sig, centres=centres, data_rows=rows_fn)
            out["me_w" + pre] = score_coords(mol, xw)
        out["me_seconds"] = me_cost
    out["total_seconds"] = {"wall": time.time() - w0, "cpu": _cpu_seconds() - c0}
    out["provenance_end"] = {"commit": _git("rev-parse", "HEAD"),
                             "dirty": provenance()["dirty"], "load_average": list(os.getloadavg())}
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / f"{level}_{key}_{arm}.json"
    tmp = p.with_suffix(f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(out, indent=1, default=str))
    os.replace(tmp, p)
    return out


#: (leg, arm, column) in table order.
LEGS = [("theory", "theory", "theory"), ("theory_offsets", "hybrid", "theory+offsets"),
        ("me_raw", "hybrid", "ME (theory)"), ("me", "hybrid", "ME (offsets)"),
        ("me_w", "hybrid", "ME, hybrid's data term (offsets)"), ("hybrid", "hybrid", "hybrid"),
        ("theory_mp2", "hybrid_mp2", "MP2/cc-pVTZ"), ("me_mp2", "hybrid_mp2", "ME (MP2)"),
        ("me_w_mp2", "hybrid_mp2", "ME, hybrid's data term (MP2)"),
        ("hybrid_mp2", "hybrid_mp2", "hybrid (MP2 targets)")]


def leg_status(r: dict | None, leg: str) -> str | None:
    """None if ``r`` holds a valid ``leg``, else why not."""
    if r is None:
        return "not run"
    if r.get(leg) is None:
        return "absent" if leg != "theory_mp2" else "MP2 search did not converge"
    if leg in ("theory", "hybrid"):
        return None
    tilt = r.get("tilt") or {}
    if r["arm"] == "hybrid" and leg != "me_raw" and not tilt.get("applied"):
        return f"tilt not applied ({tilt.get('reason')})"
    if r["arm"] == "hybrid_mp2":
        if tilt.get("fallback_from") is not None:
            return f"MP2 targets fell back to class offsets ({tilt['fallback_from'].get('reason')})"
        if tilt.get("targets") != "mp2" or not tilt.get("applied"):
            return f"MP2 targets not applied ({tilt.get('reason')})"
    return None


def load_results(out_dir: Path) -> list:
    """The benchmark's result files in ``out_dir`` (other JSON, such as the
    cost ladder's ccsdt_*.json, is skipped). Refuses dirty trees, mixed
    commits, and runs whose commit changed while they ran."""
    rows = []
    for p in sorted(out_dir.glob("*.json")):
        r = json.loads(p.read_text())
        if isinstance(r, dict) and {"level", "key", "arm", "provenance"} <= set(r):
            rows.append(r)
    for r in rows:
        prov, end = r["provenance"], r.get("provenance_end") or {}
        if prov.get("dirty") or end.get("dirty"):
            raise SystemExit(f"{r['level']} {r['key']} {r['arm']} ran on a dirty tree")
        if end and end.get("commit") != prov.get("commit"):
            raise SystemExit(f"{r['level']} {r['key']} {r['arm']}: the commit changed during the run")
    commits = {r["provenance"]["commit"] for r in rows}
    if len(commits) > 1:
        raise SystemExit(f"results come from more than one commit: {sorted(commits)}")
    return rows


def _group_rows(rows):
    seen = set(sum(GROUPS.values(), []))
    extra = sorted({r["key"] for r in rows} - seen)
    return list(GROUPS.items()) + ([("other", extra)] if extra else []) + [("all held out", HELD_OUT)]


def table(out_dir: Path) -> str:
    rows = load_results(out_dir)
    commit = rows[0]["provenance"]["commit"] if rows else "-"
    by = {(r["level"], r["key"], r["arm"]): r for r in rows}
    lines = [f"commit {commit}. Means over each group's molecules that have every leg; "
             "the molecules left out, and why, are listed under each level.", ""]
    for level in LEVELS:
        if not any(k[0] == level for k in by):
            continue
        dropped = {}
        for title, field, fmt in (("bond RMS, mA", "bond_rms_ma", "{:.3f}"), ("angle RMS, deg", "angle_rms_deg", "{:.3f}")):
            lines += [f"## {level}: {title}", "| group | n | " + " | ".join(c for _, _, c in LEGS) + " |",
                      "|---|---:|" + "---:|" * len(LEGS)]
            for g, keys in _group_rows(rows):
                vals, n = {c: [] for _, _, c in LEGS}, 0
                for k in keys:
                    got = [by.get((level, k, arm)) for _, arm, _ in LEGS]
                    why = [(leg, leg_status(r, leg)) for (leg, _, _), r in zip(LEGS, got)]
                    bad = [(leg, w) for leg, w in why if w is not None]
                    if bad:
                        dropped[k] = bad
                        continue
                    n += 1
                    for (leg, _, c), r in zip(LEGS, got):
                        v = r[leg].get(field)
                        vals[c].append(np.nan if v is None else float(v))
                if n:
                    lines.append(f"| {g} | {n} | " + " | ".join(fmt.format(np.mean(vals[c])) for _, _, c in LEGS) + " |")
            lines.append("")
        z = []
        for g, keys in _group_rows(rows):
            for arm in ("hybrid", "hybrid_mp2"):
                zs = [by[(level, k, arm)][arm].get("rms_z") for k in keys if (level, k, arm) in by]
                zs = [v for v in zs if v is not None]
                if zs:
                    z.append(f"| {g} | {arm} | {len(zs)} | {np.sqrt(np.mean(np.square(zs))):.2f} |")
        if z:
            lines += [f"## {level}: bond z rms (error / reported width), pooled over molecules",
                      "| group | arm | n | z rms |", "|---|---|---:|---:|"] + z + [""]
        cost = []
        for g, keys in _group_rows(rows):
            def med(arm, path):
                v = []
                for k in keys:
                    r = by.get((level, k, arm))
                    for p in path:
                        r = None if r is None else r.get(p)
                    if r is not None:
                        v.append(float(r))
                return (np.median(v), len(v)) if v else (None, 0)
            cells = [med("theory", ("theory_seconds", "cpu")), med("hybrid", ("fit_seconds", "cpu")),
                     med("hybrid_mp2", ("fit_seconds", "cpu")), med("hybrid_mp2", ("theory_mp2", "seconds", "cpu")),
                     med("hybrid", ("me_seconds", "me", "cpu")), med("hybrid", ("me_seconds", "me_w", "cpu"))]
            if any(c[0] is not None for c in cells):
                cost.append(f"| {g} | " + " | ".join("-" if c[0] is None else f"{c[0]:.0f} ({c[1]})" for c in cells) + " |")
        if cost:
            lines += [f"## {level}: CPU seconds, median (n); one thread",
                      "| group | theory minimum | hybrid fit | hybrid fit, MP2 targets | MP2 search alone | ME | ME, hybrid's data term |",
                      "|---|---:|---:|---:|---:|---:|---:|"] + cost + [""]
        ran = {k for (lv, k, _a) in by if lv == level}
        partial = {k: v for k, v in dropped.items() if k in ran}
        if partial:
            lines.append(f"Left out at {level}:")
            lines += [f"- {k}: " + "; ".join(f"{leg} ({w})" for leg, w in v) for k, v in sorted(partial.items())]
            lines.append("")
        unrun = sorted(set(sum(GROUPS.values(), [])) - ran)
        if unrun:
            lines += [f"No results yet at {level}: {', '.join(unrun)}", ""]
    cc = [json.loads(p.read_text()) for p in sorted(out_dir.glob("ccsdt_*.json"))]
    cc = [c for c in cc if c.get("cc_basis", "cc-pvtz") == "cc-pvtz"]
    for c in cc:
        if c["provenance"].get("dirty") or (rows and c["provenance"]["commit"] != commit):
            raise SystemExit(f"ccsdt {c['key']}: dirty tree or another commit")
    if cc:
        lines += ["## CCSD(T)(fc)/cc-pVTZ minimum (the expensive rung)",
                  "| molecule | bond RMS, mA | angle RMS, deg | CPU s | B3LYP hybrid bond RMS, mA | B3LYP hybrid fit CPU s |",
                  "|---|---:|---:|---:|---:|---:|"]
        for c in cc:
            hy = by.get(("b3lyp", c["key"], "hybrid"))
            lines.append(f"| {c['key']} | {c['ccsdt']['bond_rms_ma']:.3f} | {c['ccsdt']['angle_rms_deg']:.3f} | "
                         f"{c['total_seconds']['cpu']:.0f} | "
                         + (f"{hy['hybrid']['bond_rms_ma']:.3f} | {hy['fit_seconds']['cpu'] + hy['theory_seconds']['cpu']:.0f} |"
                            if hy else "- | - |"))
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
