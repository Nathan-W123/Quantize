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
    python -I scripts/paper_benchmark.py run <molecule> <hf|b3lyp> <hybrid_bowl|hybrid_mp2_bowl> <ablation_dir>
    python -I scripts/paper_benchmark.py ablation <out_dir> <ablation_dir>

The two *_bowl arms are the ablation (backlog B16): the same fit with
``prior_surface: harmonic``, a fixed quadratic about the tilted surface's
minimum (backend.spectral.harmonic_prior). They run at a later commit into
their own folder, beside reruns of the default arms there as controls;
``ablation`` compares them with the frozen real-surface runs and checks the
controls reproduce those runs.
    python -I scripts/paper_benchmark.py run <molecule> <hf|b3lyp> <theory|hybrid|hybrid_mp2> <partial_dir> <natural|parent>
    python -I scripts/paper_benchmark.py partial <partial_dir>

The last two are the thin-data tables: the same runs on part of a molecule's
isotopologues (DATA_SETS). They go into their own folder; its ``theory`` runs
take no data argument. PAPER_CACHE_DIR, if set, is the engine's opt-in
quantum cache (output.cache_dir), which the data sets of one molecule share;
CPU times are then not a cost, and ``partial`` prints none.

PAPER_EXACT_STEP=1 solves each step within the point group (see exact_step);
every fit records the setting as ``exact_step`` and the tables refuse a mix.
PAPER_ELECTRONIC=1 adds the electronic contribution to the constants through the
optimiser's own option (see electronic_g); recorded as ``electronic_term``, and
a mix is refused too.
A full or thin hybrid run also leaves <name>_inputs.npz: the constants, their
covariance, the surface's gradient and Hessian and the weight it was fitted
with (see fit_inputs), from which other fits to the same data can be made.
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

sys.path.insert(0, str(Path(__file__).resolve().parent))                     # the tables import the figures' module; -I leaves this folder out

ROOT = Path(__file__).resolve().parent.parent
LEVELS = {"hf": ("hf", "6-31g"), "b3lyp": ("b3lyp", "6-31g(d)")}
ARMS = ("theory", "hybrid", "hybrid_mp2", "hybrid_bowl", "hybrid_mp2_bowl")
#: The ablation's arms (backlog B16): the same fit with ``prior_surface:
#: harmonic``, a fixed quadratic about the tilted surface's minimum, against
#: the real-surface arm it shadows. Run at a later commit than the frozen
#: tables, into their own folder; ablation_table checks that commit still
#: reproduces the frozen runs of the default.
BOWL_OF = {"hybrid_bowl": "hybrid", "hybrid_mp2_bowl": "hybrid_mp2"}

#: How much of a molecule's data a run fits. "natural": the parent and every
#: species with exactly one substituted heavy atom and no deuterium, what can be
#: measured without an enriched sample. "parent": the parent alone.
DATA_SETS = ("full", "natural", "parent")
MAIN_ISOTOPE = {"H": 1, "C": 12, "N": 14, "O": 16, "F": 19, "S": 32, "Cl": 35}

#: Score groups. "calibration" are the molecules in the shipped offsets pool
#: (bond_offsets_by_level.json, both levels): their offsets legs are in-sample.
#: Every other group is held out of that pool. "held_out_ten" is T-231's ten;
#: "held_out_three" were added between 2 and 25 December, two of them before the
#: class offsets and the correlated weights became defaults; "flexible" was
#: added for the paper (D-485). "no_equilibrium_reference" are scored against an
#: r_s or effective structure, so their rows are not equilibrium errors; they left
#: the pool with the refit of the offsets against r_e only (D-493).
GROUPS = {
    "held_out_ten": ["aziridine", "acrolein", "pyridine", "oxazole", "furan", "cyclopropanone",
                     "triazole_124", "pyrimidine", "thiazole", "thiophene"],
    "held_out_five": ["formaldehyde", "formic_acid", "ketene", "sulfur_dioxide", "thioformaldehyde"],
    "held_out_three": ["benzene", "maleic_anhydride", "hydrazoic_acid"],
    "flexible": ["dimethyl_ether"],
    "calibration": ["chlorofluoromethane", "ozone", "vinyl_fluoride", "water"],
    "no_equilibrium_reference": ["acetyl_fluoride", "fluoroacetylene", "fluoroethane", "formyl_fluoride",
                                 "isocyanic_acid"],
}
HELD_OUT = [k for g in ("held_out_ten", "held_out_five", "held_out_three", "flexible") for k in GROUPS[g]]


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
    from dev.blind_references import BLIND_SET            # the blind test's six (D-516): runnable, in no group and no table here
    from dev.validation_references import VALIDATION_SET
    pool = {m.key: m for m in [*aub.benchmark_pool(), *VALIDATION_SET, *BLIND_SET]}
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


def data_subset(elems, isos: list, which: str) -> list:
    """The isotopologues of ``isos`` (isotopologue_inputs) in a DATA_SETS set."""
    if which not in DATA_SETS:
        raise ValueError(f"data set must be one of {', '.join(DATA_SETS)}; got {which!r}")
    if which == "full":
        return isos
    keep, parents = [], 0
    for it in isos:
        sub = [e for e, m in zip(elems, it["masses"], strict=True) if round(float(m)) != MAIN_ISOTOPE[e]]
        parents += not sub
        if not sub or (which == "natural" and len(sub) == 1 and sub != ["H"]):
            keep.append(it)
    if parents != 1:
        raise ValueError(f"data set {which!r} needs the parent's constants once; this molecule has them "
                         f"{parents} times")
    return keep


def warning_lines(log: str, limit: int = 40) -> list:
    """The log's WARNING and fallback lines, at most ``limit``."""
    keep = [ln.strip() for ln in log.splitlines()
            if "WARNING" in ln or "falling back" in ln or "untilted" in ln or "failed" in ln]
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


def exact_step() -> bool:
    """PAPER_EXACT_STEP=1: the fit's step is solved within the point group
    (optimizer.symmetric_subspace_step, off by default in the engine), so that
    a fit with symmetry-breaking isotopologues ends at the minimum of its own
    objective instead of up to 0.7 mA short of it (D-479, D-480)."""
    v = os.environ.get("PAPER_EXACT_STEP", "")
    if v not in ("", "0", "1"):
        raise ValueError(f"PAPER_EXACT_STEP is 0 or 1, not {v!r}")
    return v == "1"


def electronic_g(mol, isos: list) -> dict | None:
    """PAPER_ELECTRONIC=1: the molecule's rotational g tensors per species,
    {name: {"A": g_aa, ...}}, from docs/paper/electronic_g.json
    (scripts/paper_electronic_g.py). The optimiser then adds -(m_e/m_p) g B0 to
    each constant (correction_elec, off by default in the engine), as the
    published structures do. It gets no width of its own: where g is measured,
    the computed one is off by at most 0.01% of a constant, a tenth of the 0.1%
    floor. A species without a tensor stops the run: with correction_elec alone
    the engine would leave its term out."""
    v = os.environ.get("PAPER_ELECTRONIC", "")
    if v not in ("", "0", "1"):
        raise ValueError(f"PAPER_ELECTRONIC is 0 or 1, not {v!r}")
    if v != "1":
        return None
    table = json.loads((ROOT / "docs" / "paper" / "electronic_g.json").read_text()).get(mol.key)
    out = {}
    for it in isos:
        row = dict(zip("ABC", (table or {}).get(it["name"], [None] * 3)))
        if any(row[c] is None for c in it["components"]):
            raise SystemExit(f"{mol.key}: no g tensor for {it['name']} in docs/paper/electronic_g.json")
        out[it["name"]] = {c: float(row[c]) for c in it["components"]}
    return out


def electronic_cost(by: dict, level: str, key: str) -> float:
    """CPU seconds the electronic term adds to every fit of the constants: the g tensors, timed on their own
    (docs/paper/electronic_g.json), and at HF also the B3LYP minimum they are computed at. nan if not timed; 0 without the term."""
    if not (by.get((level, key, "hybrid")) or {}).get("electronic_term"):
        return 0.0
    g = json.loads((ROOT / "docs" / "paper" / "electronic_g.json").read_text()).get("_seconds", {}).get(key, float("nan"))
    return float(g) + (0.0 if level == "b3lyp" else float(((by.get(("b3lyp", key, "theory")) or {}).get("theory_seconds") or {}).get("cpu", "nan")))


def run_hybrid(mol, method, basis, start, isos, mp2: bool, run_dir: Path, surface: str = "real",
               cache_dir=None, g: dict | None = None) -> dict:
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
        if g:       # per species, which a run config cannot state
            k.update(correction_elec=True, correction_g_tensor=g, correction_sigma_elec_fraction=0.0)
        init0(self, *a, **k)
        opts.append(self)

    cfg = {"name": f"paper_{mol.key}", "elements": list(mol.elems),
           "geometry": {"method": "coords", "coords_angstrom": np.asarray(start).tolist()},
           "isotopologues": isos,
           "quantum": {"backend": "pyscf_hf", "method": method, "basis": basis},
           "rovibrational_corrections": {"harmonic_from_hessian": True, "anharmonic_from_hessian": True},
           "preset": "BALANCED",
           "output": {"artifacts": False}}
    if cache_dir:
        cfg["output"]["cache_dir"] = str(Path(cache_dir).resolve())
    if mp2:
        cfg["bond_targets"] = "mp2"
    if surface != "real":
        cfg["prior_surface"] = surface
    if exact_step():
        cfg["optimizer"] = {"symmetric_subspace_step": True}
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
    return {"res": res, "coords": x, "searches": searches, "log": buf.getvalue(), "starts": starts,
            "best_opt": pick_optimizer(opts, best), "preset": cfg["preset"]}


def pick_optimizer(opts, best):
    """The optimizer whose fit is ``best`` (multistart returns that
    optimizer's own history list), or None. A refit that failed, or a start
    that was not the best, never matches."""
    hist = best.get("history")
    mine = [o for o in opts if hist is not None and getattr(o, "history", None) is hist]
    return mine[-1] if mine else None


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


def fit_inputs(opt, theory_coords, bond_offsets: dict | None = None) -> dict:
    """Everything the hybrid's best fit was built from, as plain arrays, so that
    any other least-squares treatment of the same data (another prior, no prior,
    another floor) can be done later without repeating the quantum work.

    constants: one row per fitted constant, in the order of ``cov_mhz2``: the
    species (row of ``masses``), the axis (0, 1, 2 for A, B, C), the value the
    engine takes as observed (its corrections already added, so the same as the
    target, not the measured B0), the target, how much of it is the electronic
    contribution, and the parts of its uncertainty. The energy is
    the fit's own (tilted) surface: its gradient at ``coords_gradient`` and
    Hessian at ``coords_hessian``, in Hartree and bohr; ``alpha`` per Hartree."""
    spec = opt.spectral
    parts = spec.constant_error_parts()
    built = spec.weighting_covariance()
    cov = np.diag(np.asarray(parts["sig_eff"], dtype=float) ** 2) if built is None else built[0]
    isos = spec.isotopologues
    raw = [iso.get("sigma_measurement_constants") for iso in isos]
    raw = [iso["sigma_constants"] if s is None else s for s, iso in zip(raw, isos)]
    cat = lambda f: np.concatenate([np.asarray(f(iso), dtype=float).ravel() for iso in isos])  # noqa: E731
    bo = bond_offsets or {}
    tilted = bool(bo.get("applied"))
    elec = {(t.isotopologue_label, int(t.component_index)): sum(r.delta_mhz for r in t.correction_records if r.method == "elec")
            for t in opt._corrected_targets or []}
    rho, q = spec.correlated_weighting or (np.nan, None)
    x = np.asarray(opt.coords, dtype=float)
    return {
        "coords_answer": x, "coords_theory": np.asarray(theory_coords, dtype=float),
        "coords_tilted_minimum": np.asarray(bo["minimum_ang"] if tilted else theory_coords, dtype=float),
        "masses": np.array([np.asarray(iso["masses"], dtype=float) for iso in isos]),
        "constant_species": np.asarray(parts["iso"], dtype=int), "constant_axis": np.asarray(parts["comp"], dtype=int),
        "observed_mhz": cat(lambda iso: iso["obs_constants"]), "target_mhz": cat(spec._be_target),
        "electronic_mhz": np.array([elec.get((str(isos[int(i)]["name"]), int(a)), 0.0)
                                    for i, a in zip(parts["iso"], parts["comp"])], dtype=float),
        "sigma_stated_mhz": np.concatenate([np.asarray(s, dtype=float).ravel() for s in raw]),
        "sigma_independent_mhz": np.asarray(parts["sig_meas"], dtype=float),
        "sigma_correction_mhz": np.asarray(parts["s_corr"], dtype=float),
        "sigma_effective_mhz": np.asarray(parts["sig_eff"], dtype=float),
        "cov_mhz2": np.asarray(cov, dtype=float), "whitened": np.array(built is not None),
        "rho": np.array(float(rho)), "axis_correlation": np.eye(3) if q is None else np.asarray(q, dtype=float),
        "alpha_per_ha": np.array(float(opt.quantum_prior_weight())),
        "sigma_x_ang": np.array(float(opt.optimizer.quantum_prior_sigma_ang)),
        "coords_gradient": np.asarray(opt._orca_ref_coords, dtype=float),
        "gradient_ha_per_bohr": np.asarray(opt.quantum._gradient_bohr, dtype=float).ravel(),
        "coords_hessian": np.asarray(opt._hessian_ref_coords, dtype=float),
        "hessian_ha_per_bohr2": np.asarray(opt.quantum._hessian_bohr, dtype=float),
        "prior_bond_rows": np.asarray(opt.optimizer.prior_bond_rows, dtype=float),
        "tilt_pairs": np.array([r["pair"] for r in bo["bonds"]] if tilted else [], dtype=int).reshape(-1, 2),
        "tilt_targets_ang": np.array([r["target_ang"] for r in bo["bonds"]] if tilted else [], dtype=float),
        "tilt_ha_per_bohr": np.array(bo["tau_ha_per_bohr"] if tilted else [], dtype=float),
    }


def mp2_minimum(searches):
    """The last converged reference search (the one the tilt used), or None."""
    conv = [s for s in searches if s.get("converged")]
    return conv[-1] if conv else None


def end_provenance() -> dict:
    return {"commit": _git("rev-parse", "HEAD"), "dirty": provenance()["dirty"],
            "load_average": list(os.getloadavg())}


def run(key: str, level: str, arm: str, out_dir: Path, data: str = "full") -> dict:
    assert level in LEVELS and arm in ARMS and data in DATA_SETS, (level, arm, data)
    if data != "full" and arm not in ("hybrid", "hybrid_mp2"):
        raise ValueError(f"arm {arm} does not take a data set")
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
        isos = data_subset(mol.elems, isotopologue_inputs(mol), data)
        out["data"] = data
        out["data_species"] = [it["name"] for it in isos]
        out["xh_bonds"] = sorted(n for n, pairs in mol.bonds.items()
                                 if any("H" in (mol.elems[i], mol.elems[j]) for i, j in pairs))
        cache = os.environ.get("PAPER_CACHE_DIR") or None
        out["quantum_cache"] = cache is not None
        out["exact_step"] = exact_step()
        g = electronic_g(mol, isos)
        out["electronic_term"] = g is not None
        root = Path(os.environ.get("PAPER_RUN_ROOT") or (out_dir / "work"))
        w1, c1 = time.time(), _cpu_seconds()
        base = BOWL_OF.get(arm, arm)
        h = run_hybrid(mol, method, basis, th, isos, mp2=(base == "hybrid_mp2"),
                       run_dir=root / f"{level}_{key}_{arm}{'' if data == 'full' else '_' + data}_{os.getpid()}",
                       surface="harmonic" if arm in BOWL_OF else "real", cache_dir=cache, g=g)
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
        hr = best.get("hessian_refresh")
        out["run"] = {"preset": h["preset"], "starts": h["starts"], "best_start": best.get("idx"),
                      "n_iterations": best.get("n_iterations"),
                      "hessian_refreshed": isinstance(hr, dict) and "error" not in hr,
                      "hessian_refresh": {k: v for k, v in hr.items() if not isinstance(v, (list, np.ndarray))}
                      if isinstance(hr, dict) else hr,
                      "warnings": warning_lines(h["log"])}
        if arm in BOWL_OF:
            ps = best.get("prior_surface")
            out["prior_surface"] = ({k: v for k, v in ps.items() if not isinstance(v, (list, np.ndarray))}
                                    if isinstance(ps, dict) else ps)
            if base == "hybrid_mp2":
                out["mp2_searches"] = [{"converged": bool(s.get("converged")), "wall": s["wall_s"],
                                        "cpu": s["cpu_s"], "gradient_calls": s.get("gradient_calls")}
                                       for s in h["searches"]]
            return _finish(out, out_dir, level, key, arm, w0, c0)
        tg = me_targets(best)
        out["me_n_constants"] = len(tg)
        sig = float(aub.SIGMA_X_ANG)
        out["me_sigma_p_ang"] = sig
        bo_opt = h["best_opt"]
        rows_fn = inputs = None
        if bo_opt is not None:
            rows_fn = hybrid_data_rows(bo_opt)
            out["me_w_chi2_at_answer"] = float(np.sum(np.square(rows_fn(x))))
            inputs = fit_inputs(bo_opt, th, best.get("bond_offsets"))
        out["me_w_available"] = rows_fn is not None
        me_cost = {}
        pre = "" if arm == "hybrid" else "_mp2"
        if arm == "hybrid":
            out["theory_offsets"] = score_bond_centres(mol, centres)
            if tg:
                xr, me_cost["me_raw"] = _timed(me_fit, mol, tg, th, sig)
                out["me_raw"] = score_coords(mol, xr)
        else:
            # The MP2 targets themselves: a minimum read from the cache is not
            # searched for, so theory_mp2 can be missing where these are not.
            out["targets_mp2"] = score_bond_centres(mol, centres)
            s = mp2_minimum(h["searches"])
            if s is not None:
                xm = np.asarray(s["coords_ang"], dtype=float)
                out["theory_mp2"] = dict(score_coords(mol, xm), coords=xm.tolist(),
                                         seconds={"wall": float(s["wall_s"]), "cpu": float(s["cpu_s"])},
                                         gradient_calls=int(s["gradient_calls"]))
            out["mp2_searches"] = [{"converged": bool(s.get("converged")), "wall": s["wall_s"], "cpu": s["cpu_s"],
                                    "gradient_calls": s.get("gradient_calls")} for s in h["searches"]]
        if tg:
            xe, me_cost["me" + pre] = _timed(me_fit, mol, tg, th, sig, centres=centres)
            out["me" + pre] = score_coords(mol, xe)
        if rows_fn is not None:
            xw, me_cost["me_w" + pre] = _timed(me_fit, mol, tg, th, sig, centres=centres, data_rows=rows_fn)
            out["me_w" + pre] = score_coords(mol, xw)
        out["me_seconds"] = me_cost
        return _finish(out, out_dir, level, key, arm, w0, c0, inputs=inputs)
    return _finish(out, out_dir, level, key, arm, w0, c0)


def _finish(out, out_dir, level, key, arm, w0, c0, inputs=None):
    out["total_seconds"] = {"wall": time.time() - w0, "cpu": _cpu_seconds() - c0}
    out["provenance_end"] = end_provenance()
    out_dir.mkdir(parents=True, exist_ok=True)
    # A thin or cached run never takes the name of a full, uncached one.
    plain = out.get("data", "full") == "full" and not out.get("quantum_cache")
    p = out_dir / f"{level}_{key}_{arm}{'' if plain else '_' + out['data']}.json"
    if inputs is not None:
        out["fit_inputs"] = p.stem + "_inputs.npz"
        tmp = out_dir / f"{p.stem}_inputs.tmp{os.getpid()}.npz"
        np.savez_compressed(tmp, **inputs)
        os.replace(tmp, out_dir / out["fit_inputs"])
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
    base = BOWL_OF.get(r["arm"], r["arm"])
    if r["arm"] in BOWL_OF and (r.get("prior_surface") or {}).get("surface") != "harmonic":
        return "the fixed quadratic was not used"
    if leg in ("theory", "hybrid", "hybrid_bowl"):
        return None
    tilt = r.get("tilt") or {}
    if base == "hybrid" and leg != "me_raw" and not tilt.get("applied"):
        return f"tilt not applied ({tilt.get('reason')})"
    if base == "hybrid_mp2":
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
        if prov.get("commit") in (None, "", "unknown") or not end:
            raise SystemExit(f"{r['level']} {r['key']} {r['arm']}: no commit recorded at the start or the end")
        if prov.get("dirty") or end.get("dirty"):
            raise SystemExit(f"{r['level']} {r['key']} {r['arm']} ran on a dirty tree")
        if end and end.get("commit") != prov.get("commit"):
            raise SystemExit(f"{r['level']} {r['key']} {r['arm']}: the commit changed during the run")
    commits = {r["provenance"]["commit"] for r in rows}
    if len(commits) > 1:
        raise SystemExit(f"results come from more than one commit: {sorted(commits)}")
    if len({bool(r["exact_step"]) for r in rows if "exact_step" in r}) > 1:
        raise SystemExit("results mix runs with and without PAPER_EXACT_STEP")
    if len({bool(r.get("electronic_term")) for r in rows if "exact_step" in r}) > 1:
        raise SystemExit("results mix runs with and without PAPER_ELECTRONIC")
    return rows


def _group_rows(rows):
    seen = set(sum(GROUPS.values(), []))
    extra = sorted({r["key"] for r in rows} - seen)
    return list(GROUPS.items()) + ([("other", extra)] if extra else []) + [("all held out", HELD_OUT)]


def load_ccsdt(out_dir: Path, commit: str | None) -> list:
    """The cost ladder's cc-pVTZ results (small-basis test rungs skipped),
    refused on a dirty tree, a commit that changed during the run, or a
    commit other than ``commit`` (the benchmark's), or than each other's."""
    cc = [json.loads(p.read_text()) for p in sorted(out_dir.glob("ccsdt_*.json"))]
    cc = [c for c in cc if c.get("cc_basis", "cc-pvtz") == "cc-pvtz"]
    for c in cc:
        prov, end = c["provenance"], c.get("provenance_end") or {}
        if prov.get("dirty") or end.get("dirty") or end.get("commit") != prov.get("commit"):
            raise SystemExit(f"ccsdt {c['key']}: dirty tree, or the commit changed during the run")
    commits = {c["provenance"]["commit"] for c in cc} | ({commit} if commit else set())
    if len(commits) > 1:
        raise SystemExit(f"ccsdt results and benchmark results come from more than one commit: {sorted(commits)}")
    return cc


def complete_keys(by: dict, level: str, keys) -> tuple[list, dict]:
    """The molecules of ``keys`` with every leg valid at ``level``, and the
    reasons the others are left out."""
    ok, dropped = [], {}
    for k in keys:
        bad = [(leg, w) for leg, arm, _ in LEGS if (w := leg_status(by.get((level, k, arm)), leg)) is not None]
        if bad:
            dropped[k] = bad
        else:
            ok.append(k)
    return ok, dropped


def _fmt(v, fmt="{:.3f}"):
    return "-" if v is None or not np.isfinite(v) else fmt.format(v)


def load_full_results(out_dir: Path) -> list:
    """load_results, refusing thin-data and cached runs: they would replace the
    full ones, and a cached run's CPU time is not a cost."""
    rows = load_results(out_dir)
    odd = sorted({f"{r['level']} {r['key']} {r['arm']}" for r in rows
                  if r.get("data", "full") != "full" or r.get("quantum_cache")})
    if odd:
        raise SystemExit(f"{out_dir}: not full-data, uncached runs (their tables are 'partial'): {', '.join(odd)}")
    return rows


def table(out_dir: Path) -> str:
    rows = load_full_results(out_dir)
    commit = rows[0]["provenance"]["commit"] if rows else None
    by = {(r["level"], r["key"], r["arm"]): r for r in rows}
    lines = [f"commit {commit or '-'}. Every table counts only the molecules that have every leg; the others, "
             "and why, are listed under each level.", ""]
    for level in LEVELS:
        if not any(k[0] == level for k in by):
            continue
        groups = [(g, *complete_keys(by, level, keys)) for g, keys in _group_rows(rows)]
        dropped = {k: v for _, _, d in groups for k, v in d.items()}
        for title, field in (("bond RMS, mA", "bond_rms_ma"), ("angle RMS, deg", "angle_rms_deg")):
            lines += [f"## {level}: {title}", "| group | n | " + " | ".join(c for _, _, c in LEGS) + " |",
                      "|---|---:|" + "---:|" * len(LEGS)]
            for g, ok, _ in groups:
                if not ok:
                    continue
                cells = []
                for leg, arm, _ in LEGS:
                    v = [by[(level, k, arm)][leg].get(field) for k in ok]
                    v = [float(x) for x in v if x is not None]
                    cells.append(_fmt(np.mean(v) if v else None))
                lines.append(f"| {g} | {len(ok)} | " + " | ".join(cells) + " |")
            lines.append("")
        z = []
        for g, ok, _ in groups:
            for arm in ("hybrid", "hybrid_mp2"):
                import paper_figures as pf             # it imports this module
                zs = pf.bond_z(by, ok, level, arm)
                if len(zs):
                    z.append(f"| {g} | {arm} | {len(zs)} | {np.sqrt(np.mean(np.square(zs))):.2f} |")
        if z:
            lines += [f"## {level}: bond z rms (error / reported width), over the distinct bonds of every molecule",
                      "| group | arm | bonds | z rms |", "|---|---|---:|---:|"] + z + [""]
        cost = []
        for g, ok, _ in groups:
            if not ok:
                continue

            def med(arm, path):
                v = []
                for k in ok:
                    r = by[(level, k, arm)]
                    for p in path:
                        r = None if r is None else r.get(p)
                    if r is not None:
                        v.append(float(r))
                return np.median(v) if v else None
            cells = [med("theory", ("theory_seconds", "cpu")), med("hybrid", ("fit_seconds", "cpu")),
                     med("hybrid_mp2", ("fit_seconds", "cpu")), med("hybrid_mp2", ("theory_mp2", "seconds", "cpu")),
                     med("hybrid", ("me_seconds", "me", "cpu")), med("hybrid", ("me_seconds", "me_w", "cpu")),
                     float(np.median([electronic_cost(by, level, k) for k in ok]))]
            cost.append(f"| {g} | {len(ok)} | " + " | ".join(_fmt(c, "{:.1f}") for c in cells) + " |")
        if cost:
            lines += [f"## {level}: CPU seconds, median over the molecules; one thread",
                      "| group | n | theory minimum | hybrid fit | hybrid fit, MP2 targets | MP2 search alone | ME | "
                      "ME, hybrid's data term | electronic term |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"] + cost + [""]
        ran = {k for (lv, k, _a) in by if lv == level}
        partial = {k: v for k, v in dropped.items() if k in ran}
        if partial:
            lines.append(f"Left out at {level}:")
            lines += [f"- {k}: " + "; ".join(f"{leg} ({w})" for leg, w in v) for k, v in sorted(partial.items())]
            lines.append("")
        unrun = sorted(set(sum(GROUPS.values(), [])) - ran)
        if unrun:
            lines += [f"No results yet at {level}: {', '.join(unrun)}", ""]
    cc = load_ccsdt(out_dir, commit)
    if cc:
        lines += ["## CCSD(T)(fc)/cc-pVTZ minimum (the expensive rung)",
                  "| molecule | bond RMS, mA | angle RMS, deg | CPU s | B3LYP hybrid bond RMS, mA | "
                  "B3LYP theory + hybrid fit CPU s |", "|---|---:|---:|---:|---:|---:|"]
        for c in cc:
            hy = by.get(("b3lyp", c["key"], "hybrid"))
            good = hy is not None and leg_status(hy, "hybrid") is None and c["ccsdt"].get("converged")
            lines.append(f"| {c['key']} | {c['ccsdt']['bond_rms_ma']:.3f}{'' if c['ccsdt'].get('converged') else ' (not converged)'} | "
                         f"{c['ccsdt']['angle_rms_deg']:.3f} | {c['total_seconds']['cpu']:.0f} | "
                         + (f"{hy['hybrid']['bond_rms_ma']:.3f} | {_fmt(hy['fit_seconds']['cpu'] + hy['theory_seconds']['cpu'] + electronic_cost(by, 'b3lyp', c['key']), '{:.0f}')} |"
                            if good else "- | - |"))
        lines.append("")
    return "\n".join(lines)


def _tilt_key(r):
    tilt = r.get("tilt") or {}
    return (bool(tilt.get("applied")), tilt.get("targets"), tilt.get("fallback_from") is not None)


def ablation_table(frozen_dir: Path, ablation_dir: Path) -> str:
    """The fixed quadratic against the real surface (backlog B16), per level
    and group: the frozen real-surface runs (``frozen_dir``) beside the bowl
    runs (``ablation_dir``, one later commit). A molecule counts only when both
    are valid and set up the same tilt. Runs of the default arms in
    ``ablation_dir`` are controls: they must reproduce the frozen runs, so the
    later commit changed nothing but the switch."""
    frozen, abl = load_full_results(frozen_dir), load_full_results(ablation_dir)
    c0 = frozen[0]["provenance"]["commit"] if frozen else None
    c1 = abl[0]["provenance"]["commit"] if abl else None
    fby = {(r["level"], r["key"], r["arm"]): r for r in frozen}
    aby = {(r["level"], r["key"], r["arm"]): r for r in abl}
    lines = [f"Real surface: commit {c0 or '-'}. Fixed quadratic: commit {c1 or '-'}."]
    if c0 and c1 and c0 != c1:
        changed = [f for f in _git("diff", "--name-only", f"{c0}..{c1}", "--", ".github", "runner").split() if f]
        lines.append("Engine files changed between them: " + (", ".join(changed) or "none") + ".")
    ctrl, unusable = [], []
    for k, r in sorted(aby.items()):
        if k[2] not in BOWL_OF.values():
            continue
        if k not in fby or not r.get(k[2]) or not fby[k].get(k[2]):
            unusable.append("/".join(k) + (" (no frozen run)" if k not in fby else
                                           " (failed at the later commit)" if not r.get(k[2]) else
                                           " (failed in the frozen runs)"))
        else:
            a = np.asarray(r[k[2]]["coords"], dtype=float)
            b = np.asarray(fby[k][k[2]]["coords"], dtype=float)
            ctrl.append((k, float(np.abs(a - b).max()) if a.shape == b.shape else float("inf")))
    if ctrl:
        worst = max(d for _, d in ctrl)
        lines.append(f"Controls: the default rerun at {c1 or '-'} on {len(ctrl)} runs; the largest coordinate "
                     f"difference from the frozen runs is {worst:.1e} A.")
        if worst > 1e-6:
            lines.append("WARNING: the later commit does not reproduce the default: "
                         + ", ".join(f"{'/'.join(k)} {d:.1e} A" for k, d in ctrl if d > 1e-6))
    else:
        lines.append("Controls: none usable, so nothing shows the later commit reproduces the default.")
    if unusable:
        lines.append("WARNING: controls that could not be compared: " + ", ".join(unusable))
    lines.append("")
    for level in LEVELS:
        for real, bowl in (("hybrid", "hybrid_bowl"), ("hybrid_mp2", "hybrid_mp2_bowl")):
            if not any(k[0] == level and k[2] == bowl for k in aby):
                continue
            left, body = {}, []
            for g, keys in _group_rows(frozen + abl):
                ok = []
                for k in keys:
                    fr, ab = fby.get((level, k, real)), aby.get((level, k, bowl))
                    why = leg_status(fr, real) or leg_status(ab, bowl)
                    if why is None and _tilt_key(fr) != _tilt_key(ab):
                        why = "the two runs set up different tilts"
                    if why is None:
                        ok.append((fr, ab))
                    elif ab is not None or fr is not None:
                        left[k] = why
                if not ok:
                    continue

                def mean(rs, arm, field):
                    return float(np.mean([r[arm][field] for r in rs]))
                fr_, ab_ = [p[0] for p in ok], [p[1] for p in ok]
                dmax = max(abs(a[bowl]["bond_rms_ma"] - f[real]["bond_rms_ma"]) for f, a in ok)
                z = [np.sqrt(np.mean(np.square([r[arm].get("rms_z") for r in rs if r[arm].get("rms_z") is not None])))
                     if any(r[arm].get("rms_z") is not None for r in rs) else float("nan")
                     for rs, arm in ((fr_, real), (ab_, bowl))]
                cpu = [float(np.median([r["fit_seconds"]["cpu"] for r in rs])) for rs in (fr_, ab_)]
                body.append(f"| {g} | {len(ok)} | {mean(fr_, real, 'bond_rms_ma'):.3f} | "
                            f"{mean(ab_, bowl, 'bond_rms_ma'):.3f} | {dmax:.3f} | "
                            f"{mean(fr_, real, 'angle_rms_deg'):.3f} | {mean(ab_, bowl, 'angle_rms_deg'):.3f} | "
                            f"{_fmt(z[0], '{:.2f}')} | {_fmt(z[1], '{:.2f}')} | {cpu[0]:.0f} | {cpu[1]:.0f} |")
            if body:
                lines += [f"## {level}: {real}, real surface against the fixed quadratic",
                          "| group | n | bond RMS real, mA | bond RMS fixed, mA | largest change in a molecule's bond RMS, mA | "
                          "angle RMS real, deg | angle RMS fixed, deg | z rms real | z rms fixed | "
                          "fit CPU real, s | fit CPU fixed, s |",
                          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"] + body + [""]
            if left:
                lines.append(f"Left out ({level}, {real}):")
                lines += [f"- {k}: {w}" for k, w in sorted(left.items())]
                lines.append("")
    return "\n".join(lines)


#: The thin-data tables' legs. The MP2 targets stand in for theory_mp2, which a
#: run that read the minimum from the shared cache does not have.
PARTIAL_LEGS = [("targets_mp2", "hybrid_mp2", "MP2 targets") if x[0] == "theory_mp2" else x
                for x in LEGS if x[0] != "me_raw"]
#: What each hybrid is measured against there: (arm, its name, baseline leg, its name).
PARTIAL_PAIRS = [("hybrid", "offsets", "me_w", "ME, hybrid's data term"),
                 ("hybrid", "offsets", "theory_offsets", "theory+offsets"),
                 ("hybrid_mp2", "MP2", "me_w_mp2", "ME, hybrid's data term"),
                 ("hybrid_mp2", "MP2", "targets_mp2", "MP2 targets")]


def _split_rms(errs: dict, xh) -> dict:
    """RMS bond error over all named bonds, those to H, and the rest."""
    xh = set(xh)
    pick = {"all": list(errs.values()), "xh": [v for n, v in errs.items() if n in xh],
            "heavy": [v for n, v in errs.items() if n not in xh]}
    return {k: float(np.sqrt(np.mean(np.square(v)))) if v else None for k, v in pick.items()}


def partial_table(partial_dir: Path) -> str:
    """The thin-data tables (D-494): held-out mean bond errors per level and data
    set. A molecule counts at a level only when every leg of every data set in the
    folder is valid there, so the columns and the sets compare the same molecules."""
    rows = load_results(partial_dir)
    bowl = sorted({f"{r['level']} {r['key']} {r['arm']}" for r in rows if r["arm"] in BOWL_OF})
    if bowl:
        raise SystemExit(f"ablation runs do not belong in the thin-data folder: {', '.join(bowl)}")
    by = {(r["level"], r["key"], r["arm"], "full" if r["arm"] == "theory" else r.get("data", "full")): r
          for r in rows}
    commit = rows[0]["provenance"]["commit"] if rows else "-"
    lines = [f"commit {commit}. Thin data, held-out molecules: 'natural' is the parent and its singly "
             "substituted heavy-atom species, 'parent' the parent alone. The quantum work is shared "
             "between data sets, so no times are given.", ""]
    other = sorted({r["key"] for r in rows} - set(HELD_OUT))
    if other:
        lines += [f"Not counted (not held out): {', '.join(other)}.", ""]
    for level in LEVELS:
        sets = [d for d in DATA_SETS if any(k[0] == level and k[2] != "theory" and k[3] == d for k in by)]
        if not sets:
            continue
        ok, dropped = [], {}
        for key in HELD_OUT:
            bad = [f"{d}: {leg} ({w})" for d in sets for leg, arm, _ in PARTIAL_LEGS
                   if (w := leg_status(by.get((level, key, arm, "full" if arm == "theory" else d)), leg))]
            if bad:
                dropped[key] = bad
            else:
                ok.append(key)
        if ok:
            for part, title in (("all", "all bonds"), ("heavy", "bonds between heavy atoms"), ("xh", "bonds to H")):
                lines += [f"## {level}: mean bond RMS, mA, {title}",
                          "| data | n | " + " | ".join(c for _, _, c in PARTIAL_LEGS) + " |",
                          "|---|---:|" + "---:|" * len(PARTIAL_LEGS)]
                for d in sets:
                    cells, n = [], 0
                    for leg, arm, _ in PARTIAL_LEGS:
                        v = []
                        for key in ok:
                            r = by[(level, key, arm, "full" if arm == "theory" else d)]
                            xh = by[(level, key, "hybrid", d)]["xh_bonds"]
                            s = _split_rms(r[leg]["bond_err_ma"], xh)[part]
                            if s is not None:
                                v.append(s)
                        cells.append(_fmt(np.mean(v) if v else None))
                        n = len(v)
                    lines.append(f"| {d} | {n} | " + " | ".join(cells) + " |")
                lines.append("")
            lines += [f"## {level}: the hybrid against each baseline, all bonds",
                      "| data | targets | against | n | hybrid better | mean difference, mA | standard error |",
                      "|---|---|---|---:|---:|---:|---:|"]
            for d in sets:
                for arm, name, base, bname in PARTIAL_PAIRS:
                    rs = [by[(level, key, arm, d)] for key in ok]
                    diff = np.array([r[arm]["bond_rms_ma"] - r[base]["bond_rms_ma"] for r in rs])
                    se = np.std(diff, ddof=1) / np.sqrt(len(diff)) if len(diff) > 1 else float("nan")
                    lines.append(f"| {d} | {name} | {bname} | {len(diff)} | {int((diff < 0).sum())} | "
                                 f"{diff.mean():+.3f} | {_fmt(se)} |")
            lines += ["", f"## {level}: the hybrid's bond z rms (error / reported width), over the distinct bonds of every molecule",
                      "| data | targets | bonds | z rms |", "|---|---|---:|---:|"]
            import paper_figures as pf                     # it imports this module
            for d in sets:
                rows_d = {(lv, k, a): r for (lv, k, a, q), r in by.items() if q == d}
                for arm, name in (("hybrid", "offsets"), ("hybrid_mp2", "MP2")):
                    zs = pf.bond_z(rows_d, ok, level, arm)
                    lines.append(f"| {d} | {name} | {len(zs)} | "
                                 f"{_fmt(np.sqrt(np.mean(np.square(zs))) if len(zs) else None, '{:.2f}')} |")
            lines.append("")
        if dropped:
            lines.append(f"Left out at {level}:")
            lines += [f"- {k}: " + "; ".join(v) for k, v in sorted(dropped.items())] + [""]
    return "\n".join(lines)


def main(argv) -> None:
    if len(argv) >= 2 and argv[1] == "run" and len(argv) in (6, 7):
        r = run(argv[2], argv[3], argv[4], Path(argv[5]), *argv[6:])
        leg = r.get(r["arm"]) or {}
        print(f"RESULT {r['level']} {r['key']} {r['arm']}: bond {leg.get('bond_rms_ma', float('nan')):.3f} mA, "
              f"{r['total_seconds']['wall']:.0f} s wall, {r['total_seconds']['cpu']:.0f} s cpu")
    elif len(argv) == 3 and argv[1] == "table":
        print(table(Path(argv[2])))
    elif len(argv) == 3 and argv[1] == "partial":
        print(partial_table(Path(argv[2])))
    elif len(argv) == 4 and argv[1] == "ablation":
        print(ablation_table(Path(argv[2]), Path(argv[3])))
    elif len(argv) == 2 and argv[1] == "molecules":
        _, _, aub = _setup("hf")
        print(" ".join(sorted(molecule_pool(aub))))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(list(sys.argv))
