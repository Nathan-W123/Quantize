from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from datetime import UTC, datetime

from paths import ensure_repo_paths

_ROOT = ensure_repo_paths(Path(__file__).resolve().parent)

from dev.benchmarks.conformer_suite import (
    attach_comparison as attach_conformer_comparison,
    compare_to_baseline as compare_conformer_to_baseline,
    default_baseline_path as conformer_default_baseline_path,
    default_history_dir as conformer_default_history_dir,
    default_output_path as conformer_default_output_path,
    load_baseline as load_conformer_baseline,
    render_text_summary as render_conformer_summary,
    run_conformer_benchmark_suite,
    write_history_snapshot as write_conformer_history_snapshot,
    write_result as write_conformer_result,
)
from dev.benchmarks.lam_suite import (
    attach_comparison as attach_lam_comparison,
    compare_to_baseline as compare_lam_to_baseline,
    default_baseline_path as lam_default_baseline_path,
    default_history_dir as lam_default_history_dir,
    default_output_path as lam_default_output_path,
    load_baseline as load_lam_baseline,
    render_text_summary as render_lam_summary,
    run_lam_benchmark_suite,
    write_history_snapshot as write_lam_history_snapshot,
    write_result as write_lam_result,
)
from runner.run_from_config import main as run_from_config_main
from backend.symmetry import StatedGroupPlacementError
from runner.usability import (ConfigError, load_config, rebuild_report_from_run_dir, stated_group_check,
                              validate_config)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _print_config_summary(cfg: dict) -> None:
    mode = str(cfg.get("coordinate_mode", "internal"))
    q = cfg.get("quantum", {}) or {}
    backend = str(q.get("backend", "orca"))
    name = str(cfg.get("name", cfg.get("molecule", "run")))
    n_iso = len(cfg.get("isotopologues", []) or [])
    elems = cfg.get("elements", []) or []
    print("\nConfig Summary")
    print("-" * 60)
    print(f"  Name             : {name}")
    print(f"  Schema version   : {cfg.get('schema_version', 'n/a')}")
    print(f"  Coordinate mode  : {mode}")
    print(f"  Quantum backend  : {backend}")
    print(f"  Elements         : {len(elems)} atoms")
    print(f"  Isotopologues    : {n_iso}")
    print(f"  Preset           : {cfg.get('preset', 'BALANCED')}")
    print("-" * 60)


def _json_safe(v):
    """Strict JSON: numpy as plain numbers, NaN and infinity as null (json
    wrote a bare NaN, which strict parsers reject), anything else as text."""
    import math
    try:
        import numpy as _np
        if isinstance(v, _np.ndarray):
            return _json_safe(v.tolist())
        if isinstance(v, (_np.floating, _np.integer, _np.bool_)):
            return _json_safe(v.item())
    except Exception:
        pass
    if isinstance(v, dict):
        return {str(k): _json_safe(val) for k, val in v.items()}
    if isinstance(v, (list, tuple)):
        return [_json_safe(x) for x in v]
    if isinstance(v, Path):
        return str(v)
    if isinstance(v, float):
        return v if math.isfinite(v) else None
    if isinstance(v, (str, int, bool)) or v is None:
        return v
    return str(v)

def _load_torsion_spec_from_cfg_path(config_path: Path):
    """Load config and build TorsionHamiltonianSpec from it."""
    from backend.torsion.torsion_hamiltonian import (
        TorsionFourierPotential, TorsionHamiltonianSpec,
    )
    cfg = load_config(config_path)
    th = cfg.get("torsion_hamiltonian") or {}
    if not isinstance(th, dict) or not th.get("enabled", True):
        raise ConfigError("torsion_hamiltonian block not found or disabled in config.")
    pot_cfg = th.get("potential") or {}
    vcos_raw = pot_cfg.get("vcos") or {}
    vsin_raw = pot_cfg.get("vsin") or {}
    pot = TorsionFourierPotential(
        v0=float(pot_cfg.get("v0", 0.0)),
        vcos={int(k): float(v) for k, v in vcos_raw.items()},
        vsin={int(k): float(v) for k, v in vsin_raw.items()},
        units="cm-1",
    )
    spec = TorsionHamiltonianSpec(
        F=float(th["F"]),
        rho=float(th.get("rho", 0.0)),
        A=float(th.get("A", 0.0)),
        B=float(th.get("B", 0.0)),
        C=float(th.get("C", 0.0)),
        potential=pot,
        n_basis=int(th.get("n_basis", 10)),
        units="cm-1",
    )
    return spec, th


# ── lam-scan subcommand ───────────────────────────────────────────────────────

def _cmd_lam_scan(args) -> int:
    """Fit Fourier potential from a CSV scan file and print coefficients."""
    csv_path = Path(args.csv)
    if not csv_path.exists():
        print(f"Error: scan CSV not found: {csv_path}", file=sys.stderr)
        return 2

    phi_col   = args.phi_col   or "phi_deg"
    e_col     = args.energy_col or "energy_cm1"
    angle_unit = args.angle_unit or "degrees"
    energy_unit = args.energy_unit or "cm-1"
    n_harmonics = int(args.n_harmonics or 3)
    sym_number  = int(args.symmetry_number or 3)

    import numpy as np
    from backend.torsion.scan_preprocess import preprocess_scan
    from backend.torsion.scan_fit import scan_to_torsion_potential

    phi_vals, e_vals = [], []
    with csv_path.open(encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            try:
                phi_vals.append(float(row[phi_col]))
                e_vals.append(float(row[e_col]))
            except (KeyError, ValueError) as exc:
                print(f"Warning: skipping row: {exc}", file=sys.stderr)

    phi_arr = np.asarray(phi_vals, dtype=float)
    e_arr   = np.asarray(e_vals,   dtype=float)

    # --energy-unit was parsed and then never applied: energies went into the
    # fit as read and every line below is labelled cm^-1, so a scan in
    # kcal/mol printed a potential 349.755x too small and one in hartree
    # 219,474.6x too small, under the wrong unit and with no warning. Convert
    # through the converter hindered_rotor already owns; argparse's choices
    # guarantee it knows the unit.
    from backend.torsion.hindered_rotor import convert_energy_to_cm1
    e_arr = e_arr * convert_energy_to_cm1(1.0, energy_unit)

    if angle_unit.lower() in {"deg", "degrees"}:
        phi_arr = np.deg2rad(phi_arr)
    period = 2.0 * np.pi / sym_number

    phi_arr, e_arr, pp_info = preprocess_scan(
        phi_arr, e_arr,
        symmetry_number=sym_number,
        period_rad=period,
        do_sort=True,
        do_deduplicate=True,
        do_extend_by_symmetry=args.extend,
    )
    for w in pp_info.get("warnings", []):
        print(f"[preprocess] {w}")

    # This called fit_fourier_potential, which takes no symmetry_number, so
    # every `quantize lam-scan` raised TypeError before fitting anything.
    # scan_to_torsion_potential is the symmetry-aware wrapper written for
    # exactly this: n_harmonics symmetry-allowed groups, so 3 with sigma = 3
    # fits V3, V6, V9. --cosine-only only ever forces cosine terms on; left
    # off, the wrapper's own default applies (cosine-only when sigma > 1).
    _pot, result = scan_to_torsion_potential(
        phi_arr, e_arr,
        n_harmonics=n_harmonics,
        symmetry_number=sym_number,
        cosine_only=True if args.cosine_only else None,
        zero_at_minimum=True,
    )
    print(f"\nScan Fourier fit  (n_harmonics={n_harmonics}, sym={sym_number}, n_pts={len(phi_arr)})")
    print(f"  RMS residual : {result['rms_cm1']:.4f} cm^-1")
    print(f"  v0           : {result['v0']:.6f} cm^-1")
    for k, v in sorted(result.get("vcos", {}).items()):
        print(f"  Vcos_{k:<3d}   : {float(v):+.6f} cm^-1")
    for k, v in sorted(result.get("vsin", {}).items()):
        print(f"  Vsin_{k:<3d}   : {float(v):+.6f} cm^-1")

    if args.json:
        out = {
            "v0": result["v0"],
            "vcos": {str(k): float(v) for k, v in result.get("vcos", {}).items()},
            "vsin": {str(k): float(v) for k, v in result.get("vsin", {}).items()},
            "rms_cm1": result["rms_cm1"],
            "n_points": int(len(phi_arr)),
        }
        print(json.dumps(out, indent=2))
    return 0


# ── lam-fit subcommand ────────────────────────────────────────────────────────

def _cmd_lam_fit(args) -> int:
    """Fit RAM-lite parameters to observed levels or transitions from a config."""
    try:
        spec, th = _load_torsion_spec_from_cfg_path(Path(args.config))
    except ConfigError as exc:
        print(f"Config error: {exc}", file=sys.stderr)
        return 2

    from backend.torsion.torsion_fitter import (
        fit_torsion_to_levels,
        fit_torsion_to_transitions,
        select_fit_params,
    )

    param_names = args.params.split(",") if args.params else list(
        th.get("fitting", {}).get("params", ["Vcos_3"])
    )
    params = select_fit_params(spec, [p.strip() for p in param_names])
    max_iter = int(args.max_iter or th.get("fitting", {}).get("max_iter", 50))

    obs_levels     = th.get("targets") or []
    obs_transitions = th.get("transitions") or []

    if not obs_levels and not obs_transitions:
        print("No observed levels (targets) or transitions found in config.", file=sys.stderr)
        return 2

    if obs_levels:
        result = fit_torsion_to_levels(spec, obs_levels, params=params, max_iter=max_iter)
        label = "levels"
    else:
        result = fit_torsion_to_transitions(spec, obs_transitions, params=params, max_iter=max_iter)
        label = "transitions"

    print(f"\nLAM fit to {label}  ({result['n_iter']} iter, "
          f"{'converged' if result['converged'] else 'NOT converged'})")
    print(f"  Initial RMS : {result['rms_cm-1_init']:.6f} cm^-1")
    print(f"  Final   RMS : {result['rms_cm-1']:.6f} cm^-1")
    for name, val_i, val_f in zip(
        result["param_names"], result["param_values_init"], result["param_values"]
    ):
        print(f"  {name:<12} : {float(val_i):+.6f}  →  {float(val_f):+.6f} cm^-1")
    for w in result.get("warnings", []):
        print(f"  [warning] {w}")
    return 0


# ── lam-diagnose subcommand ───────────────────────────────────────────────────

def _cmd_lam_diagnose(args) -> int:
    """Display LAM diagnostics: tunneling splitting, purity, basis convergence."""
    try:
        spec, th = _load_torsion_spec_from_cfg_path(Path(args.config))
    except ConfigError as exc:
        print(f"Config error: {exc}", file=sys.stderr)
        return 2

    from backend.torsion.torsion_symmetry import (
        predict_tunneling_splitting,
        symmetry_purity_table,
    )

    sym_mode = str(th.get("symmetry_mode", "") or "").lower()
    n_levels = int(th.get("n_levels", 6))

    print(f"\nLAM diagnostics  F={spec.F:.5f} cm^-1  rho={spec.rho:.7f}")
    print(f"  n_basis={spec.n_basis}  potential harmonics: "
          f"v0={spec.potential.v0:.3f}  "
          + "  ".join(f"Vcos{k}={v:.3f}" for k, v in spec.potential.vcos.items()))

    if sym_mode in {"c3", "3fold", "threefold"}:
        print("\nA/E tunneling splittings (J=0, K=0):")
        print(f"  {'vt':>3}  {'E_A cm-1':>12}  {'E_E cm-1':>12}  {'Delta cm-1':>12}  {'Delta MHz':>12}")
        rows = predict_tunneling_splitting(spec, J=0, K=0, n_levels=n_levels)
        for r in rows:
            print(f"  {r['vt']:>3}  {r['E_A_cm-1']:>12.4f}  {r['E_E_cm-1']:>12.4f}"
                  f"  {r['splitting_cm-1']:>12.4f}  {r['splitting_MHz']:>12.3f}")

        print("\nSymmetry purity (J=0, K=0):")
        prows = symmetry_purity_table(spec, J=0, K=0, n_levels=n_levels)
        for r in prows:
            print(f"  vt={r['level_index']}  {r['symmetry_label']:<4}  "
                  f"E={r['energy_cm-1']:.4f} cm^-1  purity={r['purity']:.4f}")
    else:
        from backend.torsion.torsion_hamiltonian import solve_ram_lite_levels
        print("\nTorsion levels (J=0, K=0):")
        out = solve_ram_lite_levels(spec, J=0, K=0, n_levels=n_levels)
        for i, e in enumerate(out["energies_cm-1"]):
            print(f"  vt={i}  E={e:.6f} cm^-1")

    if args.convergence:
        print("\nBasis convergence (vt=0 A-species ground state):")
        from backend.torsion.torsion_symmetry import c3_symmetry_block_energies
        from copy import deepcopy
        for nb in (5, 8, 10, 12, 15, 20):
            s = deepcopy(spec)
            s.n_basis = nb
            try:
                blk = c3_symmetry_block_energies(s, J=0, K=0, n_levels_per_block=1)
                e0 = float(blk["A"]["energies_cm-1"][0]) if blk["A"]["energies_cm-1"].size else float("nan")
            except Exception:
                e0 = float("nan")
            print(f"  n_basis={nb:>3}  E_A0={e0:.6f} cm^-1")
    return 0


# ── uncertainty subcommand ───────────────────────────────────────────────────

#: The legacy sampling stack duplicated the v2 one -- both implemented bootstrap
#: resampling and adaptive Metropolis, reachable from the same command, and could
#: return different answers for the same fit. v2 is kept; v1 is gone.
_V1_REMOVED = (
    "--uncertainty-engine v1 has been removed: it duplicated the v2 sampler and "
    "could give a different answer for the same fit. Use v2, which is the default."
)

#: Geometries drawn from the reported posterior when no sampler produced
#: posterior draws: enough for the 2.5/97.5 percentiles to settle to about
#: a twentieth of a width.
_ANALYTIC_DRAWS = 2000

#: The fewest rto refits an interval is taken from. Percentiles from fewer
#: are mostly the extremes: at the default 20 the water config read 0.70 /
#: 0.79 of the posterior's widths with a bond flagged bimodal; at 200, 0.97
#: / 0.91. Below this the rto cloud stays a check and the interval comes
#: from the reported posterior.
_MIN_RTO_DRAWS = 200


def _interval_cloud(mode, mcmc_cloud, boot_posterior, opt, seed,
                    regularization=1e-8, notes=None):
    """Which cloud the interval table, the predictive check and the plots
    describe, and what it is.

    Only a sample of the posterior. The MCMC chains are one when they pass
    their convergence checks; an "rto" bootstrap is one, refit by refit,
    when there are enough refits and the base geometry has a Laplace width
    at all (at a stationary saddle its refits fall into other basins and
    the cloud comes out bimodal). The other bootstrap strategies are not --
    "error-model" is the reported covariance less its prior part, up to 13x
    narrower (formyl fluoride) -- so they are printed as the check they are,
    and the interval comes from the reported posterior itself. Two clouds
    are never pooled: the CLI used to append the bootstrap draws to the
    MCMC chains, mixing in proportion to two sample counts that have nothing
    to do with each other. ``notes`` collects why a cloud was passed over.
    Raises ValueError when no cloud can be quoted.
    """
    import numpy as np
    from backend.uncertainty_v2 import no_posterior_reason, reported_posterior_draws

    notes = [] if notes is None else notes
    if mode in ("mcmc", "both") and mcmc_cloud:
        return list(mcmc_cloud), "the MCMC chains (posterior samples)"
    if mode == "mcmc":
        return [], None
    if boot_posterior:
        why = no_posterior_reason(opt)
        if why:
            raise ValueError(f"the rto refits are not quoted as an interval: {why}")
        if len(boot_posterior) >= _MIN_RTO_DRAWS:
            return list(boot_posterior), "the rto refits (posterior draws)"
        notes.append(
            f"the rto cloud has {len(boot_posterior)} refits, fewer than the "
            f"{_MIN_RTO_DRAWS} a percentile interval needs (its sd carries a "
            f"{100.0 / np.sqrt(2.0 * len(boot_posterior)):.0f}% Monte Carlo error); "
            f"it is the check printed above, and the interval is the reported posterior's")
    rng = np.random.default_rng(seed)
    draws = reported_posterior_draws(opt, _ANALYTIC_DRAWS, rng, regularization=regularization)
    return list(draws), (f"the reported posterior (Laplace covariance plus shared "
                         f"model error, {_ANALYTIC_DRAWS} draws)")


#: A ridge that moves no Laplace width by more than this (relative) is not
#: one the interval's reader needs telling about: 0 and 1e-9 against the
#: default 1e-8 move water's widths by about 4e-13, 1e3 by 4%.
_RIDGE_NOTE_REL = 1e-3


def _laplace_std(opt, regularization):
    """The Laplace's physical widths at a ridge, without the Gauss-Newton
    check (which the comparison does not need and which costs a second
    exact-curvature pass)."""
    import numpy as np

    cov, _ = opt.laplace_approximation(regularization=float(regularization),
                                       check_gauss_newton=False)
    if cov is None:
        return None
    cov, _basis, _n = opt.physical_covariance(cov)
    return np.sqrt(np.clip(np.diag(np.asarray(cov, dtype=float)), 0.0, None))


def _ridge_moves_widths(opt, regularization):
    """Whether the Laplace ridge in use moves the reported widths at all,
    against the default ridge. The note it gates used to fire on any value
    but the default, a ridge of 0 included."""
    import numpy as np

    if float(regularization) == 1e-8:
        return False
    try:
        s1 = _laplace_std(opt, regularization)
        s0 = _laplace_std(opt, 1e-8)
    except Exception:
        return True                     # cannot tell: say it
    if s0 is None or s1 is None or s0.shape != s1.shape or not s0.size:
        return True
    keep = np.isfinite(s0) & np.isfinite(s1) & (s0 > 1e-12 * float(np.nanmax(s0)))
    if not np.any(keep):
        return True
    return bool(np.max(np.abs(s1[keep] - s0[keep]) / s0[keep]) > _RIDGE_NOTE_REL)


def _raw_config_mapping(path):
    """The config file's top-level mapping as parsed, before normalization,
    or None when it cannot be read or parsed as one."""
    try:
        text = Path(path).read_text(encoding="utf-8")
        if str(path).lower().endswith(".json"):
            data = json.loads(text)
        else:
            import yaml
            data = yaml.safe_load(text)
    except Exception:
        return None
    return data if isinstance(data, dict) else None


def _stated_output_root(raw):
    """The folder a config file names for its output (as ``quantize run``
    reads it: user-expanded, relative to the working directory): its
    ``output.run_dir`` when it states one, which ``quantize run`` also puts
    first, else its ``output.root``; None when it states neither. Read from
    the raw mapping because normalization fills in the default root, so the
    normalized config cannot tell a stated root from none; a config that
    states neither keeps the place it always had."""
    output = (raw or {}).get("output")
    if not isinstance(output, dict):
        return None
    for key in ("run_dir", "root"):
        value = output.get(key)
        # A value that is not a path is refused by validate_config, and its
        # refusal goes where the config would run without it, not into a
        # folder named by the number.
        if isinstance(value, (str, os.PathLike)) and value and str(value).strip():
            return str(Path(str(value)).expanduser().resolve())
    return None


def _placed_under_stated_root(cfg, raw):
    """``cfg`` with its single-fit workdir under the folder the config
    names (``_stated_output_root``: ``<folder>/single/<name>``, its starts
    under ``<folder>/multistart_runs/<name>``), as the config asks: the
    uncertainty command used to write under ``output/trials`` whatever the
    output section said. A config that names none is returned unchanged."""
    root = _stated_output_root(raw)
    if root is None:
        return cfg
    placed = dict(cfg)
    placed["_run_dir"] = root
    return placed


def _write_bundle(opt, summary_bundle):
    """Write the run bundle under an optimizer's workdir (or a workdir path)."""
    import os
    workdir = opt if isinstance(opt, (str, os.PathLike)) else opt.workdir
    out_dir = os.path.join(workdir, "uncertainty_v2")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "uncertainty_run_summary.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(_json_safe(summary_bundle), fh, indent=2, allow_nan=False)
    return out_path


def _newest_mtime(path):
    """The newest modification time of a file, or of any file under a
    folder (the folder's own when it holds none)."""
    if not os.path.isdir(path):
        return os.path.getmtime(path)
    times = [os.path.getmtime(os.path.join(d, f)) for d, _, fs in os.walk(path) for f in fs]
    return max(times) if times else os.path.getmtime(path)


_EARLIER_FILES_NOTE = "not written by this run"


def _note_earlier_run_files(bundle, where, started, args):
    """Name, in the bundle, what this command's output folders hold that this
    run did not write.

    A run that is refused, or that skips a stage, replaces the bundle but
    leaves the last run's posterior summary, bootstrap summary, sample
    folders, chains and plots beside it, where they read as this run's. They
    are not deleted -- a typo must not cost hours of refits -- but every
    entry whose newest file predates this run's start is listed under
    files_from_earlier_runs, with one warning.
    """
    workdir = where if isinstance(where, (str, os.PathLike)) else where.workdir
    roots = [os.path.join(workdir, "uncertainty_v2"),
             os.path.join(workdir, args.bootstrap_output_dir),
             os.path.join(workdir, args.mcmc_output_dir),
             os.path.join(workdir, "plots", "uncertainty")]
    own = os.path.abspath(os.path.join(workdir, "uncertainty_v2", "uncertainty_run_summary.json"))
    earlier = []
    for root in dict.fromkeys(os.path.abspath(r) for r in roots):
        if not os.path.isdir(root):
            continue
        for entry in sorted(os.listdir(root)):
            path = os.path.join(root, entry)
            if os.path.abspath(path) == own or _newest_mtime(path) >= started:
                continue
            earlier.append(os.path.relpath(path, workdir) + (os.sep if os.path.isdir(path) else ""))
    bundle["files_from_earlier_runs"] = earlier
    warnings = bundle.setdefault("warnings", [])
    warnings[:] = [w for w in warnings if _EARLIER_FILES_NOTE not in w]
    if earlier:
        shown = ", ".join(earlier[:4]) + (f" and {len(earlier) - 4} more" if len(earlier) > 4 else "")
        warnings.append(f"{len(earlier)} entr{'y' if len(earlier) == 1 else 'ies'} in this "
                        f"command's output folders {'was' if len(earlier) == 1 else 'were'} "
                        f"{_EARLIER_FILES_NOTE} (an earlier run's; see "
                        f"files_from_earlier_runs): {shown}.")
    return bundle


def _cmd_uncertainty(args) -> int:
    """Run Bayesian/Bootstrap uncertainty analysis from config."""
    import time
    _started = time.time()
    from runner.run_from_config import (build_optimizer_from_config,
                                        refit_with_regained_components,
                                        step_off_saddle,
                                        use_gauss_newton_curvature)
    from backend.uncertainty_v2 import (
        AdaptiveMetropolisV2,
        BootstrapConfig,
        BootstrapEngine,
        MCMCConfig,
        evaluate_posterior_state,
        laplace_approximation,
    )
    from backend.uncertainty_v2.reporting import (
        format_bootstrap_summary,
        format_laplace_summary,
        format_mcmc_summary,
        format_posterior_state,
    )
    from backend.uncertainty.analysis import analyze_coordinate_distribution, print_distribution_summary, posterior_predictive_check, print_ppc_summary
    from scripts.uncertainty_plots import plot_coordinate_distributions, plot_mcmc_traces, plot_parameter_corner, plot_autocorrelations
    import numpy as np

    # The workdir is known from the config alone, so this run's bundle can
    # replace the last one before anything else can fail: a usage or config
    # error used to leave the previous run's bundle (exit_status 0) in place.
    from runner.run_generic import config_workdir
    from runner.usability import ConfigError, validate_config
    try:
        cfg = load_config(args.config)
    except ConfigError as exc:
        print(f"Config error: {exc}", file=sys.stderr)
        # A file that parses but fails normalization ("internal_coordinates:
        # abc") still names its workdir, so the last run's bundle is
        # replaced; an unreadable file has none to replace.
        raw = _raw_config_mapping(args.config)
        if raw is not None:
            try:
                where = config_workdir(_placed_under_stated_root(raw, raw))
            except Exception:
                where = None
            if where is not None:
                print("\n[uncertainty] Summary written: " + _write_bundle(
                    where, _note_earlier_run_files({
                        "generated_at": datetime.now(UTC).isoformat(),
                        "config_path": str(args.config), "mode": args.mode,
                        "engine": args.uncertainty_engine, "seed": args.seed, "warnings": [],
                        "config_error": f"config: {exc}", "exit_status": 2},
                        where, _started, args)))
        return 2
    cfg = _placed_under_stated_root(cfg, _raw_config_mapping(args.config))
    workdir = config_workdir(cfg)
    _stale = os.path.join(workdir, "uncertainty_v2", "uncertainty_run_summary.json")
    if os.path.isfile(_stale):
        os.remove(_stale)
    # The draws' seed: --seed, else the config's rng_seed (which already
    # fixes the fit's starts), else the builder's default for it. Without
    # --seed the bootstrap and the chains used fresh entropy every run, so
    # the same config gave a different cloud each time.
    # The seed is read as the builder reads it (seed_value: 7.0 is 7), and
    # its source from the file as written: normalization fills in 42, so the
    # normalized config cannot tell a stated seed from the default. A seed
    # the builder would refuse is left to validate_config below to name.
    from runner.usability import seed_value
    if args.seed is not None:
        seed, seed_source = int(args.seed), "--seed"
    else:
        _stated = "rng_seed" in (_raw_config_mapping(args.config) or {})
        seed_source = "config rng_seed" if _stated else "default (42)"
        try:
            seed = seed_value(cfg.get("rng_seed", 42))
        except ConfigError:
            seed = None
    summary_bundle = {
        "generated_at": datetime.now(UTC).isoformat(),
        "config_path": str(args.config),
        "mode": args.mode,
        "engine": args.uncertainty_engine,
        "seed": seed,
        "seed_source": seed_source,
        "warnings": [],
    }

    def _emit(where):
        _note_earlier_run_files(summary_bundle, where, _started, args)
        return _write_bundle(where, summary_bundle)

    def _refuse(message, key="usage_error"):
        print(f"Error: {message}", file=sys.stderr)
        summary_bundle[key] = message
        summary_bundle["exit_status"] = 2
        print(f"\n[uncertainty] Summary written: {_emit(workdir)}")
        return 2

    if args.uncertainty_engine != "v2":
        # Before the fit: this used to run the whole base fit first and then
        # exit, and the default was this engine.
        return _refuse(_V1_REMOVED)
    if args.seed is not None and args.seed < 0:
        # numpy refuses a negative seed, and it used to do so in a traceback
        # after the whole base fit had run.
        return _refuse("--seed must be >= 0.")
    if args.samples < 1:
        return _refuse("--samples must be >= 1.")
    if args.workers < 1:
        return _refuse("--workers must be >= 1.")
    if args.mode in ["mcmc", "both"]:
        if args.chains < 1:
            return _refuse("--chains must be >= 1.")
        if args.mcmc_steps < 2:
            return _refuse("--mcmc-steps must be >= 2.")
        if args.burn_in < 0:
            return _refuse("--burn-in must be >= 0.")
        if args.burn_in >= args.mcmc_steps:
            return _refuse("--burn-in must be smaller than --mcmc-steps.")
    try:
        validate_config(cfg)
    except ConfigError as exc:
        return _refuse(f"config: {exc}", "config_error")
    if args.no_exact_curvature:
        use_gauss_newton_curvature(cfg)
    _ec = (cfg.get("optimizer") or {}).get("exact_curvature_where_flagged")
    if _ec is False:
        # Recorded only when off, so a default run's summary is unchanged.
        summary_bundle["exact_curvature"] = (
            "off (--no-exact-curvature)" if args.no_exact_curvature
            else "off (optimizer.exact_curvature_where_flagged: false)")

    boot_cfg = None
    if args.mode in ["bootstrap", "both"]:
        boot_cfg = BootstrapConfig(
            n_samples=args.samples,
            max_workers=args.workers,
            seed=seed,
            strategy=args.bootstrap_strategy,
            output_dir=args.bootstrap_output_dir,
            persist_samples=not args.no_bootstrap_persist,
        )

    try:
        # Seeding starts are refreshed and ranked as quantize run's are (D-177).
        opt = build_optimizer_from_config(cfg, refresh_hessian=not args.no_hessian_refresh)
    except ConfigError as exc:   # the translation's; the starts' fits raise their own
        return _refuse(f"config: {exc}", "config_error")
    except StatedGroupPlacementError as exc:
        # It used to end in a traceback (exit 1) with no bundle (T-224).
        print(f"Symmetry error: {exc}", file=sys.stderr)
        summary_bundle["symmetry_error"] = str(exc)
        summary_bundle["exit_status"] = 1
        print(f"\n[uncertainty] Summary written: {_emit(workdir)}")
        return 1
    if boot_cfg is not None:
        # What can be known before the fit is checked before the fit: rto on
        # a spectral-only config used to fail with a traceback after it.
        problem = BootstrapEngine.strategy_problem(opt, boot_cfg.strategy, fitted=False)
        if problem:
            print(f"Error: --bootstrap-strategy {boot_cfg.strategy}: {problem}", file=sys.stderr)
            summary_bundle["bootstrap_refused"] = problem
            summary_bundle["exit_status"] = 2
            print(f"\n[uncertainty] Summary written: {_emit(opt)}")
            return 2

    print("\nConverging initial geometry to the global minimum...")
    opt.run()
    # A fit whose start could not observe a component its answer can is
    # refitted with it, as quantize run's starts are (B4(e), B4(g)).
    opt, _regained, _regain_error = refit_with_regained_components(opt)
    if _regained:
        summary_bundle["components_regained"] = _regained
    if _regain_error:
        summary_bundle["components_regained_refit_error"] = _regain_error
        _msg = (f"the refit with the components the answer observes failed ({_regain_error}); "
                f"the widths describe the fit without them")
        print(f"[uncertainty] warning: {_msg}", file=sys.stderr)
        summary_bundle["warnings"].append(_msg)
    _fit_end = (getattr(opt, "termination", None) or {}).get("reason")
    refreshed = None
    if not args.no_hessian_refresh:
        # Every width below reads the quantum Hessian; the fit computes it on
        # its own schedule, usually at the start (4-20 mA from the answer on
        # nine HF/6-31G molecules, widths up to 7% off). One more Hessian at
        # the answer, then re-converge on it.
        refreshed = opt.refresh_hessian_at_answer()
    # An answer on a saddle of the fit, read from that Hessian: a
    # single fit steps off it once and refits, with its own refresh, which is
    # then the one reported (B4(i)); one still on a saddle is reported.
    opt, _saddle = step_off_saddle(opt, refresh=not args.no_hessian_refresh)
    if (_saddle or {}).get("stepped_off_from"):
        refreshed = _saddle.get("step_off_hessian_refresh")
        _fit_end = (getattr(opt, "termination", None) or {}).get("reason")
    if not args.no_hessian_refresh:
        if refreshed is not None:
            age, after = refreshed["age_before_ang"], refreshed["age_after_ang"]
            ma = lambda v: "unknown" if v is None else f"{1e3 * v:.3g} mA"
            ended = _fit_end = refreshed["termination"]
            how = {"converged": "re-converged", "plateau": "re-converged",
                   "stall": "re-converged",
                   "max_iter": "re-ran the fit, which stopped at max_iter before converging"
                   }.get(ended, f"re-ran the fit, which ended on '{ended}'")
            if not refreshed.get("settled", True) and ended != "max_iter":
                how += ", but the answer was still moving when the passes ran out"
            # The Hessian sits where the last pass started, so its distance
            # from the answer is that pass's move.
            print(f"[uncertainty] quantum Hessian recomputed at the fit's final geometry "
                  f"(the fit's own was {ma(age)} RMS away); {how} ({refreshed['passes']} "
                  f"pass(es)): the geometry moved {ma(refreshed['moved_ang'])} RMS, and "
                  f"the Hessian is now {ma(after)} from it.")
            summary_bundle["hessian_refresh"] = {
                "age_before_ma": None if age is None else 1e3 * age,
                "age_after_ma": None if after is None else 1e3 * after,
                "moved_ma": 1e3 * refreshed["moved_ang"], "passes": refreshed["passes"],
                "last_move_ma": (None if refreshed["last_move_ang"] is None
                                 else 1e3 * refreshed["last_move_ang"]),
                "termination": ended, "settled": bool(refreshed.get("settled", True))}
            if not refreshed.get("settled", True) and ended != "max_iter":
                _msg = (f"the Hessian refresh ran out of passes with the answer still moving "
                        f"({ma(refreshed['last_move_ang'])} in the last): the Hessian behind "
                        f"the widths is not quite at the answer")
                print(f"[uncertainty] warning: {_msg}", file=sys.stderr)
                summary_bundle["warnings"].append(_msg)
        else:
            summary_bundle["hessian_refresh"] = "not applicable (no quantum model)"
    else:
        summary_bundle["hessian_refresh"] = "skipped (--no-hessian-refresh)"
    if _saddle is not None:
        summary_bundle["answer_saddle"] = {k: v for k, v in _saddle.items()
                                           if k != "step_off_hessian_refresh"}
        if _saddle["saddle"]:
            _msg = (f"the answer is not a minimum of the fit (its objective curves downward "
                    f"along a mode of the quantum Hessian, "
                    f"{_saddle['objective_curvature_rel']:.2g} of the quantum prior's largest "
                    f"curvature): the widths describe the curvature there, not at a minimum")
            print(f"[uncertainty] warning: {_msg}", file=sys.stderr)
            summary_bundle["warnings"].append(_msg)
    from backend.multistart import outside_group_note, outside_group_record
    _outside = outside_group_record(getattr(opt, "symmetry", None), opt.coords,
                                    getattr(opt, "history", None))
    summary_bundle["outside_group"] = _outside
    if _outside:
        # A start off a stated group whose every projected step was rejected
        # (B14): the widths describe the start, outside the group.
        _msg = outside_group_note(_outside) + " The widths describe that start."
        print(f"[uncertainty] warning: {_msg}", file=sys.stderr)
        summary_bundle["warnings"].append(_msg)
    if _fit_end == "max_iter":
        # The widths below describe the curvature where the fit stopped.
        _msg = ("the fit stopped at max_iter before converging, so the widths describe "
                "the geometry it stopped at, not its optimum: raise optimizer.max_iter")
        print(f"[uncertainty] warning: {_msg}", file=sys.stderr)
        summary_bundle["warnings"].append(_msg)

    posterior_state = evaluate_posterior_state(opt, opt.coords, use_proxy=True)
    laplace = laplace_approximation(opt, regularization=args.laplace_regularization)
    print("\n" + format_posterior_state(posterior_state))
    print(format_laplace_summary(laplace))
    cd_rows = opt.distortion_rows()
    if cd_rows:
        # They drive the fit and its chi-square like the rotational rows;
        # the predictive check below covers the rotational rows only.
        print("\nCentrifugal-distortion rows (fitted)")
        for r in cd_rows:
            print(f"  {r['isotopologue']:<12} {r['constant']:<4} observed {r['observed_mhz']:>12.6g}  "
                  f"predicted {r['predicted_mhz']:>12.6g}  sigma {r['sigma_mhz']:>10.4g}  z {r['z']:+.2f}")
        summary_bundle["distortion_rows"] = cd_rows
    summary_bundle["posterior_state"] = posterior_state.to_dict()
    summary_bundle["laplace"] = laplace.to_dict()
    # Per isotopologue: where the widths' model error comes from ("stated",
    # "estimated", "corrections"), or null -- measurement precision only.
    summary_bundle["model_error"] = opt.model_error_sources()
    # Modes the corrections behind the targets leave out (D-421): the run log
    # prints them as each table is built; the widths do not cover them.
    _left_out = opt.correction_modes_left_out()
    summary_bundle["correction_modes_left_out"] = _left_out
    if _left_out:
        from backend.spectral.harmonic_alpha import modes_left_out_note
        _msg = modes_left_out_note(_left_out)
        print(f"[uncertainty] warning: {_msg}", file=sys.stderr)
        summary_bundle["warnings"].append(_msg)
    if not args.no_laplace_persist:
        out_dir = os.path.join(opt.workdir, "uncertainty_v2")
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "posterior_laplace_summary.json"), "w", encoding="utf-8") as fh:
            json.dump(
                _json_safe({
                    "posterior_state": posterior_state.to_dict(),
                    "laplace": laplace.to_dict(),
                }),
                fh,
                indent=2,
                allow_nan=False,
            )
    
    # Hoisted above the mode branches on purpose: all are read after them,
    # and initialising inside `if args.mode in [...]` makes --mode bootstrap
    # raise NameError on the empty-cloud path.
    mcmc_cloud: list = []
    boot_posterior: list = []
    all_chains: list = []
    mcmc_refused = False
    mcmc_refusal_reason = None
    mcmc_no_diagnostics = False
    boot_summary = None
    #: Requested parts that produced nothing usable, when an interval is
    #: still reported: exit status 3 and "partial" in the bundle.
    partial: list = []

    if boot_cfg is not None:
        engine = BootstrapEngine(opt, boot_cfg,
                                 laplace_regularization=args.laplace_regularization)
        try:
            engine._check_strategy()     # the checks that needed the fit
        except ValueError as exc:
            print(f"Error: --bootstrap-strategy {boot_cfg.strategy}: {exc}", file=sys.stderr)
            summary_bundle["bootstrap_refused"] = str(exc)
            if args.mode == "bootstrap":
                summary_bundle["exit_status"] = 2
                print(f"\n[uncertainty] Summary written: {_emit(opt)}")
                return 2
            # --mode both: the refusal says no refit can be certified against
            # this posterior; the chains sample that posterior as it is, so
            # they still run (this used to return here and lose the MCMC half
            # as well), and the interval carries the split caveat below.
            print("[bootstrap] refused; running the MCMC half of --mode both.")
            boot_cfg = None
            partial.append(f"--bootstrap-strategy {args.bootstrap_strategy} was refused after "
                           f"the base fit, so this run's result has no bootstrap: {exc}")
    if boot_cfg is not None:
        summary = engine.run(base_workdir=opt.workdir)
        boot_summary = summary
        print("\n" + format_bootstrap_summary(summary))
        summary_bundle["bootstrap"] = summary.to_dict()
        # Usable, not merely non-raising. A sample whose fit accepted no
        # step returns the geometry it started from; counting it put a
        # duplicate of the cloud's own centre into the cloud, which makes
        # the reported interval NARROWER the more often the sampler fails.
        # Measured on water: two of four samples came back bit-identical
        # to the base geometry and were reported as successes.
        successes = summary.usable_results
        n_refused = summary.refused_samples

        if n_refused:
            print(f"\n[warning] {n_refused}/{args.samples} bootstrap samples ran but "
                  f"produced no draw; they are excluded from the cloud.")
            summary_bundle["warnings"].append(
                f"{n_refused}/{args.samples} bootstrap samples ran but produced no draw "
                f"(no accepted step, replaced constants, or a refit that did not reach "
                f"its own optimum); excluded."
            )
        if len(successes) < args.samples:
            print(f"[warning] Only {len(successes)}/{args.samples} bootstrap samples "
                  f"produced a usable draw.")
            summary_bundle["warnings"].append(
                f"Only {len(successes)}/{args.samples} bootstrap samples produced a usable draw."
            )
        if not summary.usable:
            reason = summary.unusable_reason()
            print(f"[warning] {reason}")
            print("          These refits are not used for the interval.")
            summary_bundle["warnings"].append(reason)
            summary_bundle["bootstrap_interval_refused"] = True
            partial.append(f"the bootstrap produced no usable cloud ({reason})")
            successes = []
        elif len(successes) < args.samples / 2:
            print("          High failure rate suggests the geometry is unstable or poorly constrained.")
            summary_bundle["warnings"].append("High bootstrap failure rate suggests unstable/weakly constrained geometry.")

        if boot_cfg.strategy == "rto":
            boot_posterior = [np.asarray(res.coords, dtype=float) for res in successes]

    if args.mode in ["mcmc", "both"]:
        print(f"\n[mcmc] Running {args.chains} parallel chains...")
        mcfg = MCMCConfig(
            n_steps=args.mcmc_steps,
            burn_in=args.burn_in,
            thin=args.mcmc_thin,
            n_chains=args.chains,
            proposal_scale=args.mcmc_scale,
            adapt_every=args.mcmc_adapt_every,
            seed=seed,
            checkpoint_every=args.mcmc_checkpoint_every,
            persist_chain_samples=not args.no_mcmc_persist,
            output_dir=args.mcmc_output_dir,
        )
        mcmc_summary = AdaptiveMetropolisV2(opt, mcfg).run(base_workdir=opt.workdir)
        print("\n" + format_mcmc_summary(mcmc_summary))
        summary_bundle["mcmc"] = mcmc_summary.to_dict()
        # Traces are kept either way -- looking at a bad trace is how you
        # diagnose one. The INTERVAL cloud is what gets refused: feeding
        # unmixed chains into analyze_coordinate_distribution reports the
        # spread of the chains' starting points as a posterior width.
        _mcmc_refusal = mcmc_summary.unusable_reason()
        for c in mcmc_summary.chains:
            all_chains.append(c.samples)
        if _mcmc_refusal is None:
            for c in mcmc_summary.chains:
                for s in c.samples:
                    mcmc_cloud.append(s)
        else:
            print(f"\n[mcmc] REFUSED: {_mcmc_refusal}")
            print("[mcmc] These samples are excluded from the reported "
                  "distribution. Traces are still written so the failure "
                  "can be inspected.")
            summary_bundle["warnings"].append(
                "MCMC samples excluded from the reported distribution: "
                + _mcmc_refusal)
            mcmc_refused = True
            mcmc_refusal_reason = _mcmc_refusal
            partial.append(f"the MCMC chains were refused ({_mcmc_refusal})")
            mcmc_no_diagnostics = mcmc_summary.convergence is None
        if mcmc_summary.convergence is not None:
            from backend.internal.internal_fit import InternalCoordinateSet

            ic_set = InternalCoordinateSet(opt.coords, opt.elems)
            ic_names = ic_set.active_names()
            print("\n" + "=" * 60)
            print("  MCMC CONVERGENCE DIAGNOSTICS (v2 split-Rhat/ESS)")
            print("=" * 60)
            print(f"{'Parameter':<30} {'R-hat':>10} {'ESS':>10}")
            print("-" * 60)
            for name, r, e in zip(ic_names, mcmc_summary.convergence.r_hat, mcmc_summary.convergence.ess):
                mark = "(!)" if r > 1.1 else "   "
                print(f"{mark}{name:<30} {r:10.3f} {e:10.1f}")
            print("\n  (Target: R-hat < 1.1; ESS > 100)")
            print("=" * 60)
        else:
            print("\n[mcmc] v2 convergence diagnostics unavailable (too few chains/samples).")
            summary_bundle["warnings"].append("MCMC convergence diagnostics unavailable (too few chains/samples).")
    notes: list = []
    try:
        cloud, cloud_source = _interval_cloud(
            args.mode, mcmc_cloud, boot_posterior, opt, seed,
            regularization=args.laplace_regularization, notes=notes)
    except ValueError as exc:
        # On stderr, as every other refusal is, and with the bundle written:
        # the bootstrap, MCMC and Laplace blocks above are still results.
        print(f"Error: {exc}", file=sys.stderr)
        summary_bundle["cloud_refused"] = str(exc)
        summary_bundle["exit_status"] = 1
        print(f"\n[uncertainty] Summary written: {_emit(opt)}")
        return 1
    if (cloud_source and "reported posterior" not in cloud_source
            and _ridge_moves_widths(opt, args.laplace_regularization)):
        # The ridge is a device of the Laplace; the chains and the refits
        # sample the objective itself, so their interval does not carry it.
        notes.append(
            f"--laplace-regularization {args.laplace_regularization:g} applies to the "
            f"Laplace (its summary, the bootstrap's analytic and posterior columns, "
            f"draws of the reported posterior); {cloud_source} sample the objective "
            f"itself and do not carry it, so this interval is not that posterior")
    caveat = None
    if cloud_source:
        try:
            split_gap = opt.split_inconsistency()
        except Exception as exc:
            split_gap = f"the split check could not be made ({type(exc).__name__}: {exc})"
        if split_gap:
            # Under split the interval can only be the chains' or the reported
            # posterior's draws (rto is refused), and both sample the split
            # posterior -- which this check says need not describe the fit.
            chk = ((getattr(boot_summary, "analytic", None) or {}).get("check")
                   if boot_summary is not None else None)
            if chk is not None and chk.get("departs"):
                ratios = dict(zip(boot_summary.analytic["names"], chk["ratio"]))
                measured = ("this run's bootstrap of the fit departs from it on "
                            + ", ".join(f"{nm} ({ratios[nm]:.3g}x)" for nm in chk["departs"]))
            elif chk is not None:
                measured = ("this run's bootstrap of the fit found no departure beyond its "
                            "Monte Carlo error")
            else:
                measured = "an error-model bootstrap of this fit measures that spread"
            caveat = (f"split objective: {split_gap}. This interval ({cloud_source}) is the "
                      f"split posterior's and need not be the split fit's spread; {measured}")
            notes.append(caveat)
    for note in notes:
        print(f"\n[note] {note}")
        summary_bundle["warnings"].append(note)
    if not cloud:
        if mcmc_refused and mcmc_no_diagnostics:
            # Nothing was tested, so nothing "failed to converge": with one
            # chain (or too few kept samples) there is no R-hat at all, and
            # more steps alone do not make one.
            why = ("no MCMC convergence diagnostics could be computed (fewer than two "
                   "chains, or too few samples kept after --burn-in), so the chains "
                   "cannot be shown to have mixed and nothing is reported from them. "
                   "Run --chains 2 or more with enough steps after the burn-in, or use "
                   "--mode bootstrap.")
        elif mcmc_refused:
            why = ("every MCMC sample was refused as unconverged ("
                   + str(mcmc_refusal_reason).split(". The chains")[0].rstrip(".")
                   + "), so there is nothing to report a distribution from. Raise "
                   "--mcmc-steps, or use --mode bootstrap, which refits per "
                   "resample and does not depend on the chains mixing.")
        else:
            why = "No uncertainty samples were generated."
        print(f"Error: {why}", file=sys.stderr)
        summary_bundle["cloud_refused"] = why
        summary_bundle["exit_status"] = 1
        print(f"\n[uncertainty] Summary written: {_emit(opt)}")
        return 1

    print(f"\nProcessing sample cloud: {cloud_source}...")
    stats, corr, names = analyze_coordinate_distribution(np.array(cloud), opt.elems)
    print_distribution_summary(stats)
    summary_bundle["cloud"] = {
        "source": cloud_source,
        "n_samples": int(len(cloud)),
        "n_parameters": int(np.asarray(cloud[0]).size) if cloud else 0,
        "coordinate_stats": _json_safe(stats),
        "parameter_names": _json_safe(names),
    }
    if caveat:
        summary_bundle["cloud"]["caveat"] = caveat
    
    # --- Posterior Predictive Check (PPC) ---
    ppc_stats = posterior_predictive_check(np.array(cloud), opt.spectral)
    print_ppc_summary(ppc_stats)
    summary_bundle["posterior_predictive_check"] = _json_safe(ppc_stats)

    # --- Generate Plots ---
    plot_dir = os.path.join(opt.workdir, "plots", "uncertainty")
    print(f"\nGenerating diagnostic plots in: {plot_dir}")
    plot_coordinate_distributions(np.array(cloud), opt.elems, plot_dir)
    plot_parameter_corner(np.array(cloud), opt.elems, plot_dir)
    if args.mode in ["mcmc", "both"] and all_chains:
        # One chain, not a tail slice of `cloud`. The slice was wrong twice
        # over: in --mode both the cloud starts with bootstrap samples, and
        # the MCMC part is several chains laid end to end, so a "trace" drawn
        # from it stepped discontinuously from one chain to the next. It also
        # vanished whenever the chains were refused, which is precisely when
        # someone needs to look at it.
        _trace = np.asarray(all_chains[0])
        if _trace.size:
            plot_mcmc_traces(_trace, opt.elems, plot_dir)
            plot_autocorrelations(_trace, opt.elems, plot_dir)
    summary_bundle["plot_dir"] = plot_dir

    if partial:
        # Their own list: the refusals themselves are already in warnings.
        summary_bundle["partial"] = True
        summary_bundle["partial_reasons"] = list(partial)
        for why in partial:
            print(f"\n[partial] {why}", file=sys.stderr)
    summary_bundle["exit_status"] = 3 if partial else 0
    print(f"\n[uncertainty] Summary written: {_emit(opt)}")
    return summary_bundle["exit_status"]


def _cmd_benchmark(args) -> int:
    """Run a named benchmark suite, compare it to a baseline, and write artifacts."""
    suites = {
        "lam": {
            "run": run_lam_benchmark_suite,
            "load_baseline": load_lam_baseline,
            "compare": compare_lam_to_baseline,
            "attach": attach_lam_comparison,
            "write_result": write_lam_result,
            "write_history": write_lam_history_snapshot,
            "render": render_lam_summary,
        },
        "conformer": {
            "run": run_conformer_benchmark_suite,
            "load_baseline": load_conformer_baseline,
            "compare": compare_conformer_to_baseline,
            "attach": attach_conformer_comparison,
            "write_result": write_conformer_result,
            "write_history": write_conformer_history_snapshot,
            "render": render_conformer_summary,
        },
    }
    suite = suites.get(args.suite)
    if suite is None:
        print(f"Unknown benchmark suite: {args.suite}", file=sys.stderr)
        return 2

    result = suite["run"]()
    comparison = None

    baseline_path = Path(args.baseline) if args.baseline else None
    if baseline_path:
        if not baseline_path.exists():
            print(f"Baseline not found: {baseline_path}", file=sys.stderr)
            return 2
        baseline = suite["load_baseline"](baseline_path)
        baseline["baseline_path"] = str(baseline_path)
        comparison = suite["compare"](result, baseline)
        result = suite["attach"](result, comparison)

    output_path = Path(args.output)
    suite["write_result"](output_path, result)

    history_snapshot = None
    if args.history_dir:
        history_snapshot = suite["write_history"](args.history_dir, result)

    print(suite["render"](result))
    print(f"\nWrote benchmark result: {output_path}")
    if history_snapshot is not None:
        print(f"Wrote history snapshot: {history_snapshot}")

    if args.enforce_thresholds and comparison and not comparison.get("passed", False):
        return 1
    return 0


# ── main entry point ──────────────────────────────────────────────────────────

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="quantize", description="Quantize command-line interface.")
    sub = parser.add_subparsers(dest="command")

    # --- run ---
    run_p = sub.add_parser("run", help="Run Quantize from a YAML or JSON config.")
    run_p.add_argument("config", type=Path)
    run_p.add_argument("--no-run-dir", action="store_true")
    run_p.add_argument("--no-hessian-refresh", action="store_true",
                       help="Keep each start's own quantum Hessian instead of recomputing it at "
                            "the answer and re-converging (one Hessian per start).")
    run_p.add_argument("--no-exact-curvature", action="store_true",
                       help="Use Gauss-Newton curvature only, also along a direction the "
                            "Gauss-Newton check flags, in the step, the widths, the distance "
                            "to the optimum and the bootstrap gate; the same as "
                            "optimizer.exact_curvature_where_flagged: false.")

    # --- validate ---
    check_p = sub.add_parser("validate", help="Validate a YAML or JSON config without running.")
    check_p.add_argument("config", type=Path)

    # --- lam-scan ---
    scan_p = sub.add_parser("lam-scan", help="Fit Fourier potential from a torsion scan CSV.")
    scan_p.add_argument("csv", help="CSV file with scan data.")
    scan_p.add_argument("--phi-col", dest="phi_col", default="phi_deg")
    scan_p.add_argument("--energy-col", dest="energy_col", default="energy_cm1")
    scan_p.add_argument("--angle-unit", dest="angle_unit", default="degrees",
                        choices=["degrees", "radians"])
    scan_p.add_argument("--energy-unit", dest="energy_unit", default="cm-1",
                        choices=["cm-1", "kcal/mol", "kj/mol", "hartree"])
    scan_p.add_argument("--n-harmonics", dest="n_harmonics", type=int, default=3)
    scan_p.add_argument("--symmetry-number", dest="symmetry_number", type=int, default=3)
    scan_p.add_argument("--cosine-only", dest="cosine_only", action="store_true",
                        help="Fit cosine terms only (Cs-symmetric rotor).")
    scan_p.add_argument("--extend", action="store_true",
                        help="Extend scan by symmetry before fitting.")
    scan_p.add_argument("--json", action="store_true", help="Also print JSON output.")

    # --- lam-fit ---
    fit_p = sub.add_parser("lam-fit", help="Fit RAM-lite parameters to observed data from config.")
    fit_p.add_argument("config", help="YAML config with torsion_hamiltonian block.")
    fit_p.add_argument("--params", help="Comma-separated parameter names (e.g. Vcos_3,F,rho).")
    fit_p.add_argument("--max-iter", dest="max_iter", type=int, default=None)

    # --- lam-diagnose ---
    diag_p = sub.add_parser("lam-diagnose", help="Display LAM diagnostics from config.")
    diag_p.add_argument("config", help="YAML config with torsion_hamiltonian block.")
    diag_p.add_argument("--convergence", action="store_true",
                        help="Show basis convergence table.")

    # --- uncertainty ---
    unc_p = sub.add_parser(
        "uncertainty", help="Run Bayesian/Bootstrap uncertainty analysis.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=("exit status:\n"
                "  0  an interval was reported and every requested part ran\n"
                "  1  no interval could be reported (the bundle says why)\n"
                "  2  usage or config error, or a strategy refused before anything past the\n"
                "     base fit ran (the bundle says which; only an unreadable config or an\n"
                "     argument the parser rejects writes none)\n"
                "  3  an interval was reported, but a requested part produced nothing usable\n"
                "     (a bootstrap refused after the fit or with too few usable refits, or\n"
                "     refused MCMC chains; the bundle has 'partial': true and its reasons).\n"
                "     An rto cloud too small to be the interval is a note, not a refusal."))
    unc_p.add_argument("config", type=Path)
    unc_p.add_argument("--mode", choices=["bootstrap", "mcmc", "both"], default="both")
    unc_p.add_argument("--samples", type=int, default=20, help="Number of Bootstrap samples.")
    unc_p.add_argument("--mcmc-steps", type=int, default=5000, help="Number of MCMC steps.")
    unc_p.add_argument("--burn-in", type=int, default=1000, help="MCMC burn-in period.")
    unc_p.add_argument("--chains", type=int, default=4, help="Number of MCMC chains.")
    unc_p.add_argument("--workers", type=int, default=1, help="Parallel workers for Bootstrap.")
    unc_p.add_argument(
        "--uncertainty-engine",
        choices=["legacy", "v2"],
        default="v2",
        help=("Uncertainty engine. Only v2 exists; 'legacy' is still accepted so an "
              "old command line stops with an explanation instead of a usage error."),
    )
    unc_p.add_argument(
        "--bootstrap-strategy",
        choices=["error-model", "rto", "isotopologue-gaussian"],
        default="error-model",
        help=("What each refit draws. error-model: the constants from the "
              "engine's error model (measurement + correlated model error), "
              "so the cloud checks the reported covariance less its prior "
              "part. rto: also the quantum prior's centre, so the cloud checks "
              "the reported covariance itself. isotopologue-gaussian: the "
              "legacy independent draw by the quoted sigma. Only rto's cloud "
              "is a posterior sample; for the others the interval is taken "
              "from the reported posterior and the cloud is printed as a check."),
    )
    unc_p.add_argument(
        "--seed",
        type=int,
        default=None,
        help=("Base random seed for the bootstrap, the chains and the interval's draws. "
              "Default: the config's rng_seed (42 when unset), so a config gives the "
              "same cloud every run; the bundle records the seed and its source."),
    )
    unc_p.add_argument(
        "--bootstrap-output-dir",
        default="bootstrap_v2",
        help="Output directory name under workdir for v2 bootstrap artifacts.",
    )
    unc_p.add_argument(
        "--no-bootstrap-persist",
        action="store_true",
        help="Disable bootstrap summary JSON persistence in v2 engine.",
    )
    unc_p.add_argument(
        "--laplace-regularization",
        type=float,
        default=1e-8,
        help=("Ridge added to the Laplace over the physical directions. Applies to "
              "what this command takes from the Laplace: its summary, the "
              "bootstrap's analytic and posterior columns, and an interval drawn "
              "from the reported posterior. MCMC chains and rto refits sample the "
              "objective itself and do not carry it (a note says so)."),
    )
    unc_p.add_argument(
        "--no-hessian-refresh",
        action="store_true",
        help=("Skip recomputing the quantum Hessian at the converged geometry before "
              "the widths, and at each seeding start's answer before the starts are "
              "ranked. By default each is recomputed (one extra Hessian per start, "
              "as in quantize run, and one at the end) and the fit re-converged on "
              "it; skipped, the widths use the fit's own Hessian, usually from the "
              "start of the fit, and the report says how far away it was."),
    )
    unc_p.add_argument(
        "--no-exact-curvature",
        action="store_true",
        help=("Use Gauss-Newton curvature only, also along a direction the Gauss-Newton "
              "check flags, in the fit's step, the widths, the distance to the optimum "
              "and the bootstrap gate; the same as "
              "optimizer.exact_curvature_where_flagged: false."),
    )
    unc_p.add_argument(
        "--no-laplace-persist",
        action="store_true",
        help="Disable posterior/laplace JSON persistence in v2 engine.",
    )
    unc_p.add_argument("--mcmc-thin", type=int, default=1, help="Thinning interval for v2 MCMC.")
    unc_p.add_argument("--mcmc-scale", type=float, default=0.005, help="Proposal scale for v2 MCMC.")
    unc_p.add_argument("--mcmc-adapt-every", type=int, default=100, help="Adapt interval for v2 MCMC.")
    unc_p.add_argument(
        "--mcmc-checkpoint-every",
        type=int,
        default=1000,
        help="Checkpoint cadence (steps) for v2 MCMC.",
    )
    unc_p.add_argument(
        "--mcmc-output-dir",
        default="mcmc_v2",
        help="Output directory name under workdir for v2 MCMC artifacts.",
    )
    unc_p.add_argument(
        "--no-mcmc-persist",
        action="store_true",
        help="Disable chain sample persistence for v2 MCMC.",
    )

    # --- report ---
    report_p = sub.add_parser("report", help="Rebuild report and plots from an existing run directory.")
    report_p.add_argument("run_dir", type=Path)

    # --- benchmark ---
    bench_p = sub.add_parser("benchmark", help="Run benchmark suites and compare against baselines.")
    bench_p.add_argument("suite", choices=["lam", "conformer"], help="Benchmark suite name.")
    bench_p.add_argument("--baseline", default=None,
                         help="Checked-in baseline JSON used for drift thresholds.")
    bench_p.add_argument("--output", default=None,
                         help="Path for the latest benchmark result JSON.")
    bench_p.add_argument("--history-dir", default=None,
                         help="Directory for timestamped benchmark history snapshots.")
    bench_p.add_argument("--enforce-thresholds", action="store_true",
                         help="Exit non-zero when the baseline comparison fails.")

    args = parser.parse_args(argv)
    if args.command == "benchmark":
        if args.baseline is None:
            args.baseline = str(
                lam_default_baseline_path() if args.suite == "lam" else conformer_default_baseline_path()
            )
        if args.output is None:
            args.output = str(
                lam_default_output_path() if args.suite == "lam" else conformer_default_output_path()
            )
        if args.history_dir is None:
            args.history_dir = str(
                lam_default_history_dir() if args.suite == "lam" else conformer_default_history_dir()
            )

    if args.command == "validate":
        try:
            cfg = load_config(args.config)
            validate_config(cfg)
        except ConfigError as exc:
            print(f"Config error: {exc}", file=sys.stderr)
            return 2
        # A stated group placed on the config's own coordinates, as the run
        # will place it (T-227): the run's message and exit status when it
        # cannot be, a warning when it only places in some orientations.
        sym_error, sym_warnings = stated_group_check(cfg)
        if sym_error is not None:
            print(f"Symmetry error: {sym_error}", file=sys.stderr)
            return 1
        for line in sym_warnings:
            print(line)
        _print_config_summary(cfg)
        print(f"Config OK: {args.config}")
        return 0

    if args.command == "run":
        try:
            sys.argv = ([sys.argv[0], str(args.config)] + (["--no-run-dir"] if args.no_run_dir else [])
                        + (["--no-hessian-refresh"] if args.no_hessian_refresh else [])
                        + (["--no-exact-curvature"] if args.no_exact_curvature else []))
            run_from_config_main()
            return 0
        except StatedGroupPlacementError as exc:
            # The same exit status as the traceback it replaces (T-224).
            print(f"Symmetry error: {exc}", file=sys.stderr)
            return 1
        except SystemExit as exc:
            if isinstance(exc.code, str):
                # "Config error: ..." -- the message was dropped and the code
                # mapped to 1, so the reason a config was refused never showed.
                print(exc.code, file=sys.stderr)
                return 2
            code = int(exc.code) if isinstance(exc.code, int) else 1
            if code != 0:
                print("\nRun failed. Tip: use `quantize validate <config>` for detailed config checks.", file=sys.stderr)
            return code

    if args.command == "lam-scan":
        return _cmd_lam_scan(args)

    if args.command == "lam-fit":
        return _cmd_lam_fit(args)

    if args.command == "lam-diagnose":
        return _cmd_lam_diagnose(args)

    if args.command == "uncertainty":
        return _cmd_uncertainty(args)

    if args.command == "report":
        try:
            out = rebuild_report_from_run_dir(args.run_dir)
        except ConfigError as exc:
            print(f"Report error: {exc}", file=sys.stderr)
            return 2
        print(f"Report rebuilt: {out['report_md']}")
        print(f"HTML report   : {out['report_html']}")
        print(f"Plots updated : {len(out['plots'])}")
        return 0

    if args.command == "benchmark":
        return _cmd_benchmark(args)

    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
