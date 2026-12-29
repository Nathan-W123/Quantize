#!/usr/bin/env python3
"""
Run a hybrid quantize job from a YAML or JSON config file.

Supply ``elements``, ``geometry``, and ``isotopologues`` in the config.
See ``configs/example_CO2.yaml`` or ``configs/template.yaml`` for examples.

Usage
-----
  python runner/run_from_config.py configs/example_CO2.yaml
  python -m cli run configs/example_CO2.yaml
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from paths import ensure_repo_paths

_ROOT = ensure_repo_paths(Path(__file__).resolve().parent.parent)

try:
    import numpy  # noqa: F401
except ModuleNotFoundError:
    print("NumPy is required. Install dependencies: pip install -r requirements.txt", file=sys.stderr)
    raise SystemExit(1) from None

from runner.usability import ConfigError, load_config, prepare_run_directory, validate_config


def use_gauss_newton_curvature(cfg: dict) -> dict:
    """``--no-exact-curvature``: the config with
    ``optimizer.exact_curvature_where_flagged: false`` (D-145 off), so the
    flag and the key are one setting. Call it on a validated config: the
    ``optimizer`` block is then absent, null or a mapping."""
    block = cfg.get("optimizer")
    cfg["optimizer"] = {**(block if isinstance(block, dict) else {}),
                        "exact_curvature_where_flagged": False}
    return cfg


def build_optimizer_from_config(
    cfg: dict,
    *,
    multistart: bool | None = None,
    verbose: bool = True,
    refresh_hessian: bool = True,
):
    """Build the :class:`MolecularOptimizer` a config describes, unrun.

    ``quantize uncertainty`` imported this name for as long as the subcommand
    has existed, and it was never written: the import failed, so every
    uncertainty path in the CLI was dead on arrival. The work it needs is the
    same config translation a fit does, which lived inline in
    :func:`runner.run_generic.main` and is now :func:`build_run_inputs`.

    Which geometry the optimizer starts from is the one real decision here, and
    the codebase had already made it. A config asks for ``preset["n_starts"]``
    seed geometries, and :func:`backend.multistart.select_best_result` is the
    canonical rule for choosing among their results -- lowest quantum energy
    within a spectral gate. So with ``n_starts > 1`` this runs the multistart
    the config asked for and seeds the returned optimizer at the selected
    result's geometry; the caller's own ``run()`` then converges from there,
    which is the point the uncertainty is meant to describe. Pass
    ``multistart=False`` to skip that and seed from the config geometry alone
    (or, when it sits on or near a saddle or its descent reaches no minimum,
    from the minimum it or a nudged copy of it descends to),
    which is much cheaper and gives a posterior around whatever local minimum
    that start reaches -- not the engine's answer.

    ``refresh_hessian`` (default True, D-177): each seeding start recomputes
    its Hessian at its answer and re-converges before the starts are ranked,
    as ``quantize run`` does (D-146), so both commands rank the same results
    by the same rule. Ranked before any refresh, the two picked different
    starts in 5 of 6 configs and a water dimer's answers ended 5.8 mA apart
    with widths 3.5x apart; refreshed, within 0.21 mA in 5 of 6 and 2.3 mA on
    the dimer, for one Hessian per start (+36-108% of the seeding time;
    HF/6-31G, scratchpad t87/). ``quantize uncertainty --no-hessian-refresh``
    passes False.

    The returned optimizer is *not* run: the caller decides when to spend the
    quantum chemistry, and after ``run()`` passes it to
    :func:`refit_with_regained_components`, which quantize run's starts get
    in :func:`backend.multistart._run_one_start`.
    """
    import numpy as np

    from backend.multistart import run_multistart, select_best_result
    from backend.quantize import MolecularOptimizer
    from runner.run_generic import translate_config

    # Translating the config runs no fit, so anything it raises is the
    # config's fault and says so (translate_config); the multistart below
    # runs real fits, and what they raise is not.
    inputs = translate_config(cfg, verbose=verbose)
    if inputs.get("prior_surface", "real") != "real":
        # Built here on the real surface, the optimizer would describe a
        # different fit from the one quantize run makes with this config.
        raise ConfigError("prior_surface: harmonic is only for quantize run; this command fits on "
                          "the real surface. Remove prior_surface from the config to use it.")
    kwargs = dict(inputs["optimizer_kwargs"])
    starts = inputs["starts"]
    elems = inputs["elems"]
    isotopologues = inputs["isotopologues"]
    name = inputs["name"]
    preset = inputs["preset"]

    if multistart is None:
        multistart = len(starts) > 1
    # One coordinate set for every start, decided over all of them, as
    # quantize run decides it (D-148): left as "auto", the optimizer built
    # below would decide again at the selected start alone, and a start in a
    # higher point group could drop the dihedrals the others needed.
    from backend.multistart import (
        _shared_bond_offset_tilt,
        _shared_dihedral_choice,
        _shared_held_corrections,
        _shared_start_symmetry,
    )
    # One held correction table for the seeding starts and the optimizer
    # returned (D-182), as quantize run shares it across its starts; built
    # here so the returned optimizer does not optimise and build it again.
    _held = {}
    kwargs = _shared_held_corrections(starts, elems, isotopologues, kwargs, capture=_held)
    # Every start in the first start's point group when it is a minimum, as
    # quantize run does (page item 25, D-277); the coordinate set is then
    # decided over the starts actually fitted.
    starts, _start_symmetry = _shared_start_symmetry(starts, elems, kwargs, _held,
                                                    isotopologues=isotopologues)
    # A nudged start a stated group cannot be placed on is taken from its
    # projection onto start 1's group, as quantize run does (T-228), before
    # the dihedral choice builds an optimizer on every start.
    from backend.multistart import _place_stated_group_on_nudged_starts
    starts, _start_symmetry = _place_stated_group_on_nudged_starts(
        starts, elems, kwargs.get("symmetry", "auto"), _start_symmetry)
    from backend.multistart import _dihedrals_auto
    dihedrals_auto = _dihedrals_auto(kwargs)
    kwargs = _shared_dihedral_choice(starts, elems, isotopologues, kwargs)
    # The same bond-class offset tilt quantize run fits on (page item 20,
    # D-273), so the widths this reports describe the same surface.
    kwargs, _offsets_info = _shared_bond_offset_tilt(elems, kwargs, inputs.get("bond_offsets", "off"), _held,
                                                     targets=inputs.get("bond_targets", "offsets"),
                                                     reference_cache_dir=inputs.get("reference_cache_dir"))

    coords = np.asarray(starts[0], dtype=float)
    if multistart and len(starts) > 1:
        results = run_multistart(
            starts=starts,
            elems=elems,
            isotopologues=isotopologues,
            optimizer_kwargs=kwargs,
            max_workers=min(int(preset["max_workers"]), int(preset["n_starts"])),
            job_name=name,
            refresh_hessian=bool(refresh_hessian),
        )
        best = select_best_result(results, spectral_gate_abs=0.05, spectral_gate_rel=2.0)
        coords = np.asarray(best["coords"], dtype=float)
        if verbose:
            print(
                f"[{name}] seeding from the best of {len(starts)} starts "
                f"(select_best_result: energy within the spectral gate)"
            )
    else:
        # Start 1 is the config geometry unless the shared start symmetry
        # replaced it by the minimum its descent reached (B4(a)). When start
        # 1's descent reached no minimum (a saddle, B4(c), or a stop short of
        # a stationary point) and a later start's did, that start holds the
        # minimum and the fit starts there, as quantize run's best start
        # would (B4(g)).
        seeded = (_start_symmetry.get("seeded_start")
                  if isinstance(_start_symmetry, dict) else None)
        if isinstance(seeded, int) and 1 < seeded <= len(starts):
            coords = np.asarray(starts[seeded - 1], dtype=float)
        if verbose and len(starts) > 1:
            where = ("the minimum the config geometry descended to (it sat on or near a saddle)"
                     if seeded == 1 else
                     f"the minimum reached from start {seeded} (the config geometry's descent "
                     f"reached no minimum)" if isinstance(seeded, int) and 1 < seeded <= len(starts)
                     else "the config geometry")
            print(
                f"[{name}] multistart skipped: seeding from {where}, so "
                f"this is a local minimum, not the {len(starts)}-start selection"
            )

    # run_multistart pops these two and turns them into a per-start workdir;
    # MolecularOptimizer itself takes neither, so a single build has to do the
    # same or the constructor raises TypeError on base_workdir.
    base_workdir = kwargs.pop("base_workdir", ".")
    kwargs.pop("job_name", None)
    workdir = os.path.join(str(base_workdir), "single", str(name))
    os.makedirs(workdir, exist_ok=True)
    kwargs["workdir"] = workdir
    kwargs.setdefault("psi4_output_file", os.path.join(workdir, "psi4.out"))

    build = _ConfigRebuild(elems, isotopologues, kwargs)
    # A single fit has no other start to escape a saddle by (B4(i)); a stated
    # group would symmetrise a step off it straight back.
    from backend.multistart import _stated_group
    build.single_fit = not (multistart and len(starts) > 1)
    build.stated_group = _stated_group(kwargs.get("symmetry"))
    build.dihedrals_auto = dihedrals_auto
    opt = build(coords)
    # How to rebuild it at another geometry with everything else the same,
    # for refit_with_regained_components.
    opt._config_rebuild = build
    return opt


class _ConfigRebuild:
    """The optimizer build_optimizer_from_config made, at another geometry.
    A class, not a closure: the bootstrap sends the optimizer to worker
    processes, and a closure does not pickle."""

    def __init__(self, elems, isotopologues, kwargs):
        self.elems, self.isotopologues, self.kwargs = elems, isotopologues, kwargs
        self.single_fit, self.stated_group = True, False
        # The configured dihedrals were "auto" (backend.multistart._step_off_kwargs).
        self.dihedrals_auto = False

    def __call__(self, at, kwargs=None):
        import numpy as np

        from backend.quantize import MolecularOptimizer
        return MolecularOptimizer(coords=np.asarray(at, dtype=float).copy(), elems=self.elems,
                                  isotopologues=self.isotopologues,
                                  **(self.kwargs if kwargs is None else kwargs))

    def step_off(self, at):
        """The refit off a saddle at ``at``: an "auto" dihedral setting is
        decided again there (backend.multistart._step_off_kwargs)."""
        from backend.multistart import _step_off_kwargs
        return self(at, _step_off_kwargs(self.kwargs, getattr(self, "dihedrals_auto", False)))

    def as_built(self, opt):
        """This rebuild with the coordinate set ``opt`` settled on (itself
        unless the dihedrals were "auto")."""
        if not getattr(self, "dihedrals_auto", False):
            return self
        out = _ConfigRebuild(self.elems, self.isotopologues,
                             {**self.kwargs, "ic_use_dihedrals": bool(opt._ic_use_dihedrals)})
        out.single_fit, out.stated_group = self.single_fit, self.stated_group
        return out


def refit_with_regained_components(opt, *, label: str = "uncertainty"):
    """After ``opt.run()``: refit from the answer when it observes components
    the start geometry could not, as quantize run refits each start (B4(e)).

    An optimizer is sanitized at the geometry it is built at, so one built at a
    near-linear start drops A and never sees it again, however far the fit
    bends. quantize run refits such a start from its answer; with one start (a
    1-start preset) or ``multistart=False``, quantize uncertainty fitted the
    trimmed data (water from 178 deg: 105.0158 deg against the bent answer
    105.0921 deg through quantize uncertainty; B4(g)).

    Returns ``(optimizer, regained, error)``: the refitted and run optimizer
    and the components it regained, or ``opt`` itself with ``regained`` empty
    when nothing was regained or ``opt`` was not built by
    :func:`build_optimizer_from_config`. A refit that raises keeps ``opt``
    and returns the error, as quantize run keeps the first fit.
    """
    rebuild = getattr(opt, "_config_rebuild", None)
    regained = opt.components_regained() if rebuild is not None else {}
    if not regained:
        return opt, {}, None
    what = "; ".join(f"{n}: {', '.join(c)}" for n, c in regained.items())
    print(f"[{label}] the answer observes components dropped at the start geometry "
          f"({what}); refitting from the answer with them.")
    try:
        refit = rebuild(opt.coords)
        refit.run()
    except Exception as exc:  # a failed refit must not lose the fit
        error = f"{type(exc).__name__}: {exc}"
        print(f"[{label}] warning: the refit failed ({error}); keeping the fit without "
              f"those components.")
        return opt, regained, error
    refit._config_rebuild = rebuild
    return refit, regained, None


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="Run quantize from a YAML or JSON config (requires 'elements' + 'isotopologues').",
    )
    parser.add_argument(
        "config",
        type=Path,
        help="Path to YAML or JSON config file",
    )
    parser.add_argument(
        "--no-run-dir",
        action="store_true",
        help="Do not create a managed output run directory.",
    )
    parser.add_argument(
        "--no-hessian-refresh",
        action="store_true",
        help="Keep each start's own quantum Hessian instead of recomputing it at the answer.",
    )
    parser.add_argument(
        "--no-exact-curvature",
        action="store_true",
        help="Gauss-Newton curvature only (optimizer.exact_curvature_where_flagged: false).",
    )
    args = parser.parse_args()
    cfg_path = args.config.resolve()
    try:
        cfg = load_config(cfg_path)
        validate_config(cfg)
        if args.no_exact_curvature:
            use_gauss_newton_curvature(cfg)
        if not args.no_run_dir:
            run_dir = prepare_run_directory(cfg, cfg_path)
            print(f"[run_from_config] run_dir={run_dir}")
    except ConfigError as exc:
        raise SystemExit(f"Config error: {exc}") from None

    from runner.run_generic import main as generic_main

    generic_main(cfg, refresh_hessian=not args.no_hessian_refresh)


if __name__ == "__main__":
    from backend.symmetry import StatedGroupPlacementError
    try:
        main()
    except StatedGroupPlacementError as exc:   # as quantize run prints it (T-224)
        sys.exit(f"Symmetry error: {exc}")


def step_off_saddle(opt, *, refresh: bool = True, label: str = "uncertainty"):
    """After the fit (and its Hessian refresh): whether the answer sits on a
    saddle of the fit (MolecularOptimizer.answer_saddle), and, for a single fit built by
    :func:`build_optimizer_from_config` without a stated point group, one step
    off it downhill and a refit, as quantize run's one-start runs do (B4(i)).

    Returns ``(optimizer, record)``: ``record`` is None when the curvature at
    the answer cannot be told (MolecularOptimizer.answer_saddle), else
    backend.multistart._saddle_record's for the optimizer returned. The
    step-off is kept only when its answer is lower in the fit's own objective;
    a step-off that fails or is rejected keeps ``opt``
    (backend.multistart._step_off_saddle, which quantize run's starts use).
    """
    info = opt.answer_saddle()
    if info is None:
        return opt, None
    from backend.multistart import _saddle_record, _step_off_saddle
    rebuild = getattr(opt, "_config_rebuild", None)
    if (not info["saddle"] or rebuild is None or not getattr(rebuild, "single_fit", False)
            or getattr(rebuild, "stated_group", False)):
        return opt, _saddle_record(info)
    new, record, off_refresh = _step_off_saddle(opt, info, getattr(rebuild, "step_off", rebuild),
                                                refresh=refresh, prefix=f"[{label}]")
    if record.get("stepped_off_from"):
        as_built = getattr(rebuild, "as_built", None)
        new._config_rebuild = rebuild if as_built is None else as_built(new)
        record["step_off_hessian_refresh"] = off_refresh
    return new, record
