import contextlib
import io
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from backend.quantize import MolecularOptimizer, _kabsch_align
from backend.registry import get_backend

#: Two starts are near-tied when their quantum energies at their answers differ
#: by no more than this (Hartree), and far apart when, aligned, some atom
#: differs by more than NEAR_TIE_DISTANCE_ANG. The energy is the fit's own
#: quadratic model at the answer (free): measured through `cli run` on 30
#: starts (T-23) it is within 5.6e-6 Ha (median) and 2.5e-5 (90th percentile)
#: of the true energy there; the tie is twice that. 2 mA leaves out the
#: 0.15-1.2 mA pairs that differ only by where each fit stopped.
NEAR_TIE_ENERGY_HA = 5e-5
NEAR_TIE_DISTANCE_ANG = 2e-3


def _spectral_isotopologue_snapshot(opt):
    """Copy optimizer spectral targets after run (e.g. ORCA rovib-updated alphas)."""
    snap = []
    for iso in opt.spectral.isotopologues:
        snap.append(
            {
                "name": str(iso["name"]),
                "masses": np.asarray(iso["masses"], dtype=float).tolist(),
                "obs_constants": np.asarray(iso["obs_constants"], dtype=float).tolist(),
                "sigma_constants": np.asarray(iso["sigma_constants"], dtype=float).tolist(),
                "alpha_constants": np.asarray(iso["alpha_constants"], dtype=float).tolist(),
                "component_indices": np.asarray(iso["component_indices"], dtype=int).tolist(),
                "torsion_sensitive": bool(iso.get("torsion_sensitive", False)),
            }
        )
    return snap


def _run_one_start(payload):
    idx = payload["idx"]
    coords = np.asarray(payload["coords"], dtype=float)
    elems = payload["elems"]
    isotopologues = payload["isotopologues"]
    kwargs = dict(payload["optimizer_kwargs"])

    base_workdir = kwargs.pop("base_workdir", ".")
    job_name = kwargs.pop("job_name", "multistart")
    start_dir = os.path.join(base_workdir, "multistart_runs", job_name, f"start_{idx:02d}")
    os.makedirs(start_dir, exist_ok=True)
    kwargs["workdir"] = start_dir
    kwargs.setdefault("psi4_output_file", os.path.join(start_dir, "psi4.out"))
    from backend.quantum_cache import tally as _qtally  # pylint: disable=import-outside-toplevel
    _qtally0 = _qtally()

    opt = MolecularOptimizer(coords=coords, elems=elems, isotopologues=isotopologues, **kwargs)
    final_coords = opt.run()
    # A start that dropped components at its own geometry (A at a linear
    # start) and then left it is refitted once from its answer with them, so
    # every start fits the same data and is ranked on it (B4(e)).
    regained = opt.components_regained(final_coords)
    regain_error = None
    if regained:
        what = "; ".join(f"{n}: {', '.join(c)}" for n, c in regained.items())
        print(f"[multistart] start {idx}: the answer observes components dropped at the start "
              f"({what}); refitting from the answer with them.")
        try:
            refit = MolecularOptimizer(coords=np.asarray(final_coords, dtype=float).copy(),
                                       elems=elems, isotopologues=isotopologues, **kwargs)
            refit_coords = refit.run()
        except Exception as exc:  # a failed refit must not lose the fit
            regain_error = f"{type(exc).__name__}: {exc}"
            print(f"[multistart] start {idx}: the refit failed ({regain_error}); keeping the "
                  f"fit without those components.")
        else:
            opt, final_coords = refit, refit_coords
    # One more quantum Hessian at the answer, and re-converge on it (D-146):
    # the fit computes its Hessian on its own schedule, usually near its
    # start, and the answer is fitted on that curvature and the quantum
    # weight it sets. Before anything below reads the fit.
    hessian_refresh = None
    if payload.get("refresh_hessian"):
        try:
            hessian_refresh = opt.refresh_hessian_at_answer()
        except Exception as exc:  # a failed refresh must not lose the fit
            hessian_refresh = {"error": f"{type(exc).__name__}: {exc}"}
        # Where the optimizer now stands, also after a pass that moved it
        # and then a failure: everything below reads the optimizer, so the
        # reported coordinates have to be its own.
        final_coords = np.asarray(opt.coords, dtype=float).copy()
        # The refresh can be what bends a start out of the line: water
        # started exactly linear under a stated C2v ended its first fit
        # still linear (nothing regained) and the passes took it to 105
        # degrees, fitted without A (B4(e), T-214). Asked again once here;
        # a start refitted above is not refitted twice.
        if not regained:
            try:
                late = opt.components_regained(final_coords)
            except Exception:  # a diagnostic must not lose the fit (a failed refresh's coords)
                late = {}
            if late:
                what = "; ".join(f"{n}: {', '.join(c)}" for n, c in late.items())
                print(f"[multistart] start {idx}: after the Hessian refresh the answer observes "
                      f"components dropped at the start ({what}); refitting from it with them.")
                # Recorded as the refit above records it: what was regained,
                # with regain_error if the refit fails.
                regained = late
                try:
                    refit = MolecularOptimizer(coords=final_coords.copy(), elems=elems,
                                               isotopologues=isotopologues, **kwargs)
                    refit.run()
                except Exception as exc:  # a failed refit must not lose the fit
                    regain_error = f"{type(exc).__name__}: {exc}"
                    print(f"[multistart] start {idx}: the refit failed ({regain_error}); "
                          f"keeping the fit without those components.")
                else:
                    opt = refit
                    try:
                        hessian_refresh = opt.refresh_hessian_at_answer()
                    except Exception as exc:  # a failed refresh must not lose the fit
                        hessian_refresh = {"error": f"{type(exc).__name__}: {exc}"}
                    final_coords = np.asarray(opt.coords, dtype=float).copy()
    # Whether the answer is a saddle of the fit, read from the Hessian just
    # refreshed there (B4(i)); a run of one start steps off it downhill once
    # and refits, since no other start can escape it.
    answer_saddle = None
    try:
        saddle = opt.answer_saddle(final_coords)
    except Exception:  # a diagnostic must not lose the fit
        saddle = None
    if saddle is not None:
        answer_saddle = _saddle_record(saddle)
    if saddle is not None and saddle["saddle"] and payload.get("step_off_saddle"):
        opt, answer_saddle, off_refresh = _step_off_saddle(
            opt, saddle,
            lambda at: MolecularOptimizer(
                coords=at, elems=elems, isotopologues=isotopologues,
                **_step_off_kwargs(kwargs, payload.get("dihedrals_auto", False))),
            refresh=bool(payload.get("refresh_hessian")), prefix=f"[multistart] start {idx}:")
        if answer_saddle.get("stepped_off_from"):
            final_coords = np.asarray(opt.coords, dtype=float).copy()
            hessian_refresh = off_refresh
    # What the corrections behind this start's targets leave out (D-421).
    try:
        modes_left_out = opt.correction_modes_left_out()
    except Exception:  # a diagnostic must not lose the fit
        modes_left_out = {}
    outside_group = outside_group_record(getattr(opt, "symmetry", None), final_coords,
                                         opt.history)
    last = opt.history[-1] if opt.history else {}
    # The quantum energy at the start's last quantum point, not at
    # final_coords -- see select_best_result.
    _e = last.get("energy", np.inf)
    _fr = last.get("freq_rms", np.inf)
    # The energy at the answer itself, from the fit's own quadratic model of
    # the quantum surface (no quantum call); near_tied_starts compares these.
    _e_answer = None
    if not opt.spectral_only and opt.quantum is not None:
        try:
            _e_answer = float(opt.quantum_prior_energy(np.asarray(final_coords, dtype=float),
                                                       use_proxy=True))
        except Exception:  # a diagnostic must not lose the fit
            _e_answer = None

    # ── Acceptance-rate diagnostics ───────────────────────────────────────────
    n_iters = len(opt.history)
    n_accepted = sum(1 for h in opt.history if h.get("accepted", False))
    accept_rate = float(n_accepted) / max(1, n_iters)

    # ── SVD diagnostics (final iteration that has singular-value data) ────────
    svd_summary: dict = {}
    last_svs = None
    final_rank = None
    for h in reversed(opt.history):
        if h.get("internal_singular_values") is not None:
            last_svs = h["internal_singular_values"]
            final_rank = h.get("internal_rank") or h.get("rank")
            break
    if last_svs is None:
        for h in reversed(opt.history):
            if h.get("rank") is not None:
                final_rank = h["rank"]
                break
    if last_svs is not None and final_rank is not None:
        sv = np.asarray(last_svs, dtype=float)
        sv_pos = sv[sv > 0]
        cond = float(sv_pos[0] / sv_pos[-1]) if sv_pos.size > 1 else float("inf")
        sv_gap = (
            float(sv[final_rank - 1] / sv[final_rank])
            if (final_rank > 0 and final_rank < len(sv) and sv[final_rank] > 0)
            else None
        )
        svd_summary = {
            "final_rank": int(final_rank),
            "condition_number": cond,
            "sv_max": float(sv[0]),
            "sv_min_kept": float(sv[final_rank - 1]) if final_rank > 0 else None,
            "sv_gap": sv_gap,
        }

    # The fit's own posterior, while the optimizer that produced it still
    # exists: once this returns only the result dict crosses back, and a
    # posterior rebuilt from that dict -- which is what the run report used to
    # do -- describes whatever objective the rebuild assumes, not the fit's.
    try:
        posterior = opt.internal_coordinate_posterior()
    except Exception as exc:  # a reporting failure must not lose the fit
        posterior = {"error": f"{type(exc).__name__}: {exc}"}
    # The fit's own weighted spectral Jacobian at its answer, for the
    # report's identifiability table: an engine rebuilt from the snapshot has
    # none of the fit's weighting (correlated rows, floors, robust and
    # component weights).
    try:
        _j_answer = np.asarray(opt.spectral.stacked(np.asarray(final_coords, dtype=float))[0],
                               dtype=float)
    except Exception:  # a reporting aid must not lose the fit
        _j_answer = None

    # What output.cache_dir saved this start (D-473); printed only, so the
    # exports are the same with the cache or without it.
    from backend.quantum_cache import tally_line as _qline  # pylint: disable=import-outside-toplevel
    _qmsg = _qline(_qtally0, _qtally())
    if _qmsg:
        print(f"[multistart] start {idx}: {_qmsg}", flush=True)
    return {
        "idx": idx,
        "coords": final_coords,
        "posterior": posterior,
        "start_coords": np.asarray(coords, dtype=float).copy(),
        "freq_rms": float(_fr if _fr is not None else np.inf),
        "energy": float(_e if _e is not None else np.inf),
        "energy_at_answer_model": _e_answer,
        "history": opt.history,
        "workdir": start_dir,
        "spectral_isotopologues_snapshot": _spectral_isotopologue_snapshot(opt),
        "spectral_jacobian_at_answer": _j_answer,
        "components_regained": regained or None,
        "components_regained_error": regain_error,
        "conformer_diagnostics": opt.spectral.conformer_diagnostics(),
        "conformer_summary": opt.conformer_summary,
        "n_iterations": n_iters,
        "n_accepted": n_accepted,
        "accept_rate": accept_rate,
        "svd_summary": svd_summary,
        "hessian_refresh": hessian_refresh,
        "answer_saddle": answer_saddle,
        "correction_modes_left_out": modes_left_out,
        "outside_group": outside_group,
    }


#: How far an atom may sit from the fit's point group before the answer is
#: reported as outside it (Angstrom). An accepted step is projected onto the
#: group exactly, so an answer any fit reached sits within rounding of it.
OUTSIDE_GROUP_TOL_ANG = 1e-4


def outside_group_record(symmetry, coords, history=None):
    """Whether an answer sits outside the point group its fit was held to
    (B14), or None when it does not or no group was held.

    The fit projects each trial step onto the group, not its start: under a
    stated group start 1 is fitted as given (symmetrize_starts, D-277). From a
    start off the group every projected step can be rejected, and the fit
    then ends where it began, outside the group it was told to hold (so can a
    nudged start fitted as built). Returns
    ``{"point_group", "max_atom_off_ang", "n_accepted", "n_iterations"}``.
    """
    if symmetry is None:
        return None
    try:
        x = np.asarray(coords, dtype=float)
        off = float(np.max(np.linalg.norm(np.asarray(symmetry.symmetrize(x)) - x, axis=1)))
    except Exception:  # a diagnostic must not lose the fit
        return None
    if not np.isfinite(off) or off <= OUTSIDE_GROUP_TOL_ANG:
        return None
    hist = list(history or [])
    return {"point_group": str(getattr(symmetry, "point_group", "?")),
            "max_atom_off_ang": off,
            "n_accepted": sum(1 for h in hist if h.get("accepted", False)),
            "n_iterations": len(hist)}


def outside_group_note(record):
    """The sentence a run, its report and the uncertainty bundle print for
    an outside_group_record."""
    pg = record.get("point_group", "?")
    # The distance is to the fit's own projection (its frame is fixed), so it
    # can exceed the distance to the nearest structure in the group in any
    # orientation (0.065 vs 0.027 A for water 1.00/0.92 A, T-222).
    note = (f"the answer is outside the point group its fit was held to ({pg}): an atom sits "
            f"{float(record['max_atom_off_ang']):.3g} A from the nearest structure its {pg} "
            f"constraint allows")
    if record.get("n_iterations") and not record.get("n_accepted"):
        note += (f", and the fit accepted none of its {record['n_iterations']} steps, so it is "
                 f"the start as given, not a fit")
    return note + f". Give a start in {pg}."


def _saddle_record(info, **extra):
    """The answer_saddle record a result and the uncertainty bundle carry."""
    rec = {"saddle": None, "lowest_curvature_rel": None, "objective_curvature_rel": None}
    if info is not None:
        rec.update({k: info.get(k) for k in rec})
    rec.update({"stepped_off_from": None, "step_off": None})
    rec.update(extra)
    return rec


def _step_off_saddle(opt, saddle, build, *, refresh, prefix):
    """Step off a saddle at ``opt``'s answer downhill once and refit (B4(i)).

    ``saddle`` is ``opt.answer_saddle()``; ``build(coords)`` makes a fresh
    optimizer with the fit's own settings. The step-off is kept only when its
    answer is lower in the fit's own objective (fit_objective, both answers at
    ``opt``'s quantum weight); its own answer_saddle is then reported, a
    saddle again included. Otherwise, or when it raises, ``opt`` is kept.
    Returns ``(optimizer, record, its Hessian refresh or None)``; ``record``
    is _saddle_record's for the optimizer returned.
    """
    record = _saddle_record(saddle)
    print(f"{prefix} the answer is not a minimum of the fit: its objective curves downward "
          f"along a mode of the quantum Hessian ({saddle['objective_curvature_rel']:.2g} "
          f"of the quantum prior's largest curvature); stepping off downhill and refitting.")
    try:
        off = build(np.asarray(opt.coords, dtype=float) + opt.saddle_step(saddle))
        off.run()
        off_refresh = off.refresh_hessian_at_answer() if refresh else None
        off_saddle = off.answer_saddle()
        weight = opt.quantum_prior_weight()
        change = float(off.fit_objective(weight)) - float(opt.fit_objective(weight))
    except Exception as exc:  # a failed step-off must not lose the fit
        record["step_off"] = f"failed ({type(exc).__name__}: {exc})"
        print(f"{prefix} warning: the step off the saddle failed ({type(exc).__name__}: {exc}); "
              f"keeping the saddle.")
        return opt, record, None
    if change < 0.0:
        return off, _saddle_record(
            off_saddle, objective_change=change, step_off="taken",
            stepped_off_from={k: saddle[k] for k in ("lowest_curvature_rel",
                                                     "objective_curvature_rel")}), off_refresh
    record.update(step_off="rejected: its answer is no lower in the fit's objective",
                  objective_change=change)
    print(f"{prefix} the step off the saddle was rejected: its answer is no lower in the fit's "
          f"objective ({change:+.3g}); keeping the saddle.")
    return opt, record, None


def _stated_group(setting):
    """Whether a symmetry setting states a point group that constrains (not
    None, "", "auto" or C1, which imposes nothing): a stated group holds every
    fit in it, so a step off a saddle outside it would be symmetrised straight
    back."""
    return isinstance(setting, str) and setting.strip().lower() not in ("", "auto", "c1")


def _shared_held_corrections(starts, elems, isotopologues, kwargs, capture=None):
    """Build the held correction table once, at the correction level's minimum,
    and hand it to every start (D-182): one optimisation and one cubic per run
    instead of one per start (water at HF/6-31G, 3 starts: 25 Hessians against
    228 when they followed the fit). The starts are tried in order until one
    reaches a minimum: a symmetric start can stop on a saddle (planar NH3 at
    HF/STO-3G) where a jittered one need not. At a separate correction level,
    where the table is built at any stationary point, a saddle is passed over
    the same way and kept only when no start reaches a minimum, or when a
    later start's probe fails (B4(c)). When no start reaches a stationary
    point, every start builds its corrections at its own Hessian instead, as
    before.

    The probe works in the run's own directory (multistart_runs/<job>/
    corrections), so a file-writing backend (ORCA) does not write to the
    process's working directory.
    """
    if not starts or kwargs.get("held_correction_table") is not None:
        return kwargs
    if not kwargs.get("harmonic_from_hessian") or kwargs.get("spectral_only"):
        return kwargs
    if not kwargs.get("corrections_at_theory_minimum", True) and not (
            kwargs.get("correction_method") or kwargs.get("correction_basis")):
        return kwargs
    probe_kw = {k: v for k, v in kwargs.items() if k not in ("base_workdir", "job_name")}
    probe_dir = os.path.join(kwargs.get("base_workdir", "."), "multistart_runs",
                             str(kwargs.get("job_name", "multistart")), "corrections")
    os.makedirs(probe_dir, exist_ok=True)
    probe_kw["workdir"] = probe_dir
    probe_kw.setdefault("psi4_output_file", os.path.join(probe_dir, "psi4.out"))
    def held(probe, k):
        if capture is not None:
            # What the bond-offset tilt starts from (_shared_bond_offset_tilt):
            # the real fit-level backend, its minimum and the Hessian there.
            capture["backend"] = probe._corr_backend
            capture["corr_at_fit_level"] = bool(getattr(probe, "_corr_at_fit_level", False))
            capture["min_coords"] = np.asarray(probe._corr_table[0], dtype=float)
            capture["min_hessian_bohr"] = getattr(probe, "_corr_min_hessian_bohr", None)
            # Which start reached it, and whether it is a minimum at a
            # separate correction level too: _shared_start_symmetry takes
            # the run's point group from the first start only when it did.
            capture["from_start"] = k + 1
            capture["min_is_saddle"] = bool(getattr(probe, "_corr_min_is_saddle", False))
        return {**kwargs, "held_correction_table": probe._corr_table}

    # A saddle (at a separate correction level, where the table is built at
    # any stationary point) is the fallback, not the answer: the next start is
    # tried, as after no minimum, and the first saddle is kept only when no
    # start reaches a minimum (B4(c): planar NH3 with HF/6-31G corrections
    # stopped on the D3h saddle from start 1, and every fit stayed planar).
    first_saddle = None
    from backend.quantum_cache import tally as _qtally, tally_line as _qline  # pylint: disable=import-outside-toplevel
    _qtally0 = _qtally()

    def held(probe, k, _held=held):
        _qmsg = _qline(_qtally0, _qtally())
        if _qmsg:
            print(f"[multistart] held corrections: {_qmsg}", flush=True)
        return _held(probe, k)

    for k, start in enumerate(starts):
        try:
            probe = MolecularOptimizer(coords=_probe_start(starts, k, elems, kwargs.get("symmetry", "auto")),
                                       elems=list(elems), isotopologues=isotopologues, **probe_kw)
            if probe._corr_backend is None:
                return kwargs
            table = probe._correction_level_table()
        except Exception as exc:
            if first_saddle is None:
                raise
            # Looking past a saddle must not lose the run where taking the
            # saddle would not have (an SCF that fails to converge from a
            # later start): the saddle's table is kept.
            print(f"[multistart] the held-corrections probe from start {k + 1} failed "
                  f"({type(exc).__name__}: {exc}); keeping the saddle reached from start "
                  f"{first_saddle[1] + 1}.")
            return held(*first_saddle)
        if table is not None:
            if not getattr(probe, "_corr_min_is_saddle", False):
                return held(probe, k)
            if first_saddle is None:
                first_saddle = (probe, k)
            if k + 1 < len(starts):
                print(f"[multistart] the stationary point reached from start {k + 1} for the "
                      f"held corrections is a saddle; trying start {k + 2}.")
            continue
        if k + 1 < len(starts):
            print(f"[multistart] no minimum reached from start {k + 1} for the held "
                  f"corrections; trying start {k + 2}.")
    if first_saddle is not None:
        return held(*first_saddle)
    return {**kwargs, "corrections_at_theory_minimum": False}


def _shared_bond_offset_tilt(elems, kwargs, setting, capture, targets="offsets", reference_cache_dir=None):
    """Build the bond-class offset tilt once per run and hand it to every start
    (page item 20, D-273; backend.spectral.bond_offset_tilt).

    ``setting`` is "auto", "on" or "off" (``bond_offsets`` in the config).
    ``targets`` is "offsets" (the level's class table) or "mp2" (the
    molecule's own MP2(fc)/cc-pVTZ minimum, ``bond_targets: mp2``, page item
    26, D-284; needs no table, so it applies at any level).
    ``reference_cache_dir`` (output.cache_dir, opt-in, D-471): where the mp2
    reference minimum is read from and stored (None: no cache).
    ``capture`` is what ``_shared_held_corrections`` recorded: the real
    fit-level backend, its minimum and the Hessian there. Returns
    ``(kwargs, info)``; ``kwargs`` gains ``quantum_tilt`` when the tilt is made,
    and ``info`` says what was done or why not, for the run report.
    """
    from backend.spectral import bond_offset_tilt as _bot
    from backend.spectral.prior_widths import level_for_backend
    targets = _bot.resolve_targets(targets)
    info = {"setting": setting, "applied": False, "targets": targets}
    if kwargs.get("quantum_tilt") is not None:
        # Built by the caller (quantize uncertainty builds it beside its own
        # held corrections, then seeds from a multistart).
        info.update(applied=True, reason="tilt supplied by the caller",
                    level=kwargs["quantum_tilt"].get("level"))
        return kwargs, info
    if setting == "off":
        if targets != "offsets":
            raise ValueError(f"bond_targets: {targets} needs the tilt, but bond_offsets is false")
        info["reason"] = "bond_offsets: false"
        return kwargs, info
    method, basis = level_for_backend(kwargs.get("quantum_backend", "Psi4"), kwargs.get("orca_method"),
                                      kwargs.get("orca_basis"), kwargs.get("psi4_method"),
                                      kwargs.get("psi4_basis"))
    info["level"] = f"{method}/{basis}"
    why = None
    if kwargs.get("spectral_only"):
        why = "spectral-only fit (no quantum surface to tilt)"
    elif not capture or capture.get("min_hessian_bohr") is None:
        why = "no held theory minimum (the corrections were not built at one)"
    elif not capture.get("corr_at_fit_level"):
        why = "the corrections are at a separate level, so the fit level's minimum was not computed"
    if why is not None:
        if (setting == "on" and targets == "offsets"
                and _bot.offsets_for_level(method, basis)[0] is None):
            raise ValueError(f"bond_offsets: true, but there are no bond-class offsets for {method}/{basis}")
        info["reason"] = why
        if setting == "on" or targets != "offsets":
            asked = "bond_offsets: true" if targets == "offsets" else f"bond_targets: {targets}"
            print(f"[offsets] WARNING: {asked}, but not applied: {why}.")
        return kwargs, info
    reference = (_bot.make_reference_backend(kwargs, elems) if targets != "offsets" else None)
    tilt, info = _bot.setup_tilt(capture["backend"], list(elems), capture["min_coords"],
                                 capture["min_hessian_bohr"], method, basis, setting=setting,
                                 targets=targets, reference_backend=reference,
                                 reference_cache_dir=reference_cache_dir)
    if tilt is None:
        if info.get("reason") and not info.get("warned"):
            print(f"[offsets] not applied: {info['reason']}.")
        return kwargs, info
    return {**kwargs, "quantum_tilt": tilt}, info


def symmetrize_starts(starts, elems, symmetry):
    """Give every start the point group of the first (page item 25, D-277).

    ``quantize run`` fits its first start from the given geometry (usually the
    theory minimum) and the others from copies with every atom nudged by
    N(0, 0.03 A) per coordinate. With ``symmetry="auto"`` each fit detects its
    point group from its own start, at a 0.05 A tolerance, so a nudged start
    often lost part or all of the molecule's symmetry (28 of 44 default runs,
    T-141) and was fitted under fewer constraints. When the run then reported
    such a start, the bonds were the same but the widths carried the directions
    the lost symmetry no longer fixed (B3LYP maleic anhydride, median width
    6.73 mA against 4.10 from its symmetric start).

    Here the group is read once, from the first start, and every later start
    is projected onto that group's symmetric subspace (the nearest symmetric
    geometry, about its own centroid), so it keeps only the part of its nudge
    the symmetry allows and its own detection finds the same group. The first
    start is returned as given. ``symmetry`` is the run's setting: None (no
    symmetry imposed) returns the starts unchanged, and so does a first start
    in C1; a group label imposes that group, as each fit then does.

    ``symmetry`` is a point-group label or "auto"; None or anything else
    imposes nothing. Returns ``(starts, info)``; ``info`` is None when nothing
    was imposed, and otherwise names the group and the largest move any start
    took (A).

    A run calls this through _shared_start_symmetry, which first makes sure
    the first start leads to a minimum in its own group: from a symmetric
    saddle every start would be held to the saddle's group.
    """
    starts = [np.asarray(s, dtype=float) for s in starts]
    if symmetry is None or not isinstance(symmetry, str) or len(starts) < 2:
        return starts, None
    from backend.symmetry import create_symmetry
    sym = create_symmetry(symmetry, list(elems), starts[0])
    if sym.point_group == "C1":
        return starts, None
    out = [starts[0]] + [sym.symmetrize(s) for s in starts[1:]]
    moved = max(float(np.max(np.linalg.norm(o - s, axis=1))) for o, s in zip(out[1:], starts[1:]))
    return out, {"point_group": sym.point_group, "max_move_ang": moved}


def _start_group_min_tol():
    """Largest distance (A, per atom, after alignment) between the minimum the
    held corrections' probe reached from start 1 and its projection onto start
    1's point group for that group to be imposed on every start: the
    tolerance the engine reads a point group at (DETECT_TOL_ANG, 0.05 A). A
    geometry detection reads as having the group projects onto it by less
    than that. The theory minima in the cache sit up to 0.015 A off their
    group (HF formaldehyde and thiirane, B3LYP ketene and formaldehyde); NH3
    started 0.02 A off planar (read D3h) descends to a pyramid ~0.3 A off."""
    from backend.symmetry import DETECT_TOL_ANG
    return float(DETECT_TOL_ANG)


def _shared_start_symmetry(starts, elems, kwargs, capture, isotopologues=None):
    """The starts a run fits: every start in the first start's point group
    (symmetrize_starts) when the first start is known to lead to a minimum in
    that group, and the nudged starts as built otherwise (page item 25, D-277).

    ``capture`` is what _shared_held_corrections recorded. Its probe descends
    from the starts in order until one reaches a minimum, so it says whether
    the first start leads to one, and which. The group is imposed only when
    the first start did, the point reached is a minimum (also at a separate
    correction level) and it has the first start's group (within
    the engine's detection tolerance). Otherwise the first start sits on or near a
    saddle (planar NH3, or NH3 0.02 A off planar), and a nudged start that
    lost the saddle's symmetry is the run's way off it; with no probe (no
    corrections built from Hessians) nothing says where the minimum is. In
    those cases the nudged starts are fitted as built, except that under a
    detected group the start whose descent the probe followed to a minimum
    (not a saddle) is fitted from that minimum (``seeded_start``, B4(a)): from
    where it began, its own detected group could hold it to the saddle's
    symmetry. Returns ``(starts,
    info)``; ``info`` says what was done, or why not, for the run summary, and
    is None when no symmetry is imposed or the held table came from the
    caller (it decided).

    A linear group detected at start 1 is not imposed when ``isotopologues``
    observe A (the molecule is then not linear): each fit drops it too
    (MolecularOptimizer._linear_group_ruled_out), and projecting the nudged
    starts onto it would put every start where the bending gradient is zero
    (B4(f)).
    """
    starts = [np.asarray(s, dtype=float) for s in starts]
    setting = kwargs.get("symmetry", "auto")
    if len(starts) < 2 or setting is None:
        return starts, None

    def as_built(reason, seed_from=None):
        # A start whose descent the probe followed to a minimum in another
        # group than the start reads is fitted from that minimum (B4(a)): each
        # fit detects its group from its own start, and a nudge of a few mA off
        # a symmetric saddle still reads the saddle's plane (planar NH3's
        # nudged starts read Cs and C3h, both holding the molecular plane), so
        # no start left the saddle. Only for a detected group: a stated one is
        # imposed whatever the start.
        x_min = capture.get("min_coords") if capture else None
        if (seed_from is not None and isinstance(setting, str)
                and setting.strip().lower() in ("", "auto") and x_min is not None
                and not capture.get("min_is_saddle") and 1 <= seed_from <= len(starts)
                and np.shape(x_min) == starts[seed_from - 1].shape):
            out = list(starts)
            out[seed_from - 1] = np.asarray(x_min, dtype=float).copy()
            print(f"[multistart] the nudged starts are fitted as built: {reason}; start "
                  f"{seed_from} is fitted from the minimum its descent reached.")
            return out, {"applied": False, "reason": reason, "seeded_start": int(seed_from)}
        print(f"[multistart] the nudged starts are fitted as built: {reason}.")
        return starts, {"applied": False, "reason": reason}

    if not isinstance(setting, str):
        return as_built("a symmetry object was passed")
    if not capture:
        if kwargs.get("held_correction_table") is not None:
            return starts, None
        return as_built("no start was confirmed a minimum before the fits (no held "
                        "corrections at the theory minimum)")
    if capture.get("from_start") != 1:
        return as_built(f"start 1 reached no minimum (start {capture.get('from_start')} did)",
                        seed_from=capture.get("from_start"))
    if capture.get("min_is_saddle"):
        return as_built("the stationary point the correction level reached from start 1 "
                        "is a saddle")
    from backend.symmetry import create_symmetry
    sym = create_symmetry(setting, list(elems), starts[0])
    if sym.point_group == "C1":
        return as_built("the point group is C1")
    if MolecularOptimizer._linear_group_ruled_out(setting, sym.point_group, isotopologues):
        # Seed start 1 only from a minimum off the line: a linear one would put
        # it where the bend gradient is zero.
        x_lin = capture.get("min_coords")
        bent = False
        if x_lin is not None and np.shape(x_lin) == starts[0].shape:
            a = _kabsch_align(np.asarray(x_lin, dtype=float), starts[0])
            bent = float(np.max(np.linalg.norm(sym.symmetrize(a) - a, axis=1))) > _start_group_min_tol()
        return as_built(f"start 1 reads as {sym.point_group}, but the isotopologues observe A, "
                        f"so the molecule is not linear", seed_from=1 if bent else None)
    x_min = capture.get("min_coords")
    if x_min is None or np.shape(x_min) != starts[0].shape:
        return as_built("the minimum reached from start 1 was not recorded")
    aligned = _kabsch_align(np.asarray(x_min, dtype=float), starts[0])
    off = float(np.max(np.linalg.norm(sym.symmetrize(aligned) - aligned, axis=1)))
    if off > _start_group_min_tol():
        return as_built(f"the minimum reached from start 1 is {off:.3f} A off its point group "
                        f"{sym.point_group} (start 1 is on or near a saddle)", seed_from=1)
    out, info = symmetrize_starts(starts, elems, setting)
    print(f"[multistart] every start in {info['point_group']}, the first start's point group "
          f"(nudged starts projected onto it, largest move {info['max_move_ang']:.3f} A).")
    return out, {"applied": True, **info}


def _stated_group_refuses(start, elems, setting):
    """Whether a fit from ``start`` would stop because the stated group
    ``setting`` cannot be placed on it: the placement every fit makes
    (MolecularOptimizer: create_symmetry(label, elems, coords)), without the
    full message (explain=False). Any other failure is left to the fit."""
    from backend.symmetry import StatedGroupPlacementError, create_symmetry
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            create_symmetry(setting, list(elems), start, explain=False)
    except StatedGroupPlacementError:
        return True
    except Exception:  # pylint: disable=broad-except -- the start's fit raises it, as before
        return False
    return False


def _start_1_group(starts, elems, setting):
    """The stated group placed on start 1, or None when it cannot be (start
    1's fit then stops with the full message, as before)."""
    from backend.symmetry import StatedGroupPlacementError, create_symmetry
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            return create_symmetry(setting, list(elems), starts[0], explain=False)
    except StatedGroupPlacementError:
        return None


def _probe_start(starts, k, elems, setting):
    """The geometry the held corrections' probe descends from for start k+1:
    the start, or, when a stated group cannot be placed on a nudged start
    but can on start 1, its projection onto start 1's group (T-228). The
    probe tries a nudged start only when start 1 reached no minimum, and
    building it there used to stop the run."""
    start = np.asarray(starts[k], dtype=float)
    if k == 0 or not _stated_group(setting) or not _stated_group_refuses(start, elems, setting):
        return start
    sym = _start_1_group(starts, elems, setting)
    if sym is None:
        return start
    print(f"[multistart] the held-corrections probe from start {k + 1} descends from its "
          f"projection onto start 1's {sym.point_group} (the stated group could not be placed "
          f"on start {k + 1} as built).")
    return np.asarray(sym.symmetrize(start), dtype=float)


def _place_stated_group_on_nudged_starts(starts, elems, setting, info):
    """A nudged start a stated point group cannot be placed on is replaced by
    its projection onto start 1's placed group (T-228).

    Each fit places a stated group afresh on its own start
    (create_symmetry(label, elems, start), with the principal axes of the
    coordinate spread), and a start nudged by 0.03 A can be refused where
    start 1 was not: CH2F2 stated C2v (a full group), staggered ethane C3v,
    CH4 C3v and a 24-atom C2v molecule ended BALANCED runs with "Symmetry
    error" at a later start (T-227). Such a start is replaced, before any fit
    or dihedral probe, by its projection onto the group placed on start 1,
    which a fit places again without trouble in those cases. Every other
    start is left as built, so a run that works today is unchanged: only a
    start whose fit would have stopped is touched. Nothing is done when the
    nudged starts were already projected (``info["applied"]``), for a
    detected group, or when start 1 itself is refused (its fit gives the full
    message, as before). A projection the group cannot be placed on either
    (CH4 stated Cs, most orientations) is said so: its fit still stops.

    Returns ``(starts, info)``; ``info`` gains ``projected_starts`` (1-based),
    ``point_group``, ``max_move_ang`` and, when any, ``refused_after_projection``
    when a start was projected. ``info`` itself is not changed.
    """
    if len(starts) < 2 or not _stated_group(setting) or (isinstance(info, dict) and info.get("applied")):
        return starts, info
    refused = [k for k in range(1, len(starts)) if _stated_group_refuses(starts[k], elems, setting)]
    if not refused:
        return starts, info
    sym = _start_1_group(starts, elems, setting)
    if sym is None:
        return starts, info
    out = list(starts)
    for k in refused:
        out[k] = np.asarray(sym.symmetrize(starts[k]), dtype=float)
    moved = max(float(np.max(np.linalg.norm(out[k] - starts[k], axis=1))) for k in refused)
    pg = sym.point_group
    which = ", ".join(str(k + 1) for k in refused)
    many = len(refused) > 1
    print(f"[multistart] the stated point group {pg} could not be placed on nudged "
          f"start{'s' if many else ''} {which} as built, so {'those are' if many else 'it is'} "
          f"taken from {'their' if many else 'its'} projection onto start 1's {pg} instead "
          f"(largest move {moved:.3f} A).")
    still = [k for k in refused if _stated_group_refuses(out[k], elems, setting)]
    if still:
        print(f"[multistart] {pg} could not be placed on the projection of start"
              f"{'s' if len(still) > 1 else ''} {', '.join(str(k + 1) for k in still)} either: a "
              f"fit from it stops with a Symmetry error. `symmetry: auto`, or a preset with one "
              f"start (FAST_DEBUG), avoids that.")
    out_info = dict(info) if isinstance(info, dict) else {"applied": False}
    out_info.update(projected_starts=[k + 1 for k in refused], point_group=pg, max_move_ang=moved)
    if still:
        out_info["refused_after_projection"] = [k + 1 for k in still]
    return out, out_info


def _shared_dihedral_choice(starts, elems, isotopologues, kwargs):
    """Resolve ic_use_dihedrals="auto" once for every start: dihedrals for all
    of them when any one start's bonds and angles miss a direction dihedrals
    reach (D-148), bonds and angles alone otherwise.

    Each start used to decide for itself, at its own geometry, so a planar
    molecule without imposed symmetry gave the exact start 24 dihedrals and
    the jittered starts none (fluorobenzene, T-41 verifier): the reported
    coordinate set then depended on which start won. One set for every start
    keeps that fixed. It was then decided on the first start alone, so a
    later start whose bonds and angles missed a direction the first start's
    reached ran without dihedrals: a water dimer with a Cs start first and a
    start with no point group second, which ended 0.44 widths from its
    optimum (N30). Absent from the keyword arguments, the setting is the
    constructor's default, "auto".
    """
    mode = str(kwargs.get("coordinate_mode", "internal")).strip().lower()
    dih = kwargs.get("ic_use_dihedrals", "auto")
    if mode != "internal" or not (isinstance(dih, str) and dih.strip().lower() == "auto") or not starts:
        return kwargs
    import contextlib
    import io
    probe_kw = {k: v for k, v in kwargs.items() if k not in ("base_workdir", "job_name")}
    for k, start in enumerate(starts):
        with contextlib.redirect_stdout(io.StringIO()):
            probe = MolecularOptimizer(coords=np.asarray(start, dtype=float), elems=list(elems),
                                       isotopologues=isotopologues, **probe_kw)
        if probe._ic_use_dihedrals:
            where = "" if len(starts) == 1 else f" (start {k + 1})"
            print(f"[multistart] dihedrals added for every start{where}: {probe._ic_dihedrals_reason}")
            return {**kwargs, "ic_use_dihedrals": True}
    return {**kwargs, "ic_use_dihedrals": False}


def _dihedrals_auto(kwargs):
    """Whether an internal fit decides its dihedrals (ic_use_dihedrals="auto",
    the constructor's default when absent)."""
    mode = str(kwargs.get("coordinate_mode", "internal")).strip().lower()
    dih = kwargs.get("ic_use_dihedrals", "auto")
    return mode == "internal" and isinstance(dih, str) and dih.strip().lower() == "auto"


def _step_off_kwargs(kwargs, dihedrals_auto):
    """The keyword arguments of the refit off a saddle: the fit's own, except
    that an "auto" setting the start resolved to bonds and angles alone is
    decided again at the stepped-off geometry (B4(k)).

    A start's coordinate set counts only the directions its point group lets
    the fit move, and a step off a saddle leaves that group: eclipsed ethane
    (D3h) has no torsion to reach, so its bonds and angles reach every
    direction and it takes no dihedrals; stepped off along the torsion (D3),
    its refit stepped in the same bonds and angles, which do not turn it, and
    stopped where the step had put it (-11 deg from eclipsed, at the "spectral
    floor": steps of 1e-16 A). A stated setting, and dihedrals already
    chosen, are kept."""
    if dihedrals_auto and kwargs.get("ic_use_dihedrals") is False:
        return {**kwargs, "ic_use_dihedrals": "auto"}
    return kwargs


def run_multistart(starts, elems, isotopologues, optimizer_kwargs, max_workers=1, job_name="job",
                   refresh_hessian=False, bond_offsets="off", bond_targets="offsets",
                   reference_cache_dir=None, prior_surface="real"):
    """
    ``prior_surface``: "real" (the default: the fit reads the quantum surface,
    tilted where the offsets apply) or "harmonic" (opt-in, the paper's
    ablation): every start fits on one fixed quadratic, the tilted surface's
    expansion at its minimum (_shared_harmonic_prior,
    backend.spectral.harmonic_prior); each result then carries what was built
    under "prior_surface".

    ``refresh_hessian``: after each start's fit, compute the quantum Hessian at
    its answer and re-converge on it (MolecularOptimizer
    .refresh_hessian_at_answer); each result carries what it did under
    "hessian_refresh". ``quantize run`` asks for it (D-146).

    ``bond_offsets``: "auto", "on" or "off" (the default here; ``quantize run``
    passes its config's setting, "auto" unless stated). When it applies, the
    quantum surface every start fits on is tilted so its minimum carries the
    bond-class offset-corrected bond lengths (_shared_bond_offset_tilt); each
    result carries what was done under "bond_offsets". ``bond_targets``:
    "offsets" (the class table) or "mp2" (the molecule's own MP2(fc)/cc-pVTZ
    minimum; page item 26, D-284). ``reference_cache_dir``: output.cache_dir
    (opt-in, D-471), where that minimum is read from and stored.

    Parallel workers run independent ORCA/Psi4 jobs. Many ORCA installations (especially
    academic licenses) allow only **one** ORCA process at a time; parallel runs then exit
    without writing ``.engrad`` / ``.hess``. By default we force ``max_workers=1`` when
    ``quantum_backend='orca'``. Set ``QUANTIZE_ALLOW_PARALLEL_ORCA=1`` to keep preset parallelism.
    """
    kw = optimizer_kwargs or {}
    # MolecularOptimizer's own default when the key is absent.
    qb = str(kw.get("quantum_backend", "Psi4")).strip().lower()
    spectral_only = bool(kw.get("spectral_only", False))
    allow_parallel_orca = os.environ.get("QUANTIZE_ALLOW_PARALLEL_ORCA", "").lower() in (
        "1",
        "true",
        "yes",
        "y",
    )
    # Ask the backend class whether it supports parallel workers (e.g. ORCA does not).
    try:
        backend_cls = get_backend(qb) if qb else None
    except ValueError:
        backend_cls = None
    backend_supports_parallel = backend_cls.supports_parallel if backend_cls is not None else True
    if not backend_supports_parallel and not spectral_only and max_workers > 1 and not allow_parallel_orca:
        print(
            f"[multistart] quantum_backend={qb!r}: using max_workers=1 (backend does not support "
            "parallel workers — parallel jobs often fail with single-seat licenses). "
            "Export QUANTIZE_ALLOW_PARALLEL_ORCA=1 to allow "
            f"parallel workers (requested {max_workers})."
        )
        max_workers = 1

    start_kwargs = {**optimizer_kwargs, "job_name": job_name}
    _held = {}
    # The held corrections' probe goes first and from the starts as given: when
    # the first start is a saddle, a nudged start is its way to the minimum.
    start_kwargs = _shared_held_corrections(starts, elems, isotopologues, start_kwargs, capture=_held)
    starts, start_symmetry = _shared_start_symmetry(starts, elems, start_kwargs, _held,
                                                    isotopologues=isotopologues)
    starts, start_symmetry = _place_stated_group_on_nudged_starts(
        starts, elems, start_kwargs.get("symmetry", "auto"), start_symmetry)
    # The coordinate set is decided over the starts actually fitted.
    dihedrals_auto = _dihedrals_auto(start_kwargs)
    start_kwargs = _shared_dihedral_choice(starts, elems, isotopologues, start_kwargs)
    start_kwargs, offsets_info = _shared_bond_offset_tilt(elems, start_kwargs, bond_offsets, _held,
                                                          targets=bond_targets,
                                                          reference_cache_dir=reference_cache_dir)
    from backend.spectral.harmonic_prior import resolve_surface as _resolve_surface
    surface_info = None
    if _resolve_surface(prior_surface) == "harmonic":
        start_kwargs, surface_info = _shared_harmonic_prior(elems, start_kwargs, _held, offsets_info)
    if start_kwargs.get("held_correction_table") is not None and starts:
        # Every start's first assignment of the held table at the first
        # start, not at its own nudge (MolecularOptimizer held_assignment_coords).
        start_kwargs = {**start_kwargs,
                        "held_assignment_coords": np.asarray(starts[0], dtype=float).copy()}
    payloads = [
        {
            "idx": i + 1,
            "coords": np.asarray(c, dtype=float),
            "elems": list(elems),
            "isotopologues": isotopologues,
            "optimizer_kwargs": start_kwargs,
            "refresh_hessian": bool(refresh_hessian),
            # One start has no other to escape a saddle by (B4(i)).
            "step_off_saddle": len(starts) == 1 and not _stated_group(start_kwargs.get("symmetry")),
            "dihedrals_auto": dihedrals_auto,
        }
        for i, c in enumerate(starts)
    ]
    if max_workers <= 1:
        results = [_run_one_start(p) for p in payloads]
        _attach_offsets(results, offsets_info, start_symmetry, surface_info)
        return results

    if not spectral_only:
        from backend.registry import fork_hang_warning
        why = fork_hang_warning(qb, max_workers,
                                backend_threads=kw.get("psi4_num_threads") if qb == "psi4" else None)
        if why:
            print(f"[multistart] warning: {why}")
    results = []
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        fut_map = {ex.submit(_run_one_start, p): p["idx"] for p in payloads}
        for fut in as_completed(fut_map):
            results.append(fut.result())
    results.sort(key=lambda r: r["idx"])
    _attach_offsets(results, offsets_info, start_symmetry, surface_info)
    return results


def _attach_offsets(results, offsets_info, start_symmetry=None, surface_info=None):
    """Every start's result carries the run's bond-offset setup (one tilt for
    all starts) and what was done about the starts' point group; with
    prior_surface: harmonic, also the bowl's setup (absent otherwise, so a
    default run's results are as before)."""
    for r in results:
        if isinstance(r, dict):
            r["bond_offsets"] = offsets_info
            r["start_symmetry"] = start_symmetry
            if surface_info is not None:
                r["prior_surface"] = surface_info


def _shared_harmonic_prior(elems, kwargs, capture, offsets_info):
    """Build the fixed quadratic every start fits on (prior_surface: harmonic).

    The tilted surface's expansion at the tilted minimum the offsets' setup
    reached (one real Hessian there), or the real surface's at the held
    minimum when no tilt applies (no quantum work beyond one gradient). The
    corrections stay those held at the real minimum. Returns ``(kwargs,
    info)``; ``kwargs`` gains ``quantum_bowl``.
    """
    from backend.spectral import harmonic_prior as _hp
    if kwargs.get("spectral_only"):
        raise ValueError("prior_surface: harmonic needs a quantum surface (this fit is spectral-only)")
    if kwargs.get("harmonic_cd_from_hessian"):
        raise ValueError("prior_surface: harmonic does not run with harmonic_cd_from_hessian, which "
                         "builds data terms from the fit's own Hessian")
    if not capture or capture.get("min_hessian_bohr") is None or not capture.get("corr_at_fit_level"):
        raise ValueError("prior_surface: harmonic needs the corrections held at the fit level's own "
                         "minimum (corrections_at_theory_minimum, the default, and no separate "
                         "correction level)")
    tilt = kwargs.get("quantum_tilt")
    tmin = (offsets_info or {}).get("minimum_ang") if tilt is not None else None
    if tilt is not None and tmin is None:
        raise ValueError("prior_surface: harmonic needs the tilted minimum, which a tilt supplied by "
                         "the caller does not carry")
    t0 = time.time()
    bowl, info = _hp.build_bowl(capture["backend"], list(elems), capture["min_coords"],
                                capture["min_hessian_bohr"], tilt=tilt, tilt_minimum_ang=tmin)
    info["seconds"] = time.time() - t0
    print(f"[prior] fixed quadratic (prior_surface: harmonic) about {info['centre']}; "
          f"leftover force {info['leftover_gradient_ha_per_bohr']:.1e} Ha/bohr; the fit makes no "
          f"quantum call ({info['seconds']:.0f} s to build)", flush=True)
    return {**kwargs, "quantum_bowl": bowl.as_dict()}, info


def multistart_seed_metrics(result):
    """
    Per-start diagnostics: Cartesian RMS displacement from `start_coords`, and
    change in reported spectral RMS from first to last optimizer history entry.

    Returns
    -------
    dict with keys:
        coord_rms_disp_ang, spectral_gain_mhz, freq_rms_first, freq_rms_last
    """
    start = result.get("start_coords")
    final = np.asarray(result.get("coords"), dtype=float)
    if start is not None:
        start = np.asarray(start, dtype=float)
        coord_rms = float(np.sqrt(np.mean((final - start) ** 2)))
    else:
        coord_rms = float("nan")
    hist = result.get("history") or []
    if len(hist) >= 1:
        f_first = float(hist[0].get("freq_rms", np.inf))
        f_last = float(hist[-1].get("freq_rms", np.inf))
        gain = f_first - f_last
    else:
        f_first = f_last = float(result.get("freq_rms", np.inf))
        gain = 0.0
    return {
        "coord_rms_disp_ang": coord_rms,
        "spectral_gain_mhz": gain,
        "freq_rms_first": f_first,
        "freq_rms_last": f_last,
    }


def _effective_spectral_rms_for_selection(
    result,
    penalize_stagnant,
    stagnant_coord_rms_tol_ang,
    stagnant_max_spectral_gain_mhz,
    stagnant_penalty_mhz,
):
    """Internal rank key: penalize runs that barely moved and barely improved the spectrum."""
    base = float(result.get("freq_rms", np.inf))
    if not penalize_stagnant:
        return base
    m = multistart_seed_metrics(result)
    cr = m["coord_rms_disp_ang"]
    gain = m["spectral_gain_mhz"]
    if not np.isfinite(cr):
        return base
    stagnant = (cr < float(stagnant_coord_rms_tol_ang)) and (
        gain < float(stagnant_max_spectral_gain_mhz)
    )
    return base + (float(stagnant_penalty_mhz) if stagnant else 0.0)


def select_best_result(
    results,
    spectral_gate_abs=0.01,
    spectral_gate_rel=2.0,
    *,
    primary_objective="energy",
    penalize_stagnant=False,
    stagnant_coord_rms_tol_ang=5e-6,
    stagnant_max_spectral_gain_mhz=0.05,
    stagnant_penalty_mhz=500.0,
):
    """
    Select best multistart result.

    Parameters
    ----------
    primary_objective : {"energy", "spectral"}
        * ``energy`` (default): within the spectral gate, pick the lowest
          energy: the model energy at each answer when every gated start has
          one and was refreshed at its answer (D-179), otherwise the last
          quantum point's.
        * ``spectral``: pick **lowest effective spectral RMS** (optionally after
          ``penalize_stagnant``), then lowest energy as tie-breaker.

    penalize_stagnant : bool
        If True, add ``stagnant_penalty_mhz`` to the comparison RMS when the run
        moved less than ``stagnant_coord_rms_tol_ang`` Å (RMS over atoms) **and**
        improved spectral RMS by less than ``stagnant_max_spectral_gain_mhz`` from
        the first to the last history record — i.e. reward starts that actually
        explore geometry or improve the fit.

    Strategy (spectral gate unchanged):
    1) Find best spectral RMS across starts.
    2) Keep starts with freq_rms <= max(spectral_gate_abs, spectral_gate_rel * best_freq_rms).
    3) Rank within the gated set using ``primary_objective`` / stagnation penalty.

    Each result's ``energy`` is the quantum energy at that start's last
    quantum point, not at its answer (_run_single_start reads the last history
    record). Measured through `cli run` (HF/6-31G; formyl fluoride,
    chlorofluoromethane, vinyl and acetyl fluoride, fluoroethane, each from
    its RHF minimum and from a 0.03 A-displaced start; 30 starts) it was
    8.6e-5 Ha (median) and up to 1.6e-3 Ha from the energy at the answer,
    against differences between starts of ~1e-5. It still put the start with
    the lowest energy at its answer first in 7 of the 10 runs; every miss was
    between starts within 1.4e-6 Ha of each other, 0.15-12 mA apart along
    flat directions such as a methyl torsion, which no energy ranking
    separates -- the fit's own model energy at the answer (free) got 8 of 10.
    Left as it was then (decisions D-65). Since D-179 (the user's call, page
    item 17) the energy branch ranks by that model energy whenever every
    gated start carries one and had its Hessian refreshed at its answer
    (``hessian_refresh``), and by ``energy`` otherwise; a later measurement
    after the per-start Hessian refresh (T-87) found it the lowest true
    energy in 10 of 10 runs against ``energy``'s 6 of 10.
    """
    if not results:
        raise ValueError("No multistart results to select from.")
    best_freq = min(float(r.get("freq_rms", np.inf)) for r in results)
    gate = max(float(spectral_gate_abs), float(spectral_gate_rel) * best_freq)
    gated = [r for r in results if float(r.get("freq_rms", np.inf)) <= gate]
    if not gated:
        gated = list(results)

    po = str(primary_objective).strip().lower()
    if po == "spectral":

        def sort_key(r):
            eff = _effective_spectral_rms_for_selection(
                r,
                penalize_stagnant,
                stagnant_coord_rms_tol_ang,
                stagnant_max_spectral_gain_mhz,
                stagnant_penalty_mhz,
            )
            e = float(r.get("energy", np.inf))
            if not np.isfinite(e):
                e = np.inf
            return (eff, e)

        return min(gated, key=sort_key)

    # Lowest energy within the gate, by the fit's own model energy at each
    # answer when every gated start has one and was refreshed (D-179): it matched a fresh SCF
    # at the answer to 0.63 uHa on 36 refreshed starts (HF/6-31G, six configs
    # and four reruns), where the last-point energy below missed by up to
    # 333 uHa, and it picked the lowest-true-energy start in 10 of 10 runs
    # against 6 of 10 (scratchpad t87/). Otherwise as before: the last-point
    # energy, then spectral RMS.
    # Only for starts whose Hessian was refreshed at their answer, where it
    # was measured: unrefreshed, the model energy (a quadratic about a stale
    # point) missed by 3.8-172 uHa and picked the highest-true-energy gated
    # start in 4 of 6 runs, where the last-point energy came within 0.054
    # uHa of the best in 6 of 6 (formyl fluoride, 4 starts, HF/STO-3G;
    # independent check of D-179, scratchpad t89/verify/ms_energy_seed.py).
    # In split mode it is not the energy at the answer either until refreshed.
    def _refreshed(r):
        hr = r.get("hessian_refresh")
        return isinstance(hr, dict) and "error" not in hr and int(hr.get("passes") or 0) >= 1

    model = [r.get("energy_at_answer_model") for r in gated]
    if model and all(m is not None and np.isfinite(float(m)) for m in model) \
            and all(_refreshed(r) for r in gated):
        return min(gated, key=lambda r: float(r["energy_at_answer_model"]))
    finite_energy = [r for r in gated if np.isfinite(float(r.get("energy", np.inf)))]
    if finite_energy:
        return min(finite_energy, key=lambda r: float(r.get("energy", np.inf)))
    return min(gated, key=lambda r: float(r.get("freq_rms", np.inf)))


def near_tied_starts(results, best, spectral_gate_abs=0.05, spectral_gate_rel=2.0,
                     tie_ha=NEAR_TIE_ENERGY_HA, distance_ang=NEAR_TIE_DISTANCE_ANG):
    """The other starts the selection could just as well have reported.

    A start counts when it passes the same spectral gate select_best_result
    applies, its model energy at its answer (``energy_at_answer_model``) is
    within ``tie_ha`` of the selected start's, and its answer is more than
    ``distance_ang`` from the selected one at some atom after alignment. Such a
    pair is not ranked by any energy these fits carry (T-23: every misrank
    was between starts within 1.4e-6 Ha), so the reported geometry is one of
    several the fit does not decide between -- along a flat direction such
    as a methyl torsion or a CH2 twist. Returns dicts (idx, energy difference,
    distance, freq_rms, and max_shift_in_sigma / max_shift_coordinate: the
    largest change in a reported coordinate over its width, from the two
    starts' posteriors, None without them), farthest first; empty when there
    is nothing to say (also when a start's model energy could not be formed).

    The model energy can miss by more than the tie: checked on ten CLI runs
    against true SCF energies, every start listed was near-tied and 8.6-20.6
    mA away, and one more would have been listed on the true energies
    (acetyl fluoride from its RHF minimum, start 3: model +6.3e-5 Ha, true
    +1.0e-5, 2.06 mA) -- a borderline pair can go unmentioned.
    """
    e_best = best.get("energy_at_answer_model")
    if e_best is None or not np.isfinite(float(e_best)):
        return []
    best_freq = min(float(r.get("freq_rms", np.inf)) for r in results)
    gate = max(float(spectral_gate_abs), float(spectral_gate_rel) * best_freq)
    x_best = np.asarray(best["coords"], dtype=float)
    out = []
    for r in results:
        if r is best or r.get("idx") == best.get("idx"):
            continue
        e = r.get("energy_at_answer_model")
        if e is None or not np.isfinite(float(e)) or float(r.get("freq_rms", np.inf)) > gate:
            continue
        de = float(e) - float(e_best)
        if abs(de) > float(tie_ha):
            continue
        x = np.asarray(r["coords"], dtype=float)
        if x.shape != x_best.shape:
            continue
        dist = float(np.linalg.norm(_kabsch_align(x, x_best) - x_best, axis=1).max())
        if dist > float(distance_ang):
            z, name = _reported_shift_in_sigma(best.get("posterior"), r.get("posterior"))
            out.append({"idx": r.get("idx"), "energy_difference_ha": de,
                        "max_atom_distance_ang": dist,
                        "freq_rms": float(r.get("freq_rms", np.inf)),
                        "max_shift_in_sigma": z, "max_shift_coordinate": name})
    return sorted(out, key=lambda d: -d["max_atom_distance_ang"])


def _reported_shift_in_sigma(post_best, post_other):
    """How far another start's answer is from the reported one, in the
    reported coordinates and in their own widths: the largest
    |q_other - q_best| / sigma_best over the bonds, angles and dihedrals both
    posteriors carry, and the coordinate where it falls. (None, None) when
    either posterior is missing or failed. A coordinate without a finite
    positive width on the selected start is left out of the maximum.

    The atom distance alone overstates what a near-tie changes. Measured
    through `cli run` (T-31: ten runs at HF/6-31G, the seven near-tied pairs
    8.6-20.6 mA apart at the largest atom): the reported bonds and angles moved
    by at most 0.29 of their sigma (median over the pairs 0.13) -- 2.9 mA on a 10.2 mA bond,
    0.35 deg on a 1.83 deg angle -- since the spread is along torsions, which
    move hydrogens. That is the number a reader of the structure needs.
    """
    try:                                   # None, or {"error": ...}, lands in except
        other = {n: float(v) for n, v in zip(post_other["names"], post_other["values"])}
        best_z, best_name = None, None
        for n, k, v, s in zip(post_best["names"], post_best["kinds"],
                              post_best["values"], post_best["std_err"]):
            s = float(s)
            if n not in other or not np.isfinite(s) or s <= 0.0:
                continue
            if k == "linear_bend":   # principal axes are each fit's own: not comparable
                continue
            dq = other[n] - float(v)
            if k == "dihedral":                       # radians, periodic
                dq = (dq + np.pi) % (2.0 * np.pi) - np.pi
            z = abs(dq) / s
            if np.isfinite(z) and (best_z is None or z > best_z):
                best_z, best_name = float(z), str(n)
        return best_z, best_name
    except (KeyError, TypeError, ValueError):
        return None, None


def near_tie_note(near):
    """One line for the report, or None."""
    if not near:
        return None
    def _shift(d):
        z = d.get("max_shift_in_sigma")
        if z is None:
            return ""
        return f", {z:.2f} sigma at most in a reported coordinate ({d.get('max_shift_coordinate')})"
    parts = ", ".join(f"start {d['idx']} ({d['energy_difference_ha']:+.1e} Eh, "
                      f"{1000.0 * d['max_atom_distance_ang']:.1f} mA{_shift(d)})" for d in near)
    explain = (". The sigma figure is the largest difference in a reported bond, angle "
               "or dihedral, over this geometry's own width there"
               if any(d.get("max_shift_in_sigma") is not None for d in near) else "")
    return (f"near-tied starts: {parts} -- within {NEAR_TIE_ENERGY_HA:.0e} Eh of this one "
            f"in the fit's model energy at their answers but more than "
            f"{1000.0 * NEAR_TIE_DISTANCE_ANG:.0f} mA away (largest atom, aligned), so the "
            f"fit does not decide between them; this geometry is one of them{explain}")


def _infer_internal_dof(coords):
    """Estimate internal DOF from geometry (3N-6 nonlinear, 3N-5 linear)."""
    arr = np.asarray(coords, dtype=float)
    n_atoms = int(arr.shape[0])
    if n_atoms <= 1:
        return 0
    if n_atoms == 2:
        return 1
    centered = arr - arr.mean(axis=0, keepdims=True)
    geom_rank = int(np.linalg.matrix_rank(centered, tol=1e-8))
    linear = geom_rank <= 1
    dof = 3 * n_atoms - (5 if linear else 6)
    return max(dof, 1)


def underconstrained_success_score(results, best_result, isotopologues, internal_dof=None):
    """
    Compute hybrid-inversion success metrics.

    Designed for underconstrained problems where spectral data alone does not
    fully determine the geometry — the quantum prior fills in the null space.
    Low spectral rank is expected and is NOT penalized.

    Score components (sum to 100):
      50% — multi-start geometric stability  (do all starts agree?)
      35% — spectral fit quality             (RMS vs experimental sigma)
      15% — quantum null-space quality       (is the null-space at an energy minimum?)

    Multiplied by health penalties for guardrail violations and energy spikes.
    """
    if not results:
        raise ValueError("No multistart results available.")
    if best_result is None:
        raise ValueError("best_result is required.")
    if internal_dof is None:
        internal_dof = _infer_internal_dof(best_result["coords"])
    internal_dof = max(int(internal_dof), 1)

    history = best_result.get("history", [])
    last = history[-1] if history else {}
    # Use spectral_rows (observations before priors are stacked) as the rank ceiling so
    # that prior-inflated full-J rank doesn't exceed internal_dof and show >100%.
    spectral_rows = int(last.get("spectral_rows", last.get("rank", 0)))
    constrained_rank = min(int(last.get("rank", 0)), spectral_rows, internal_dof)
    rank_fraction = min(1.0, max(0.0, constrained_rank / float(internal_dof)))

    # ── Multi-start geometric stability ───────────────────────────────────────
    # How consistent is the recovered geometry across independent starts?
    # Tolerances: 0.01 Å for bonds, 0.2° for angles (last metric assumed angular).
    metric_arrays = [np.asarray(r.get("metrics", []), dtype=float) for r in results if "metrics" in r]
    if metric_arrays:
        all_metrics = np.vstack(metric_arrays)
        metric_std = np.std(all_metrics, axis=0)
    else:
        metric_std = np.array([], dtype=float)
    if metric_std.size > 0:
        denom = np.full(metric_std.shape, 0.01, dtype=float)
        denom[-1] = 0.2
        stability_penalty = float(np.linalg.norm(metric_std / denom))
        stability_score = float(np.exp(-stability_penalty))
    else:
        stability_score = 0.5

    # ── Spectral fit quality ───────────────────────────────────────────────────
    # How well does the final geometry reproduce observed rotational constants?
    # Measured in units of experimental sigma — fit within ~5σ scores near 1.
    sigma_all = np.concatenate([np.asarray(iso["sigma_constants"], dtype=float) for iso in isotopologues])
    sigma_scale = float(np.sqrt(np.mean(sigma_all ** 2))) if sigma_all.size else 1.0
    freq_rms = float(best_result.get("freq_rms", np.inf))
    sigma_ratio = freq_rms / max(sigma_scale, 1e-12)
    spectral_agreement_score = float(np.exp(-sigma_ratio / 5.0))

    # ── Quantum null-space quality ─────────────────────────────────────────────
    # For directions invisible to the spectral data, the quantum prior steers
    # the geometry toward the energy minimum. A small final null-space gradient
    # norm (|g_n|) means the null-space directions are properly converged.
    # We use the median |g_n| over the last 20% of iterations as the signal.
    g_null_vals = [float(h["g_null_norm"]) for h in history if h.get("g_null_norm") is not None and np.isfinite(float(h["g_null_norm"]))]
    if g_null_vals:
        tail = g_null_vals[max(0, len(g_null_vals) - max(1, len(g_null_vals) // 5)):]
        g_null_final = float(np.median(tail))
        quantum_quality_score = float(np.exp(-g_null_final / 0.1))
    else:
        quantum_quality_score = 0.5

    # ── Health penalties (multiplicative) ─────────────────────────────────────
    guardrail_violation_rate = 0.0
    if history:
        flags = [1.0 if int(h.get("guardrail_violations", 0)) > 0 else 0.0 for h in history]
        guardrail_violation_rate = float(np.mean(flags))
    guardrail_score = float(np.exp(-4.0 * guardrail_violation_rate))

    delta_e = [float(h["delta_energy"]) for h in history if h.get("delta_energy") is not None and np.isfinite(float(h["delta_energy"]))]
    if delta_e:
        e_scale = float(np.median(np.abs(delta_e)) + 1e-12)
        e_spike = float(np.max(np.abs(delta_e)) / e_scale)
        energy_stability_score = float(np.exp(-0.2 * max(0.0, e_spike - 1.0)))
    else:
        energy_stability_score = 1.0

    prior_wrms = [float(h["prior_wrms"]) for h in history if h.get("prior_wrms") is not None]
    prior_stability_score = 1.0
    if prior_wrms:
        p_med = float(np.median(prior_wrms))
        p_span = float(max(prior_wrms) - min(prior_wrms))
        prior_stability_score = float(np.exp(-p_span / max(1.0, p_med)))

    # ── Final score ───────────────────────────────────────────────────────────
    score = 100.0 * (
        0.50 * stability_score +
        0.35 * spectral_agreement_score +
        0.15 * quantum_quality_score
    )
    score *= (0.85 + 0.15 * guardrail_score)
    score *= (0.90 + 0.10 * energy_stability_score)
    score *= (0.95 + 0.05 * prior_stability_score)

    conf_weight_stability = 1.0
    conf_entries = [h.get("conformer_weights") for h in history if h.get("conformer_weights") is not None]
    if conf_entries:
        arr = np.asarray(conf_entries, dtype=float)
        if arr.ndim == 2 and arr.shape[0] > 1:
            std = np.std(arr, axis=0)
            conf_weight_stability = float(np.exp(-5.0 * float(np.mean(std))))
        score *= (0.95 + 0.05 * conf_weight_stability)

    return {
        "score": float(score),
        "constrained_rank": constrained_rank,
        "internal_dof": internal_dof,
        "rank_fraction": float(rank_fraction),
        "stability_score": float(stability_score),
        "spectral_agreement_score": float(spectral_agreement_score),
        "quantum_quality_score": float(quantum_quality_score),
        "sigma_scale": sigma_scale,
        "sigma_ratio": float(sigma_ratio),
        "guardrail_violation_rate": float(guardrail_violation_rate),
        "guardrail_score": float(guardrail_score),
        "energy_stability_score": float(energy_stability_score),
        "prior_stability_score": float(prior_stability_score),
        "prior_wrms_median": float(np.median(prior_wrms)) if prior_wrms else None,
        "conformer_weight_stability": float(conf_weight_stability),
        "conformer_weights_final": (
            [float(v) for v in np.asarray(conf_entries[-1], dtype=float)] if conf_entries else None
        ),
        "metric_std": metric_std.tolist(),
    }
