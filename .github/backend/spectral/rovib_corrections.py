from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from backend.spectral.correction_models import RovibCorrection
from backend.spectral.spectral import (
    _INERTIA_TO_MHZ,
    _rotational_constants,
    defect_model_sigma,
)


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------


# ── Existing helpers (backward-compatible) ────────────────────────────────────

def _as_alpha_vector(value):
    """Coerce a user-/parse-provided alpha value into a length-3 ndarray.

    Accepts a length-3 array-like, a dict with keys ``A``/``B``/``C``, or
    ``None`` (returned as ``None``).  Returns ``None`` when the input cannot
    be interpreted, never raises.
    """
    if value is None:
        return None
    if isinstance(value, dict):
        if all(k in value for k in ("A", "B", "C")):
            try:
                return np.array(
                    [value["A"], value["B"], value["C"]], dtype=float
                )
            except (TypeError, ValueError):
                return None
        return None
    try:
        arr = np.asarray(value, dtype=float).ravel()
    except (TypeError, ValueError):
        return None
    if arr.size >= 3:
        return arr[:3].astype(float)
    return None


def _finite_or_none(x):
    if x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def _pick(comp_idx: int, vec):
    if vec is None:
        return None
    if comp_idx < 0 or comp_idx >= len(vec):
        return None
    return _finite_or_none(vec[comp_idx])


# ---------------------------------------------------------------------------
# Alpha resolution
# ---------------------------------------------------------------------------


_VALID_MODES = {
    "hybrid_auto",
    "user_only",
    "orca_only",
    "manual_alpha",
    "manual_delta",
    "none",
    "strict_user",
    "strict_backend",
}


def resolve_alpha_components(
    existing_alpha_by_component,
    component_indices,
    parsed_alpha_abc,
    user_alpha_abc,
    mode,
    isotopologue_name: str = "",
    method: Optional[str] = None,
    basis: Optional[str] = None,
    backend: Optional[str] = None,
):
    """Resolve alpha constants for the selected components.

    Parameters
    ----------
    existing_alpha_by_component : array-like
        Alpha values currently associated with the selected components
        (parallel to ``component_indices``).  These are used as the fall-back
        when the chosen mode cannot supply a value.
    component_indices : array-like of int
        Indices into the (A, B, C) triple for each spectral row being fitted.
    parsed_alpha_abc : array-like of length >=3 or None
        Backend (e.g. ORCA VPT2) alpha vector for A/B/C.
    user_alpha_abc : array-like of length >=3 or None
        User-supplied alpha vector for A/B/C.
    mode : str
        One of ``hybrid_auto``, ``user_only``, ``orca_only``, ``manual_alpha``,
        ``manual_delta``, ``none``, ``strict_user``, ``strict_backend``.
    isotopologue_name, method, basis, backend : str
        Provenance metadata copied into the resulting :class:`RovibCorrection`.

    Returns
    -------
    resolved : ndarray
        Alpha vector parallel to ``component_indices``.
    correction : RovibCorrection
        Provenance object recording where each component was sourced from.

    Raises
    ------
    ValueError
        ``strict_user`` raises when no user value is available for a selected
        component.  ``strict_backend`` raises when no backend value is
        available for a selected component.
    """
    mode_str = str(mode or "hybrid_auto").strip().lower()
    if mode_str not in _VALID_MODES:
        raise ValueError(
            f"Unknown rovib mode '{mode}'. Valid: {sorted(_VALID_MODES)}"
        )

    idx = np.asarray(component_indices, dtype=int)
    existing = np.asarray(existing_alpha_by_component, dtype=float)
    out = existing.astype(float).copy()

    parsed = _as_alpha_vector(parsed_alpha_abc)
    user = _as_alpha_vector(user_alpha_abc)

    correction = RovibCorrection(
        isotopologue=str(isotopologue_name or ""),
        method=method,
        basis=basis,
        backend=backend,
    )
    sources_per_component: list[str] = []
    warnings: list[str] = []

    for i, comp in enumerate(idx):
        c = int(comp)
        cand_user = None if user is None or c < 0 or c >= len(user) else user[c]
        cand_orca = None if parsed is None or c < 0 or c >= len(parsed) else parsed[c]
        comp_label = _COMP_LABELS.get(c, f"R{c}")

        if mode_str == "none":
            out[i] = 0.0
            sources_per_component.append("none")

        elif mode_str in ("user_only", "manual_alpha"):
            if cand_user is not None and np.isfinite(cand_user):
                out[i] = float(cand_user)
                sources_per_component.append("user")
            else:
                sources_per_component.append("none")

        elif mode_str == "strict_user":
            if cand_user is None or not np.isfinite(cand_user):
                raise ValueError(
                    f"strict_user mode: no user alpha value for component {comp_label} "
                    f"of isotopologue '{isotopologue_name}'."
                )
            out[i] = float(cand_user)
            sources_per_component.append("user")

        elif mode_str == "orca_only":
            if cand_orca is not None and np.isfinite(cand_orca):
                out[i] = float(cand_orca)
                sources_per_component.append("orca")
            else:
                sources_per_component.append("none")

        elif mode_str == "strict_backend":
            if cand_orca is None or not np.isfinite(cand_orca):
                raise ValueError(
                    f"strict_backend mode: no backend alpha value for component {comp_label} "
                    f"of isotopologue '{isotopologue_name}'."
                )
            out[i] = float(cand_orca)
            sources_per_component.append("orca")

        elif mode_str == "manual_delta":
            # Delta is supplied directly via correction_table; alpha is not used.
            # Force alpha contribution to zero to avoid stale legacy alpha carry-through.
            out[i] = 0.0
            sources_per_component.append("manual_delta")

        else:  # hybrid_auto
            if cand_user is not None and np.isfinite(cand_user):
                out[i] = float(cand_user)
                sources_per_component.append("user")
            elif cand_orca is not None and np.isfinite(cand_orca):
                out[i] = float(cand_orca)
                sources_per_component.append("orca")
            else:
                sources_per_component.append("none")
                warnings.append(f"no alpha for component {comp_label} in hybrid_auto mode")

    # Populate RovibCorrection fields from resolved values.
    alpha_full = np.full(3, np.nan)
    for i, comp in enumerate(idx):
        c = int(comp)
        if 0 <= c < 3:
            alpha_full[c] = out[i]
    correction.alpha_A = None if not np.isfinite(alpha_full[0]) else float(alpha_full[0])
    correction.alpha_B = None if not np.isfinite(alpha_full[1]) else float(alpha_full[1])
    correction.alpha_C = None if not np.isfinite(alpha_full[2]) else float(alpha_full[2])
    correction.source = "+".join(dict.fromkeys(s for s in sources_per_component if s != "none")) or "none"
    if all(s == "none" for s in sources_per_component):
        correction.status = "missing_component"
    elif any(s == "none" for s in sources_per_component) or warnings:
        correction.status = "partial"
    else:
        correction.status = "ok"
    correction.warnings = warnings

    return out, correction


# ── Data model ────────────────────────────────────────────────────────────────

_COMP_LABELS = {0: "A", 1: "B", 2: "C"}
_COMP_INDICES = {"A": 0, "B": 1, "C": 2}


@dataclass
class CorrectionRecord:
    """One correction term applied to a single rotational constant."""
    isotopologue_label: str
    component: str                       # "A", "B", or "C"
    delta_mhz: float                     # signed correction (added to B0 to give Be)
    sigma_mhz: Optional[float]           # uncertainty on this correction; None = unknown
    source: str                          # "user", "orca", "cfour", "alpha_fallback", "none"
    method: str                          # "VPT2", "GVPT2", "HR", "manual", "none"
    basis: Optional[str] = None
    quality_flags: list = field(default_factory=list)
    notes: Optional[str] = None


@dataclass
class CorrectedSpectralTarget:
    """A rotational constant corrected to a semi-experimental equilibrium value Be,SE."""
    isotopologue_label: str
    component: str                       # "A", "B", or "C"
    component_index: int                 # 0, 1, or 2
    b0_mhz: float                        # original observed B0
    sigma_exp_mhz: float                 # original experimental uncertainty
    value_mhz: float                     # corrected Be,SE = B0 + sum(delta_mhz)
    sigma_mhz: float                     # effective uncertainty after propagation
    correction_records: list = field(default_factory=list)

    @property
    def total_delta_mhz(self) -> float:
        return sum(r.delta_mhz for r in self.correction_records)


# ── Internal helpers ──────────────────────────────────────────────────────────

def _propagate_sigma(sigma_exp: float, correction_sigmas: list) -> float:
    """sigma_eff = sqrt(sigma_exp^2 + sum(sigma_corr_i^2)); None entries skipped."""
    total = float(sigma_exp) ** 2
    for s in correction_sigmas:
        if s is not None:
            v = float(s)
            if v > 0.0:
                total += v * v
    return float(total ** 0.5)


def _is_vibrational(record) -> bool:
    """A real vibrational correction: neither the electronic nor the BOB term
    nor the explicit no-correction placeholder, and not zero."""
    return (record.method not in ("elec", "BOB", "none") and record.source != "none"
            and record.delta_mhz != 0.0)


# ── Correction resolution ─────────────────────────────────────────────────────

#: Electron-to-proton mass ratio, and the largest rotational g-tensor
#: component a molecule plausibly shows. Together these bound the electronic
#: correction when no g-tensor is supplied: |delta| <= (m_e/m_p) * g_max * B.
#: Typical |g| runs from about 0.01 for heavy molecules to a few tenths for
#: light hydrides, so 0.7 is a conservative ceiling.
_M_E_OVER_M_P = 5.446170214e-4
_G_MAX_TYPICAL = 0.7


def _g_for_species(g_tensor, name: str):
    """The g-tensor for one isotopologue, from either supported shape.

    ``{"A": ..., "B": ..., "C": ...}`` applies to every species;
    ``{"H2-16O": {"A": ...}, ...}`` gives one per species. The two are told
    apart by whether the top-level keys are component labels.
    """
    if not g_tensor:
        return None
    if any(k in ("A", "B", "C") for k in g_tensor):
        return g_tensor
    entry = g_tensor.get(name)
    return entry if isinstance(entry, dict) else None


def resolve_corrections(
    isotopologues: list,
    correction_table: Optional[dict] = None,
    mode: str = "hybrid_auto",
    sigma_vib_fraction: float = 0.1,
    elems: Optional[list] = None,
    correction_elec: bool = False,
    sigma_elec_fraction: float = 0.1,
    correction_bob_params: Optional[dict] = None,
    g_tensor: Optional[dict] = None,
    defect_bias_floor: bool = False,
    defect_bias_scale: bool = False,
    coords_ang=None,
    planarity_constraint: bool = False,
) -> list:
    """
    For each isotopologue × component pair, resolve all corrections and return
    a CorrectedSpectralTarget for each.

    The full correction sequence (matching the r_e^SE formula) is:
        B_e,SE = B0 + delta_vib + delta_elec + delta_bob      (each delta signed)

    Each term is recorded as a separate CorrectionRecord with its own provenance,
    source, and uncertainty.

    Vibrational correction precedence (mode="hybrid_auto"):
      1. user correction_table entry (explicit delta_mhz or alpha_sum_mhz)
      2. existing alpha_constants in the isotopologue dict
      3. no correction (quality flag "no_correction" is added)

    Electronic and BOB corrections are applied on top regardless of mode.

    Parameters
    ----------
    isotopologues : list of dict
        Isotopologue dicts as passed to MolecularOptimizer.
    correction_table : dict or None
        Parsed correction table from parse_correction_table().
        Keys: isotopologue name → {component → spec_dict}.
    mode : str
        "hybrid_auto" | "user_only" | "alpha_only"
    sigma_vib_fraction : float
        Fractional uncertainty assigned to vibrational corrections when
        sigma_mhz is not specified in the correction table.
    elems : list of str or None
        Element symbols in atom order. Required for electronic and BOB corrections.
    correction_elec : bool
        If True, add the electronic mass correction using the Gordy-Cook formula:
            delta_elec = -(m_e / M_total) * B_obs
        This requires elems to be supplied.
    sigma_elec_fraction : float
        Fractional uncertainty on the electronic correction (default 0.1 = 10%).
        Floored at 100% when no g_tensor is supplied, since the fallback formula
        is only order-of-magnitude.
    g_tensor : dict or None
        Either component-keyed ({"A","B","C"}) to apply one g-tensor to every
        isotopologue, or species-keyed ({name: {"A","B","C"}}) for the
        physically correct per-isotopologue form. See :func:`_g_for_species`.
        Rotational g-tensor components, ``{"A": g_aa, "B": g_bb, "C": g_cc}``.
        When given, the standard delta_elec = -(m_e/m_p) * g * B_obs is used
        instead of the crude 1/M_total fallback. Components may be negative.
    correction_bob_params : dict or None
        Per-element BOB u-parameters. When supplied, computes:
            delta_bob = -Σ_a (m_e / m_a) * u_a^X
        Format: {elem_symbol: {comp_label: u_value_or_dict}}
        where each component value is a float (u, sigma unknown) or
        a dict {"u": float, "sigma_u": float|None}.
        This requires elems to be supplied.

    Returns
    -------
    list of CorrectedSpectralTarget (one per iso × component)
    """
    from backend.spectral.correction_models import (
        vpt2_delta_b, electronic_delta_b, bob_delta_b
    )

    mode = str(mode).strip().lower()
    ctbl = correction_table or {}
    targets = []

    for iso in isotopologues:
        name = str(iso.get("name", "iso"))
        obs = np.asarray(iso["obs_constants"], dtype=float)
        alpha = np.asarray(iso.get("alpha_constants", np.zeros(len(obs))), dtype=float)
        if iso.get("sigma_constants") is not None:
            sigma = np.asarray(iso["sigma_constants"], dtype=float)
        else:
            from backend.spectral.spectral import default_sigma_constants
            sigma = default_sigma_constants(
                obs, iso.get("component_indices", list(range(len(obs)))))
        # The coherent model error -- the B0-versus-Be gap -- as distinct from
        # measurement precision. This is the part a vibrational correction
        # supersedes; see the sigma_exp adjustment below.
        sys_sig_in = iso.get("sigma_systematic_constants")
        sigma_sys = (np.asarray(sys_sig_in, dtype=float).ravel()
                     if sys_sig_in is not None else None)
        idx = np.asarray(
            iso.get("component_indices", list(range(len(obs)))), dtype=int
        )
        masses = list(iso.get("masses", []))
        total_mass = float(sum(masses)) if masses else 0.0

        iso_ctbl = ctbl.get(name, {})

        for k, comp in enumerate(idx):
            comp = int(comp)
            comp_label = _COMP_LABELS.get(comp, f"R{comp}")
            b0 = float(obs[k])
            sigma_exp = float(sigma[k]) if k < len(sigma) else 1.0
            alpha_val = float(alpha[k]) if k < len(alpha) else 0.0

            records = []

            # ── Vibrational correction (priority-ordered) ─────────────────────

            # Priority 1: user correction_table
            if mode != "alpha_only" and comp_label in iso_ctbl:
                spec = iso_ctbl[comp_label]
                if "delta_mhz" in spec:
                    delta = float(spec["delta_mhz"])
                else:
                    delta = vpt2_delta_b(float(spec["alpha_sum_mhz"]))

                sig_corr = spec.get("sigma_mhz", None)
                if sig_corr is not None:
                    sig_corr = float(sig_corr)
                elif sigma_vib_fraction > 0.0:
                    sig_corr = abs(delta) * sigma_vib_fraction

                records.append(CorrectionRecord(
                    isotopologue_label=name,
                    component=comp_label,
                    delta_mhz=delta,
                    sigma_mhz=sig_corr,
                    source=str(spec.get("source", "user")),
                    method=str(spec.get("method", "VPT2")),
                    basis=spec.get("basis", None),
                    notes=spec.get("notes", None),
                ))

            # Priority 2: existing alpha_constants
            elif mode != "user_only" and alpha_val != 0.0:
                delta = vpt2_delta_b(alpha_val)
                sig_corr = (abs(delta) * sigma_vib_fraction) if sigma_vib_fraction > 0.0 else None
                records.append(CorrectionRecord(
                    isotopologue_label=name,
                    component=comp_label,
                    delta_mhz=delta,
                    sigma_mhz=sig_corr,
                    source="alpha_fallback",
                    method="VPT2",
                ))

            # No vibrational correction available
            if not records:
                records.append(CorrectionRecord(
                    isotopologue_label=name,
                    component=comp_label,
                    delta_mhz=0.0,
                    sigma_mhz=None,
                    source="none",
                    method="none",
                    quality_flags=["no_correction"],
                ))

            # ── Electronic correction ────────────────────────────────────────
            if correction_elec and total_mass > 0.0:
                # g may be given once for the molecule or per isotopologue. It
                # is genuinely isotope-dependent -- the rotational g-tensor
                # divides by the inertia tensor, so H2-16O's g_bb is +0.682
                # against D2-16O's +0.341 at HF/6-31g, a factor of two -- and
                # the correction is applied per species, so a single g quietly
                # mis-corrects every substituted one.
                g_here = _g_for_species(g_tensor, name)
                g_val = (g_here or {}).get(comp_label)
                g_val = _finite_or_none(g_val)
                delta_e = electronic_delta_b(b0, total_mass, g_value=g_val)
                if g_val is not None:
                    notes_e = f"-(m_e/m_p)*g*B_obs with g_{comp_label}={g_val:g}"
                    frac = sigma_elec_fraction
                    flags: list = []
                else:
                    # No g-tensor: apply nothing, and say how much is unknown.
                    #
                    # The old fallback, -(m_e/M_total)*B_obs, is not the standard
                    # formula. It is off by roughly (M_total * g) and takes the
                    # wrong sign whenever g is negative, which is common. A
                    # wrong-signed point estimate cannot be rescued by widening
                    # its sigma: a value -x with sigma x spans [-2x, 0] and never
                    # reaches a true value of +y. Reporting zero with an honest
                    # bound is unbiased and strictly better.
                    #
                    # The bound comes from the real formula, delta = -(m_e/m_p)*g*B,
                    # evaluated at the largest g a molecule plausibly shows.
                    delta_e = 0.0
                    notes_e = (
                        "no g_tensor supplied: electronic correction not applied; "
                        f"sigma covers |g| up to {_G_MAX_TYPICAL:g}. Supply "
                        "g_tensor for the standard -(m_e/m_p)*g*B_obs correction."
                    )
                    frac = 0.0
                    flags = ["electronic_no_g_tensor", "electronic_not_applied"]
                if g_val is not None:
                    sig_e = abs(delta_e) * frac if frac > 0.0 else None
                else:
                    sig_e = _M_E_OVER_M_P * _G_MAX_TYPICAL * abs(float(b0))
                records.append(CorrectionRecord(
                    isotopologue_label=name,
                    component=comp_label,
                    delta_mhz=delta_e,
                    sigma_mhz=sig_e,
                    source="computed",
                    method="elec",
                    notes=notes_e,
                    quality_flags=flags,
                ))

            # ── Born-Oppenheimer Breakdown correction ─────────────────────────
            if correction_bob_params and elems and masses:
                delta_b, sig_b = bob_delta_b(
                    elems, masses, comp_label, correction_bob_params, b0)
                if delta_b != 0.0 or sig_b is not None:
                    records.append(CorrectionRecord(
                        isotopologue_label=name,
                        component=comp_label,
                        delta_mhz=delta_b,
                        sigma_mhz=sig_b,
                        source="user",
                        method="BOB",
                        notes="BOB: -Σ_a (m_e/m_a)*u_a",
                    ))

            total_delta = sum(r.delta_mhz for r in records)
            b_e_se = b0 + total_delta

            # Do not charge for an error that has just been removed.
            #
            # sigma_exp is dominated by the r_0-versus-r_e model gap: the
            # measured constant is a ground-state one, the fitted structure is
            # rigid, and that mismatch is a few tenths of a percent while the
            # frequency itself is measured to about one part in 1e7. Applying a
            # vibrational correction is precisely the act of removing that gap
            # -- so continuing to carry it in the weighting sigma double-counts
            # it, and what remains is only how well the correction is known.
            #
            # Measured on formyl fluoride's B at B3LYP/6-31G(d): sigma_exp 58.8
            # MHz against a correction sigma of 11.7, so the corrected target
            # was weighted 5x too loosely -- and weight goes as 1/sigma^2, so
            # the data carried 25x less influence than it had earned. The
            # engine was paying for the correction and then discarding it.
            #
            # Only the coherent (systematic) part is removed, and only when a
            # real vibrational correction was applied. Whatever the caller did
            # not declare systematic stays, and the relative sigma floor in
            # SpectralEngine still applies downstream, so no weight can run
            # away.
            sigma_exp_eff = sigma_exp
            # Vibrational records are whatever is neither the electronic nor
            # the BOB term nor the explicit no-correction placeholder. Matching
            # on a list of method names instead silently missed
            # "VPT2_semidiag", which is what the Hessian-built table stamps --
            # i.e. every correction this engine generates itself.
            corrected_vib = any(_is_vibrational(r) for r in records)
            if corrected_vib:
                s_sys = None
                # The engine's own estimate (auto_systematic_sigma) is not
                # part of the quoted sigma, so there is nothing to take out.
                if (sigma_sys is not None and k < sigma_sys.size
                        and not iso.get("sigma_systematic_estimated", False)):
                    s_sys = float(sigma_sys[k])
                elif iso.get("sigma_constants") is None:
                    # Auto-derived sigma is model gap end to end.
                    s_sys = sigma_exp
                if s_sys is not None and s_sys > 0.0:
                    sigma_exp_eff = float(
                        max(sigma_exp ** 2 - min(s_sys, sigma_exp) ** 2, 0.0) ** 0.5
                    )
            sigma_eff = _propagate_sigma(sigma_exp_eff, [r.sigma_mhz for r in records])

            targets.append(CorrectedSpectralTarget(
                isotopologue_label=name,
                component=comp_label,
                component_index=comp,
                b0_mhz=b0,
                sigma_exp_mhz=sigma_exp,
                value_mhz=b_e_se,
                sigma_mhz=sigma_eff,
                correction_records=records,
            ))

    if planarity_constraint and coords_ang is not None:
        targets = apply_planarity_constraint(targets, isotopologues, coords_ang)
    if defect_bias_floor and coords_ang is not None:
        targets = _apply_defect_bias_floor(targets, isotopologues, coords_ang)
    if defect_bias_scale and coords_ang is not None:
        targets = apply_defect_bias_scale(targets, isotopologues, coords_ang)
    return targets


def apply_planarity_constraint(targets, isotopologues, coords_ang,
                               tol_amu_a2=1e-9, planar_tol=1e-3):
    """Force a planar species' corrected constants to satisfy I_c = I_a + I_b.

    A planar rigid molecule has zero inertial defect exactly. Any fitted
    structure is rigid, so *its* defect is zero by construction and
    constraining the structure achieves nothing -- the defect that survives
    lives in the corrected constants, and it is pure correction error.

    Measured on ozone, that error does not spread evenly. The A constant
    carries by far the largest vibrational correction, and it is also the only
    constant that meaningfully determines the bond angle: dB/dtheta is
    30 MHz per 0.01 degree for A against 1.45 and 0.76 for B and C. So the
    correction bias lands almost entirely in the angle, which is why ozone's
    bond comes out 0.3 sigma from its equilibrium reference while the angle is
    7.9 sigma out.

    The fix is to spend the defect where it is least trusted. Writing the
    constraint as f(delta) = I_c - I_a - I_b = 0 and moving the three
    corrections by the smallest sigma-weighted amount that satisfies it,

        d_delta = -f0 * (W g) / (g^T W g),    W = diag(sigma^2)

    puts most of the adjustment on the component with the widest sigma, which
    is the one whose correction is least believable -- normally A. The
    constants themselves are never touched, only the corrections applied to
    them, and a species that is already consistent is left alone.

    MEASURED ON OZONE, AND IT CANNOT REACH THE PROBLEM. The constraint works:
    residual defects of 0.005 to 0.022 amu.A^2 collapse to about 1e-6. But the
    adjustment it makes to A is only 0.15 to 0.65 MHz, and at dA/dtheta of
    30 MHz per 0.01 degree that is 0.0002 degrees of angle. The 0.105 degree
    error needs roughly 315 MHz of A, five hundred times more than the whole
    residual defect can supply, and the fitted geometry does not move at all.

    The reason is structural rather than a matter of tuning: the bias that
    misplaces the angle preserves planarity, so the inertial defect is blind to
    it by construction. A constraint can only remove the part of the error that
    violates it.

    Kept because it is correct, cheap, and does remove a real inconsistency
    from the corrected constants -- but it is not a fix for angle bias.

    Only planar molecules qualify, and planarity is read off the geometry
    rather than taken on trust. That restriction is what makes the constraint
    safe: a planar molecule's defect is zero whatever its bond lengths and
    angles turn out to be, so the target is known before the fit. A non-planar
    molecule's defect is a function of the structure being determined, so
    constraining to it would be circular, and those species are skipped.
    """
    coords = np.asarray(coords_ang, dtype=float)
    if coords.ndim != 2 or coords.shape[1] != 3:
        return targets
    # Planar means every atom lies in one plane: the smallest singular value of
    # the centred coordinates vanishes.
    centred = coords - coords.mean(axis=0)
    if float(np.linalg.svd(centred, compute_uv=False)[-1]) > planar_tol:
        return targets

    by_species: dict = {}
    for t in targets:
        by_species.setdefault(t.isotopologue_label, []).append(t)

    for label, group in by_species.items():
        if len(group) != 3:
            continue
        vals = np.empty(3)
        sig = np.empty(3)
        slot = {}
        ok = True
        for t in group:
            c = int(t.component_index)
            if c not in (0, 1, 2) or not np.isfinite(t.value_mhz) \
                    or t.value_mhz <= 0:
                ok = False
                break
            vals[c] = float(t.value_mhz)
            sig[c] = max(float(t.sigma_mhz), 1e-9)
            slot[c] = t
        if not ok or len(slot) != 3:
            continue

        inertia = _INERTIA_TO_MHZ / vals
        f0 = float(inertia[2] - inertia[1] - inertia[0])
        if abs(f0) < tol_amu_a2:
            continue
        # d(I_k)/d(value_k) = -K / value_k^2, and f = I_c - I_b - I_a
        g = np.array([+_INERTIA_TO_MHZ / vals[0] ** 2,
                      +_INERTIA_TO_MHZ / vals[1] ** 2,
                      -_INERTIA_TO_MHZ / vals[2] ** 2])
        w = sig ** 2
        denom = float(g @ (w * g))
        if denom <= 0.0 or not np.isfinite(denom):
            continue
        step = -f0 * (w * g) / denom
        for c, t in slot.items():
            t.value_mhz = float(t.value_mhz + step[c])
            t.correction_records.append(CorrectionRecord(
                isotopologue_label=label,
                component=t.component,
                delta_mhz=float(step[c]),
                sigma_mhz=abs(float(step[c])),
                source="planarity",
                method="inertial_defect_constraint",
                notes=(f"defect {f0:+.4g} amu.A^2 removed; sigma-weighted "
                       f"share {step[c]:+.4g} MHz"),
                quality_flags=["planarity_constrained"],
            ))
    return targets


def _apply_defect_bias_floor(targets, isotopologues, coords_ang):
    """Raise each sigma to the residual inertial defect left after correcting.

    (Off by default and not reachable from MolecularOptimizer or the CLI --
    only resolve_corrections(defect_bias_floor=True) runs it; superseded by
    apply_defect_bias_scale below. It reads defect_model_sigma, which puts the
    whole residue on every component's moment; measured as a model-error
    sigma that split ran 0.007-9.1x the B0-Be gaps (decisions D-67).
    apply_defect_bias_scale applies one ratio to all three components and
    does not share it.)

    The inertial defect I_c - I_a - I_b is zero for a rigid planar molecule and
    a fixed negative number for a rigid non-planar one, so once a structure's
    own defect is subtracted what remains is vibrational contamination and
    nothing else. Applying the vibrational correction is meant to remove it.
    Whatever survives is therefore correction error, measured without reference
    to any published structure -- which is what makes this a bias detector
    rather than another opinion about the force field.

    Measured across the reference set at RHF/6-31G, as the ratio of the
    residual defect after correcting to the one before:

        water                0.06 - 0.10     correction works
        ozone                0.04 - 0.09     works
        fluoroethane         0.09 - 0.36     works
        chlorofluoromethane  0.31            works
        formyl fluoride      0.54 - 0.62     modest
        vinyl fluoride       1.66            makes it worse
        acetyl fluoride      2.2  - 64       makes it much worse

    The last two are exactly the molecules where the fit degrades a good
    quantum prior -- theory alone beats the hybrid on vinyl fluoride and acetyl
    fluoride and on nothing else in the set -- so a probe that never sees a
    reference structure picks out the biased targets on its own.

    Vinyl fluoride, re-measured by species (2026-11-19; RHF/6-31G and
    B3LYP/6-31G(d) give the same ratios): the parent goes 0.088 -> 0.001 amu A^2
    (ratio 0.01, the correction works); 787 and 791 0.4-0.6; 784, 788 and 789
    1.9-2.0. Those are the species whose A0 the compilation gives as round
    numbers, and 784 and 788 have negative defects before any correction. So
    for vinyl fluoride the probe is mostly detecting poor input A values, not
    correction bias (dev/monofluoro_references.py; those constants were
    replaced by Hayashi & Inagusa's 1989 measurements, D-32). Nor does
    "theory beats the hybrid" hold at code 5cfc5d4: RHF theory 19.05 mA,
    hybrid 18.34 mA against the module's reference.

    It also catches sigmas that are absurd on their face. Acetyl fluoride's A
    constants leave the correction chain with sigma of 0.5 to 2.8 MHz while the
    defect says its corrected constants are mutually inconsistent at about
    33 MHz: the fit was being told to match them ten to sixty times more
    tightly than they deserve.

    Applied as a floor rather than in quadrature, because this is a lower bound
    on the correction error, not an independent contribution to it.

    MEASURED, AND IT DOES NOT HELP -- keep it off unless you want calibration
    rather than accuracy. Against the hybrid fit, with the offset-corrected
    prior:

        molecule          probe ratio   floor off   floor on
        vinyl fluoride       1.66 flag      7.95       6.39   better
        acetyl fluoride      2.2  flag      8.55       9.43   worse
        formyl fluoride      0.54 ctrl      6.45       7.78   worse

    It helped one flagged molecule, hurt the other, and damaged the control by
    20%, which is the part that settles it: formyl fluoride's correction
    demonstrably works, and the floor still loosened its sigmas enough to pull
    the fit from 6.45 back toward its 9.38 prior.

    The fault is a conflation. The probe's *ratio* is what detects bias; this
    uses the *absolute* residual as a sigma, and formyl fluoride's is 287 MHz
    -- large in absolute terms even while being a 1.8x improvement on the raw
    defect -- so it swamps the data.

    Underneath that is a real and awkward result: the honest sigma makes the
    answer worse here. Those corrected constants genuinely are inconsistent at
    ~287 MHz, so 287 MHz is the defensible weight, and at that weight the fit
    correctly defers to a prior that happens to be worse than the inconsistent
    data. Calibration cost 1.3 mA.

    So the defect probe is a good diagnostic and a bad sigma floor. It picked
    out, with no reference structure, exactly the two molecules in the set
    where theory alone beats the hybrid. That is worth keeping. Flooring sigma
    at its absolute residual is not.
    """
    by_species: dict = {}
    for t in targets:
        by_species.setdefault(t.isotopologue_label, []).append(t)
    masses_of = {str(iso.get("name", "iso")): iso.get("masses")
                 for iso in isotopologues}

    for label, group in by_species.items():
        if len(group) != 3:
            continue                      # the defect needs all three
        masses = masses_of.get(label)
        if masses is None:
            continue
        vals = np.empty(3, dtype=float)
        seen = set()
        for t in group:
            c = int(t.component_index)
            if c not in (0, 1, 2):
                break
            vals[c] = float(t.value_mhz)
            seen.add(c)
        if seen != {0, 1, 2}:
            continue
        floors = defect_model_sigma(vals, coords_ang, masses, [0, 1, 2])
        if floors is None:
            continue
        for t in group:
            floor = float(floors[int(t.component_index)])
            if np.isfinite(floor) and floor > float(t.sigma_mhz):
                t.sigma_mhz = floor
    return targets


def defect_improvement_ratio(b0_abc, corrected_abc, coords_ang, masses):
    """How much of a species' vibrational inertial defect the correction removed.

    Returns |defect after| / |defect before|, both measured against the rigid
    structure's own defect so that non-planarity is not mistaken for
    non-rigidity. Below 1 the correction is doing its job; above 1 it has made
    the constants *less* mutually consistent than the raw measurements were,
    which is only possible if the correction is wrong.

    None when the defect is undefined -- a linear species, or one whose three
    constants were not all measured.
    """
    b0 = np.asarray(b0_abc, dtype=float)
    corr = np.asarray(corrected_abc, dtype=float)
    if b0.size != 3 or corr.size != 3 or np.any(b0 <= 0) or np.any(corr <= 0):
        return None
    calc = _rotational_constants(np.asarray(coords_ang, dtype=float),
                                 np.asarray(masses, dtype=float))
    if np.any(~np.isfinite(calc)) or np.any(calc <= 0):
        return None

    def defect(abc):
        i = _INERTIA_TO_MHZ / np.asarray(abc, dtype=float)
        return float(i[2] - i[1] - i[0])

    d_struct = defect(calc)
    before = abs(defect(b0) - d_struct)
    after = abs(defect(corr) - d_struct)
    if before <= 0.0:
        return None
    return after / before


def apply_defect_bias_scale(targets, isotopologues, coords_ang):
    """Widen sigma in proportion to how badly the correction failed its own test.

    This is the defect probe used the way _apply_defect_bias_floor's own
    measurements say it should be. That function flooring sigma at the
    *absolute* residual defect made the fit worse, and the reason recorded
    there is precise: the probe's discriminating power is in the **ratio** of
    the residual defect to the raw one, while the absolute residual is a number
    whose size mostly tracks the molecule's moments of inertia. Formyl
    fluoride's correction works -- it improves the defect 1.8x -- and was still
    handed a 287 MHz sigma that swamped its data and cost 1.3 mA.

    So scale instead of floor:

        sigma -> sigma * max(1, |defect after| / |defect before|)

    A correction that removes defect is left entirely alone, whatever its
    molecule's absolute scale, which is what protects the controls. Only a
    correction that made the constants *less* self-consistent than the raw
    measurements is down-weighted, and it is down-weighted by exactly how much
    it failed by. Measured on the reference set the flagged molecules are vinyl
    fluoride (1.66) and acetyl fluoride (2.2-64), which are also the only two
    where theory alone beats the hybrid.

    Like the floor, this never touches the constants or the corrections
    themselves, only the weight the fit gives them, and species whose defect is
    undefined are skipped.

    MEASURED at RHF/6-31G against the offset-corrected prior, hybrid RMS in mA:

        vinyl fluoride    7.95 -> 7.21    flagged, better
        fluoroethane      8.30 -> 7.40    flagged, better
        acetyl fluoride   8.55 -> 8.59    flagged, neutral
        formyl fluoride   6.45 -> 6.45    control, untouched
        five others          unchanged    ratio < 1, untouched
        MEAN              8.63 -> 8.46

    Nothing in the set got worse. That is the whole difference from the floor,
    which bought vinyl fluoride 7.95 -> 6.39 and paid 6.45 -> 7.78 for it on a
    control whose correction demonstrably works.

    One caveat on where to use it. With a *bad* prior the widening defers to
    that prior, and the sign of the result follows the prior's quality rather
    than the probe's verdict: on the uncorrected theory prior the same flag
    moved vinyl fluoride 18.69 -> 19.47 (worse) and acetyl fluoride
    20.16 -> 17.69 (better). Honest sigmas are worth having either way, but the
    accuracy gain is only reliable once the prior is itself bias-corrected.
    """
    by_species: dict = {}
    for t in targets:
        by_species.setdefault(t.isotopologue_label, []).append(t)
    masses_of = {str(iso.get("name", "iso")): iso.get("masses")
                 for iso in isotopologues}

    for label, group in by_species.items():
        if len(group) != 3:
            continue                      # the defect needs all three
        masses = masses_of.get(label)
        if masses is None:
            continue
        b0 = np.empty(3, dtype=float)
        corr = np.empty(3, dtype=float)
        seen = set()
        for t in group:
            c = int(t.component_index)
            if c not in (0, 1, 2):
                break
            b0[c] = float(t.b0_mhz)
            corr[c] = float(t.value_mhz)
            seen.add(c)
        if seen != {0, 1, 2}:
            continue
        ratio = defect_improvement_ratio(b0, corr, coords_ang, masses)
        if ratio is None or not np.isfinite(ratio) or ratio <= 1.0:
            continue
        for t in group:
            t.sigma_mhz = float(t.sigma_mhz) * ratio
    return targets


# ── Apply corrections back to isotopologue dicts ──────────────────────────────

def apply_corrections_to_isotopologues(
    isotopologues: list,
    corrected_targets: list,
) -> list:
    """
    Return new isotopologue dicts with corrected equilibrium targets.

    For each corrected target, the corresponding isotopologue dict is updated:
      obs_constants  → Be,SE  (the corrected equilibrium value)
      alpha_constants → 0.0   (correction already absorbed)
      sigma_constants → sigma_eff (propagated uncertainty)

    and the error budget is split into what is model error and what is not,
    so the reported covariance charges each once:
      sigma_systematic_constants → the vibrational correction's own sigma,
          where a vibrational correction with a stated sigma was applied. The
          B0-versus-Be gap it stood for has been removed; what is left of the
          model error is how well the correction is known, and that is shared
          across isotopologues as the gap was (one force field for all of
          them). A correction of unstated quality leaves the gap in place:
          an unknown uncertainty is not zero.
      sigma_measurement_constants → everything else in sigma_eff: the
          measurement part of the original sigma (its stated measurement part
          if it had one, else all of it) and any electronic or BOB term.
      vibrational_correction_rows → per row, whether its systematic sigma is
          a vibrational correction's (the rows the fit's correlated weighting
          covers, SpectralEngine.weighting_covariance; D-292).
      vibrational_correction_mhz → per row, the vibrational correction added
          to B0 there (MHz; NaN on rows without one). Its spread across
          isotopologues sizes the non-shared part of the correction's error
          under correlated_floor "spread" (SpectralEngine.constant_error_parts).

    The corrected dicts are otherwise identical to the originals and remain
    compatible with SpectralEngine without any changes to that class.
    """
    # Build lookup: (iso_name, component_index) → CorrectedSpectralTarget
    lookup: dict = {}
    for t in corrected_targets:
        lookup[(t.isotopologue_label, t.component_index)] = t

    result = []
    for iso in isotopologues:
        name = str(iso.get("name", "iso"))
        obs = np.asarray(iso["obs_constants"], dtype=float).copy()
        sigma = np.asarray(iso.get("sigma_constants", np.ones(len(obs))), dtype=float).copy()
        alpha = np.zeros(len(obs), dtype=float)
        idx = np.asarray(
            iso.get("component_indices", list(range(len(obs)))), dtype=int
        )

        n = len(obs)

        def _vec(key):
            v = iso.get(key)
            if v is None:
                return None
            v = np.asarray(v, dtype=float).ravel()
            return v.copy() if v.size == n else None

        meas_in = _vec("sigma_measurement_constants")
        sys_in = _vec("sigma_systematic_constants")
        meas = sigma.copy() if meas_in is None else meas_in.copy()
        sys_out = np.zeros(n) if sys_in is None else sys_in.copy()
        touched = False
        vib_corrected = False
        vib_rows = np.zeros(n, dtype=bool)
        vib_delta = np.full(n, np.nan)

        for k, comp in enumerate(idx):
            key = (name, int(comp))
            if key in lookup:
                t = lookup[key]
                obs[k] = t.value_mhz
                sigma[k] = t.sigma_mhz
                # alpha[k] remains 0.0 — correction absorbed into obs
                touched = True
                vib_sq = sum(float(r.sigma_mhz) ** 2 for r in t.correction_records
                             if _is_vibrational(r) and r.sigma_mhz is not None)
                other_sq = sum(float(r.sigma_mhz) ** 2 for r in t.correction_records
                               if not _is_vibrational(r) and r.sigma_mhz is not None)
                m0 = (float(t.sigma_exp_mhz) if meas_in is None or k >= meas_in.size
                      else float(meas_in[k]))
                meas[k] = float(np.sqrt(m0 ** 2 + other_sq))
                if vib_sq > 0.0:
                    sys_out[k] = float(np.sqrt(vib_sq))
                    vib_corrected = True
                    vib_rows[k] = True
                    vib_delta[k] = sum(float(r.delta_mhz) for r in t.correction_records
                                       if _is_vibrational(r))

        new_iso = dict(iso)
        new_iso["obs_constants"] = obs
        new_iso["alpha_constants"] = alpha
        new_iso["sigma_constants"] = sigma
        if touched:
            new_iso["sigma_measurement_constants"] = meas
            if vib_corrected or sys_in is not None:
                new_iso["sigma_systematic_constants"] = sys_out
            new_iso["vibrational_correction_rows"] = vib_rows.tolist()
            new_iso["vibrational_correction_mhz"] = vib_delta.tolist()
        result.append(new_iso)

    return result


# ── Quality-control checks ────────────────────────────────────────────────────

def validate_correction_quality(
    corrected_targets: list,
    sigma_ratio_warn: float = 3.0,
) -> list:
    """
    Check corrected targets for quality issues. Returns a list of warning strings.

    Flags raised:
      - Mixed correction coverage: some isotopologues corrected, others not
      - Correction magnitude >> experimental uncertainty but correction sigma unknown
      - Component corrected in one isotopologue but missing in another
    """
    warnings_out = []

    by_iso: dict = {}
    for t in corrected_targets:
        by_iso.setdefault(t.isotopologue_label, []).append(t)

    # Determine which isotopologues have any non-trivial correction
    has_correction: dict = {}
    for name, targets in by_iso.items():
        has_correction[name] = any(
            r.source not in ("none",)
            for t in targets
            for r in t.correction_records
        )

    corrected_isos = [n for n, h in has_correction.items() if h]
    uncorrected_isos = [n for n, h in has_correction.items() if not h]
    if corrected_isos and uncorrected_isos:
        warnings_out.append(
            f"Mixed correction coverage: {corrected_isos} have vibrational corrections but "
            f"{uncorrected_isos} do not. Fitting mixed B0 and Be,SE targets introduces "
            "systematic error in the recovered geometry."
        )

    # Per-component coverage consistency across isotopologues
    by_comp: dict = {}
    for t in corrected_targets:
        by_comp.setdefault(t.component, {})[t.isotopologue_label] = t

    all_isos = set(by_iso.keys())
    for comp, iso_map in by_comp.items():
        corrected_in_comp = {
            n for n, t in iso_map.items()
            if any(r.source not in ("none",) for r in t.correction_records)
        }
        uncorrected_in_comp = all_isos - corrected_in_comp
        if corrected_in_comp and uncorrected_in_comp and len(all_isos) > 1:
            warnings_out.append(
                f"Component {comp}: corrected in {sorted(corrected_in_comp)} but "
                f"not in {sorted(uncorrected_in_comp)}."
            )

    # Correction magnitude vs. experimental uncertainty
    for t in corrected_targets:
        for r in t.correction_records:
            if r.source in ("none",) or r.delta_mhz == 0.0:
                continue
            sigma_floor = max(t.sigma_exp_mhz, 0.01)
            risk_ratio = abs(r.delta_mhz) / sigma_floor
            if risk_ratio > sigma_ratio_warn and r.sigma_mhz is None:
                r.quality_flags = list(r.quality_flags) + ["large_correction_unknown_sigma"]
                warnings_out.append(
                    f"{t.isotopologue_label}/{t.component}: correction "
                    f"{r.delta_mhz:+.1f} MHz is {risk_ratio:.1f}× the experimental "
                    f"sigma ({sigma_floor:.3f} MHz) but correction uncertainty is unknown — "
                    "consider supplying sigma_mhz in the correction table."
                )

    return warnings_out


# ── Human-readable summary ────────────────────────────────────────────────────

def correction_summary(corrected_targets: list) -> str:
    """
    Return a formatted table of corrected targets for printing.

    Columns: isotopologue | component | B0 (MHz) | delta (MHz) | Be,SE (MHz) | sigma_eff | source
    """
    header = (
        f"  {'Isotopologue':<14}  {'Comp':>4}  {'B0 (MHz)':>14}  "
        f"{'delta (MHz)':>12}  {'Be,SE (MHz)':>14}  {'sigma_eff':>10}  {'source':<18}"
    )
    sep = "  " + "-" * (len(header) - 2)
    lines = [header, sep]
    for t in corrected_targets:
        delta = t.total_delta_mhz
        sources = ", ".join(dict.fromkeys(r.source for r in t.correction_records))
        flags = []
        for r in t.correction_records:
            flags.extend(r.quality_flags)
        flag_str = f"  [{', '.join(flags)}]" if flags else ""
        lines.append(
            f"  {t.isotopologue_label:<14}  {t.component:>4}  {t.b0_mhz:>14.4f}  "
            f"{delta:>+12.4f}  {t.value_mhz:>14.4f}  {t.sigma_mhz:>10.4f}  {sources:<18}"
            f"{flag_str}"
        )
    return "\n".join(lines)
