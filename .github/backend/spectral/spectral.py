import dataclasses
import numpy as np
from scipy import constants
from backend.conformers.conformer_mixture import ConformerMixture
#: Relative floor on every observation sigma, as a fraction of the constant.
#: Represents the irreducible error of fitting a rigid rotor to ground-state
#: constants. Set to 0.0 to disable (only sensible for synthetic data whose
#: generating model matches the fitted one exactly).
DEFAULT_SIGMA_FLOOR_REL = 1.0e-3

#: Auto-derived observation sigma, as a fraction of the constant, per component
#: (A, B, C). Used when an isotopologue supplies no ``sigma_constants``.
#:
#: These are model error, not measurement error, and that is why they can be
#: defaulted at all. A spectrometer determines a rotational constant to roughly
#: one part in 1e7; what limits the fit is that the measured quantity is a
#: ground-state constant while the fitted structure is a rigid one, and the
#: r_0-versus-r_e gap is a few tenths of a percent. That gap is a property of
#: the physics, not of the molecule at hand, so a single calibrated fraction
#: transfers across molecules -- which is exactly the argument that lets the
#: quantum prior width be looked up from the level of theory instead of typed
#: in. A is given twice the fraction of B and C: it is the least well
#: determined by a rigid-rotor model, being most sensitive to the light-atom
#: positions that zero-point motion displaces most.
#:
#: Calibrated on the reference molecules (see dev/monofluoro_references.py,
#: whose SIGMA_REL carries the same values) and validated by the coverage runs
#: in scripts/uncertainty_calibration.py. Supplying sigma_constants explicitly
#: always wins; do so whenever the source paper quotes a real uncertainty.
DEFAULT_SIGMA_REL_ABC = (0.010, 0.005, 0.005)

#: Absolute floor so a pathological (zero or near-zero) constant cannot produce
#: a zero sigma and a division by zero downstream.
_SIGMA_ABS_FLOOR_MHZ = 1.0e-6


def defect_model_sigma(obs_constants, coords, masses, component_indices=None):
    """Model sigma measured from the data itself, via the inertial defect.

    The defect I_c - I_a - I_b is zero for a rigid planar molecule and a fixed
    negative number for a rigid non-planar one, so the difference between the
    defect of the *measured* constants and the defect of a *structure* is
    vibrational contamination and nothing else -- a per-species, data-driven
    residue. It was meant to measure the quantity the flat fraction in
    DEFAULT_SIGMA_REL_ABC guesses at; as a per-component sigma it does not
    (below).

    The structural part must be subtracted, not ignored: measured defects on
    this reference set run from +0.09 to -6.35 amu.A^2, which looks like a 70x
    spread in non-rigidity but is almost entirely non-planarity. Subtracting
    the structure's own defect collapses the range to 0.022-0.092 -- and that
    residue is the real signal. (Those are the parent species; over every
    benchmark species, ozone's included, the defects run -7.70 to +0.113 and
    the residue 0.001-0.113.)

    Converted to a relative sigma by dividing the defect through by the moment
    of inertia it perturbs, since B = K / I gives dB/B = dI/I -- the whole
    residue on every component, which is not how a B0 - Be gap divides
    among A, B and C. Measured against the B3LYP VPT2 gaps 0.5 |alpha_sum|
    on seven molecules it runs 0.17-8.9x on A, 0.05-6.1x on B and
    0.04-1.06x on C (too small on B and C everywhere but water; formyl
    fluoride's B 0.45x, fluoroethane's 20-25x too small; per-molecule
    medians), and against equilibrium-structure gaps 0.14-0.40x on B and C
    (vinyl fluoride, chlorofluoromethane, ozone); the flat
    DEFAULT_SIGMA_REL_ABC is closer in 19 of 21 molecule-components and 11 of
    12 (decisions D-67), so the engine no longer uses this for the model
    error. (This used to compare formyl fluoride's 0.21% with
    fluoroacetylene's VPT2 0.23% -- two molecules; at B3LYP/6-31G(d)
    fluoroacetylene's is 0.21%.) It remains the per-species residue
    _apply_defect_bias_floor reads after a correction.

    Needs all three constants (the defect is otherwise undefined), so linear
    molecules and partially-measured species get None (_apply_defect_bias_floor
    then skips the species).
    """
    obs = np.asarray(obs_constants, dtype=float).ravel()
    idx = (list(range(obs.size)) if component_indices is None
           else [int(c) for c in np.asarray(component_indices).ravel()])
    if sorted(idx) != [0, 1, 2] or np.any(obs <= 0):
        return None
    order = [idx.index(c) for c in (0, 1, 2)]
    abc = obs[order]
    inertia = _INERTIA_TO_MHZ / abc
    d_meas = float(inertia[2] - inertia[1] - inertia[0])
    calc = _rotational_constants(np.asarray(coords, dtype=float),
                                 np.asarray(masses, dtype=float))
    if np.any(~np.isfinite(calc)) or np.any(calc <= 0):
        return None
    i_calc = _INERTIA_TO_MHZ / calc
    d_struct = float(i_calc[2] - i_calc[1] - i_calc[0])
    d_vib = abs(d_meas - d_struct)
    rel = d_vib / np.maximum(inertia, 1e-12)
    out = np.empty(obs.size, dtype=float)
    for k, c in enumerate(idx):
        out[k] = max(float(rel[c]) * abs(float(obs[k])), _SIGMA_ABS_FLOOR_MHZ)
    return out


def default_sigma_constants(obs_constants, component_indices=None):
    """Model-error sigma for constants supplied without one, in MHz.

    Returns ``DEFAULT_SIGMA_REL_ABC[component] * |constant|``, aligned to the
    isotopologue's ``component_indices`` so a B-only species is weighted as a B
    and not as an A. The previous fallback was a flat 1 MHz for every
    component, which is not a calibrated statement about anything: on a 90 GHz
    A constant it claims one part in 90,000, and on a 500 MHz C constant one
    part in 500 -- a 180-fold difference in implied confidence created purely
    by the size of the number.
    """
    obs = np.asarray(obs_constants, dtype=float).ravel()
    idx = (np.arange(obs.size) if component_indices is None
           else np.asarray(component_indices, dtype=int).ravel())
    out = np.empty(obs.size, dtype=float)
    for k in range(obs.size):
        comp = int(idx[k]) if k < idx.size else k
        rel = (DEFAULT_SIGMA_REL_ABC[comp] if 0 <= comp < 3
               else DEFAULT_SIGMA_REL_ABC[1])
        out[k] = max(rel * abs(float(obs[k])), _SIGMA_ABS_FLOOR_MHZ)
    return out

from backend.spectral.centrifugal_distortion import (
    CD_LINEAR_PIN_OFF_AXIS_ANG,
    reduction_for_asymmetry,
    rotational_constants_mhz,
    CD_NAMES,
    CDConstants,
    cd_observed_from_iso,
    _CD_REDUCTION_ACCURACY,
    compute_cd_constants,
)
from backend.spectral.correction_models import RovibCorrection

#: The distortion constants a fit uses. The harmonic mapping is checked
#: against experiment on these three (analytic water: DJ +1.3%, DJK +2.2%, DK
#: -13.6%; dev/tests/test_cd_mapping_validation.py); the 40% model accuracy is
#: kept from before (T-110: one calibration molecule cannot set per-key
#: widths). delta_J and delta_K stay unfitted: since T-111 (N58) thiophene's
#: delta_K is within 2% at B3LYP, but water's is +9.5 MHz against +41.05.
CD_FIT_KEYS = ("DJ", "DJK", "DK")

#: Distortion notes already printed in this process: an engine is built per
#: fit, per restart and per bootstrap worker, and the same line each time
#: buried the first one.
_CD_PRINTED: set = set()


def _off_axis_ang(coords, masses) -> float:
    """The largest distance (Angstrom) of any atom from the molecule's axis --
    the line through the centre of mass along the principal axis of the
    smallest moment. 0 for an exactly linear chain."""
    x = np.asarray(coords, dtype=float)
    m = np.asarray(masses, dtype=float)
    r = x - (m[:, None] * x).sum(0) / m.sum()
    inertia = (np.einsum("i,jk->jk", m * np.einsum("ia,ia->i", r, r), np.eye(3))
               - np.einsum("i,ij,ik->jk", m, r, r))
    axis = np.linalg.eigh(inertia)[1][:, 0]
    return float(np.max(np.linalg.norm(r - np.outer(r @ axis, axis), axis=1)))


def _abc_from(component_indices, obs_constants):
    """[A, B, C] when all three are observed and form an asymmetric top's
    A >= B >= C > 0, else None."""
    try:
        have = {int(i): float(v) for i, v in zip(component_indices, obs_constants)}
    except (TypeError, ValueError):
        return None
    if not all(i in have for i in (0, 1, 2)):
        return None
    a, b, c = have[0], have[1], have[2]
    if not (np.isfinite([a, b, c]).all() and a >= b >= c > 0.0):
        return None
    return [a, b, c]


def _cd_print_once(message: str) -> None:
    if message not in _CD_PRINTED:
        _CD_PRINTED.add(message)
        print(message)

# h / (8π² · amu · Å²) → MHz; converts principal moments [amu·Å²] to rotational constants [MHz]
_INERTIA_TO_MHZ = (constants.h / (8 * np.pi**2 * constants.atomic_mass * (1e-10)**2)) * 1e-6


def _inertia_tensor(coords, masses):
    """Inertia tensor (3×3) in amu·Å², centered at center of mass."""
    cm = np.dot(masses, coords) / masses.sum()
    r = coords - cm
    r2 = np.einsum("ij,ij->i", r, r)
    return np.einsum("i,jk->jk", masses * r2, np.eye(3)) - np.einsum("i,ij,ik->jk", masses, r, r)


def _principal_moments(coords, masses):
    """Principal moments I_a <= I_b <= I_c in amu Ang^2, ordered to match A >= B >= C."""
    return np.sort(np.linalg.eigvalsh(
        _inertia_tensor(np.asarray(coords, dtype=float),
                        np.asarray(masses, dtype=float))))


def _rotational_constants(coords, masses):
    """
    Rotational constants A ≥ B ≥ C in MHz from Cartesian coords (Å) and masses (amu).
    Returns shape (3,).
    """
    eigvals = np.sort(np.linalg.eigvalsh(_inertia_tensor(coords, masses)))
    eigvals = np.where(eigvals > 1e-10, eigvals, np.inf)
    return _INERTIA_TO_MHZ / eigvals


def _jacobian_full(coords, masses, delta):
    """Full 3x(3N) Jacobian for (A,B,C) via central finite differences."""
    coords = np.asarray(coords, dtype=float)
    masses = np.asarray(masses, dtype=float)
    n = len(coords)
    j_full = np.zeros((3, 3 * n))
    flat = coords.ravel()
    abs_flat = np.abs(flat)
    local_delta = float(delta) * np.maximum(abs_flat, 1.0)
    for i in range(3 * n):
        di = local_delta[i]
        fwd = flat.copy()
        bwd = flat.copy()
        fwd[i] += di
        bwd[i] -= di
        j_full[:, i] = (
            _rotational_constants(fwd.reshape(n, 3), masses)
            - _rotational_constants(bwd.reshape(n, 3), masses)
        ) / (2 * di)
    return j_full


def _jacobian_full_analytic(coords, masses, delta, degeneracy_rel_tol=1e-4):
    """
    Full (3 × 3N) Jacobian ∂(A,B,C)/∂(flat x) in MHz/Å using dλ/dx = v^T (dI/dx) v
    for principal moments λ of the inertia tensor (same ordering as ``_rotational_constants``).

    Falls back to finite differences when moments are nearly degenerate or non-positive
    (linear / pathological geometries).
    """
    coords = np.asarray(coords, dtype=float)
    masses = np.asarray(masses, dtype=float)
    n = len(coords)
    I = _inertia_tensor(coords, masses)
    evals, evecs = np.linalg.eigh(I)
    if np.any(evals <= 1e-10):
        return _jacobian_full(coords, masses, delta)
    gaps = (evals[1] - evals[0], evals[2] - evals[1])
    scale = max(float(np.mean(evals)), 1e-12)
    if min(gaps) / scale < float(degeneracy_rel_tol):
        return _jacobian_full(coords, masses, delta)

    Mtot = float(masses.sum())
    mfrac = masses / Mtot
    cm = masses @ coords / Mtot
    r = coords - cm

    # Closed form of what a five-deep loop over atoms and axes used to
    # assemble (80-85% of the engine's own time in a fit). With
    # r_i = x_i - cm and dr_i/dx_{j,a} = (delta_ij - m_j/M) e_a,
    #     dI/dx_{j,a} = 2 u_j[a] 1 - (e_a u_j^T + u_j e_a^T),
    #     u_j = m_j r_j - (m_j/M) sum_i m_i r_i
    # (the centre-of-mass term is zero about the centre of mass, and kept so
    # the algebra is the loop's), hence for each principal axis v_s
    #     v_s^T dI v_s = 2 (u_j[a] - v_s[a] (u_j . v_s)).
    # Agrees with the loop to 2e-14 relative over 1400 random geometries of
    # 3-20 atoms; 22x faster at 7 atoms, 49x at 12.
    u = masses[:, None] * r - mfrac[:, None] * (masses @ r)[None, :]
    uv = u @ evecs                                         # (n, 3): u_j . v_s
    dlam = 2.0 * (u[None, :, :] - evecs.T[:, None, :] * uv.T[:, :, None])   # (s, j, a)
    return (-_INERTIA_TO_MHZ * dlam / (evals ** 2)[:, None, None]).reshape(3, 3 * n)


def sanitize_isotopologues(
    isotopologues,
    coords,
    delta=1e-3,
    jacobian_row_norm_max=1e9,
    tiny_target_mhz=1e-3,
):
    """
    Remove or downweight numerically unstable spectral components.

    Returns
    -------
    cleaned : list[dict]
    notes   : list[str]
    """
    cleaned = []
    notes = []
    labels = ["A", "B", "C"]
    for iso_idx, iso in enumerate(isotopologues, start=1):
        masses = np.asarray(iso["masses"], dtype=float)
        obs = np.asarray(iso["obs_constants"], dtype=float)
        idx = np.asarray(iso.get("component_indices", list(range(len(obs)))), dtype=int)
        if iso.get("sigma_constants") is not None:
            sig = np.asarray(iso["sigma_constants"], dtype=float)
        else:
            sig = default_sigma_constants(obs, idx)
            rel = ", ".join(f"{100 * r:g}%" for r in DEFAULT_SIGMA_REL_ABC)
            notes.append(
                f"{iso.get('name', f'iso_{iso_idx}')}: no sigma_constants given; "
                f"using the calibrated model-error default ({rel} of |A|,|B|,|C|) "
                f"-- the r_0-vs-r_e gap, not measurement precision. "
                f"Supply sigma_constants to override."
            )
        alpha = np.asarray(iso.get("alpha_constants", np.zeros(len(obs))), dtype=float)
        delta_total_in = iso.get("delta_total_constants")
        delta_total = (
            np.asarray(delta_total_in, dtype=float).ravel()
            if delta_total_in is not None
            else None
        )

        def _target(k_local):
            if delta_total is not None and k_local < delta_total.size and np.isfinite(delta_total[k_local]):
                return float(obs[k_local] + delta_total[k_local])
            return float(obs[k_local] + 0.5 * alpha[k_local])

        calc_abc = _rotational_constants(coords, masses)
        j_full = _jacobian_full_analytic(coords, masses, delta)
        keep = []
        out_obs, out_sig, out_alpha = [], [], []
        out_delta_total = []
        dropped = []
        for k, comp in enumerate(idx):
            comp = int(comp)
            target = _target(k)
            calc = float(calc_abc[comp]) if 0 <= comp < 3 else np.nan
            jn = float(np.linalg.norm(j_full[comp])) if 0 <= comp < 3 else np.inf
            unstable = (not np.isfinite(calc)) or (not np.isfinite(jn))
            unstable = unstable or (jn > jacobian_row_norm_max)
            # A moment of zero (a linear geometry's A) reads 0 from
            # _rotational_constants, where the constant is infinite. Off the
            # line, or on a line no axis lies along, round-off gives its row a
            # norm past jacobian_row_norm_max; exactly on an axis the row is
            # zero by symmetry, and A was kept against a computed 0 (B4(h)).
            unstable = unstable or (0 <= comp < 3 and calc == 0.0)
            # Linear/near-linear A-like targets near zero are often ill-conditioned.
            unstable = unstable or (abs(target) < tiny_target_mhz and comp == 0)
            if unstable:
                dropped.append(labels[comp] if 0 <= comp < 3 else f"R{comp}")
                continue
            keep.append(comp)
            out_obs.append(float(obs[k]))
            out_sig.append(max(float(sig[k]), 1e-12))
            out_alpha.append(float(alpha[k]))
            if delta_total is not None and k < delta_total.size:
                out_delta_total.append(float(delta_total[k]))
            else:
                out_delta_total.append(np.nan)

        if not keep:
            # Fail safe: keep the single most stable original component.
            best_i = 0
            best_norm = np.inf
            for k, comp in enumerate(idx):
                comp = int(comp)
                if 0 <= comp < 3:
                    nrm = float(np.linalg.norm(j_full[comp]))
                    if np.isfinite(nrm) and nrm < best_norm:
                        best_norm = nrm
                        best_i = k
            comp = int(idx[best_i])
            keep = [comp]
            out_obs = [float(obs[best_i])]
            out_sig = [max(float(sig[best_i]), 1e-12)]
            out_alpha = [float(alpha[best_i])]
            if delta_total is not None and best_i < delta_total.size:
                out_delta_total = [float(delta_total[best_i])]
            else:
                out_delta_total = [np.nan]
            dropped = [labels[int(c)] if 0 <= int(c) < 3 else f"R{int(c)}" for i, c in enumerate(idx) if i != best_i]

        if dropped:
            notes.append(
                f"Iso {iso_idx}: dropped unstable components {', '.join(dropped)}; "
                f"kept {', '.join(labels[c] if 0 <= c < 3 else f'R{c}' for c in keep)}."
            )

        # Slice the optional component-aligned correction vectors to keep them
        # aligned with the surviving indices.
        def _slice_optional(key):
            v = iso.get(key)
            if v is None:
                return None
            arr = np.asarray(v, dtype=float).ravel()
            kept_idx = []
            for k, comp in enumerate(idx):
                if int(comp) in keep:
                    kept_idx.append(k)
            kept_idx = [k for k in kept_idx if k < arr.size]
            return np.asarray([arr[k] for k in kept_idx], dtype=float) if kept_idx else None

        cleaned_iso = {
            "name": iso.get("name", f"iso_{iso_idx}"),
            "masses": masses,
            "obs_constants": np.asarray(out_obs, dtype=float),
            "component_indices": np.asarray(keep, dtype=int),
            "sigma_constants": np.asarray(out_sig, dtype=float),
            "alpha_constants": np.asarray(out_alpha, dtype=float),
            "torsion_sensitive": bool(iso.get("torsion_sensitive", False)),
            "rovib_table": iso.get("rovib_table", None),
        }
        # Carry through optional rovib correction fields (may be None).
        for key in (
            "delta_vib_constants",
            "delta_elec_constants",
            "delta_bob_constants",
            "sigma_correction_constants",
            "sigma_effective_constants",
            "sigma_systematic_constants",
            "sigma_measurement_constants",
            "vibrational_correction_rows",
            "vibrational_correction_mhz",
        ):
            sliced = _slice_optional(key)
            if sliced is not None:
                cleaned_iso[key] = sliced
        if any(np.isfinite(out_delta_total)):
            cleaned_iso["delta_total_constants"] = np.asarray(out_delta_total, dtype=float)
        if iso.get("rovib_correction") is not None:
            cleaned_iso["rovib_correction"] = iso["rovib_correction"]
        # Observed distortion constants are per isotopologue, not per
        # component, so they pass through whole. Dropping them made
        # fit_cd_constants a silent no-op on the default path: the warning
        # for "no isotopologue carries a cd_observed block" reads the raw
        # isotopologues, which did carry them.
        for key in ("cd_observed", "centrifugal_distortion", "cd_sigma",
                    "cd_model_sigma", "cd_reduction", "cd_reduction_source",
                    "cd_abc_observed", "cd_model_sigma_source"):
            if iso.get(key):
                cleaned_iso[key] = iso[key]
        cleaned.append(cleaned_iso)
    return cleaned, notes


class SpectralEngine:
    """
    Rotational constants and Jacobian for an arbitrary number of isotopologues.

    Parameters
    ----------
    isotopologues : list of dict
        Each entry requires:
            'masses'        : array-like (N,)  atomic masses in amu
            'obs_constants' : array-like (3,)  observed A, B, C in MHz
    delta : float
        Step scale used only when the Jacobian falls back to finite differences
        (``analytic_jacobian=False`` or near-degenerate principal moments).
    analytic_jacobian : bool
        If True (default), use the analytic inertia derivative for ∂(A,B,C)/∂x.
    jacobian_degeneracy_tol : float
        If relative gaps between sorted principal moments are below this, use FD.
    """

    def __init__(
        self,
        isotopologues,
        delta=1e-3,
        robust_loss="none",
        robust_param=1.0,
        sigma_floor_rel=DEFAULT_SIGMA_FLOOR_REL,
        systematic_in_weighting=False,
        sigma_floor_mhz=0.0,
        sigma_cap_mhz=None,
        max_weight=None,
        component_weight_map=None,
        torsion_aware_weighting=False,
        torsion_a_weight=1.0,
        conformer_defs=None,
        conformer_reference_coords=None,
        conformer_weight_mode="fixed",
        conformer_temperature_k=298.15,
        conformer_energy_unit="kcal/mol",
        analytic_jacobian=True,
        jacobian_degeneracy_tol=1e-4,
        cd_weight=0.0,
        fit_cd_constants=False,
        hess_bohr_for_cd=None,
        cd_fd_delta=0.05,
        cd_min_freq_cm=50.0,
        cd_sigma_fraction=0.05,
    ):
        if not isotopologues:
            raise ValueError("At least one isotopologue is required.")
        def _opt_arr(iso_dict, key):
            v = iso_dict.get(key)
            if v is None:
                return None
            return np.asarray(v, dtype=float)

        self.isotopologues = []
        _auto_sigma = []
        for k, iso in enumerate(isotopologues):
            if iso.get("sigma_constants") is None:
                _auto_sigma.append(str(iso.get("name", f"iso_{k+1}")))
            entry = {
                "name": str(iso.get("name", f"iso_{k+1}")),
                "masses": np.asarray(iso["masses"], dtype=float),
                "obs_constants": np.asarray(iso["obs_constants"], dtype=float),
                "component_indices": np.asarray(
                    iso.get("component_indices", list(range(len(iso["obs_constants"])))),
                    dtype=int,
                ),
                "sigma_constants": np.asarray(
                    iso["sigma_constants"] if iso.get("sigma_constants") is not None
                    else default_sigma_constants(
                        iso["obs_constants"],
                        iso.get("component_indices",
                                list(range(len(iso["obs_constants"]))))),
                    dtype=float,
                ),
                "alpha_constants": np.asarray(
                    iso.get("alpha_constants", np.zeros(len(iso["obs_constants"]))), dtype=float
                ),
                # Model error. It reaches the weights only through the opt-in
                # systematic_in_weighting floor (and the chi-square rescaling
                # floor, where sigma_constants carries it); the reported
                # covariance propagates it with its correlation across
                # isotopologues (MolecularOptimizer._systematic_covariance).
                "sigma_systematic_constants": _opt_arr(iso, "sigma_systematic_constants"),
                # The measurement part of sigma_constants, where sigma_constants
                # also carries model error (MolecularOptimizer derives it from
                # sigma_constants_include_systematic, and corrections set it).
                # Absent means sigma_constants is measurement only.
                "sigma_measurement_constants": _opt_arr(iso, "sigma_measurement_constants"),
                "torsion_sensitive": bool(iso.get("torsion_sensitive", False)),
                "rovib_table": iso.get("rovib_table", None),
            }
            for opt_key in (
                "delta_vib_constants",
                "delta_elec_constants",
                "delta_bob_constants",
                "delta_total_constants",
                "sigma_correction_constants",
                "sigma_effective_constants",
                "vibrational_correction_rows",
                "vibrational_correction_mhz",
            ):
                arr = _opt_arr(iso, opt_key)
                if arr is not None:
                    entry[opt_key] = arr
            if iso.get("rovib_correction") is not None:
                entry["rovib_correction"] = iso["rovib_correction"]
            cd_obs, cd_sig = cd_observed_from_iso(iso)
            # Keys cd_observed_from_iso does not know (the S reduction's d1 and
            # d2, a typo) used to vanish here without a word, so the "not
            # fitted" warning below never named them (T-112).
            _raw = iso.get("cd_observed") or iso.get("centrifugal_distortion") or {}
            _dropped = sorted(str(k) for k, v in dict(_raw).items()
                              if v is not None and k not in cd_obs)
            if _dropped:
                entry["cd_observed_dropped"] = _dropped
            if cd_obs:
                entry["cd_observed"] = cd_obs
            if cd_sig:
                entry["cd_sigma"] = cd_sig
            for key in ("cd_model_sigma", "cd_reduction", "cd_reduction_source",
                        "cd_model_sigma_source"):
                if iso.get(key):
                    entry[key] = iso[key]
            # The observed A, B, C as they arrive, before any correction step
            # replaces obs_constants with corrected targets (from a Hessian at
            # a poor start those had A negative: kappa -1.61 for water); the
            # 'auto' reduction is taken from these. Carried, never recomputed.
            entry["cd_abc_observed"] = (
                list(iso["cd_abc_observed"]) if iso.get("cd_abc_observed") is not None
                else _abc_from(entry["component_indices"], entry["obs_constants"]))
            self.isotopologues.append(entry)
        for iso in self.isotopologues:
            n = len(iso["obs_constants"])
            if len(iso["sigma_constants"]) != n or len(iso["alpha_constants"]) != n:
                raise ValueError("obs_constants, sigma_constants, and alpha_constants must match in length.")
            if len(iso["component_indices"]) != n:
                raise ValueError("component_indices length must match obs_constants length.")
        if _auto_sigma:
            rel = ", ".join(f"{100 * r:g}%" for r in DEFAULT_SIGMA_REL_ABC)
            print(
                f"  [sigma] No sigma_constants given for {len(_auto_sigma)} "
                f"isotopologue(s): {', '.join(_auto_sigma[:4])}"
                f"{' ...' if len(_auto_sigma) > 4 else ''}.\n"
                f"  [sigma] Using the calibrated model-error default "
                f"({rel} of |A|, |B|, |C|). This is the r_0-vs-r_e modelling\n"
                f"  [sigma] gap, not measurement precision; supply "
                f"sigma_constants to override."
            )
        self.delta = delta
        self.sigma_floor_rel = max(float(sigma_floor_rel), 0.0)
        self.systematic_in_weighting = bool(systematic_in_weighting)
        self.robust_loss = robust_loss.lower()
        self.robust_param = max(float(robust_param), 1e-12)
        self.sigma_floor_mhz = max(float(sigma_floor_mhz), 0.0)
        self.sigma_cap_mhz = None if sigma_cap_mhz is None else max(float(sigma_cap_mhz), self.sigma_floor_mhz)
        self.max_weight = None if max_weight is None else max(float(max_weight), 1e-12)
        cwm = component_weight_map or {}
        self.component_weight_map = {
            int(k): float(v) for k, v in cwm.items() if int(k) in (0, 1, 2)
        }
        self.torsion_aware_weighting = bool(torsion_aware_weighting)
        self.torsion_a_weight = float(torsion_a_weight)
        #: (rho, Q) of the vibrational correction's error: shared by one
        #: constant type across isotopologues (rho) and between types (Q, 3x3).
        #: Set by MolecularOptimizer (correlated_data_weighting); None weights
        #: every row on its own (see stacked).
        self.correlated_weighting = None
        #: Under correlated_weighting, where the relative floor sits on rows a
        #: vibrational correction was applied to: "measurement" (D-292, the
        #: default again since D-299), "total" (constant_error_parts; D-297) or
        #: "spread" ("total" with an independent part of at least the
        #: corrections' spread across isotopologues; T-158). Set by
        #: MolecularOptimizer.
        self.correlated_floor = "measurement"
        self._weighting_cache = None
        self.conformer_mixture = None
        if conformer_defs is not None:
            reference_coords = (
                np.asarray(conformer_reference_coords, dtype=float)
                if conformer_reference_coords is not None
                else np.zeros((len(self.isotopologues[0]["masses"]), 3), dtype=float)
            )
            self.conformer_mixture = ConformerMixture(
                reference_coords=reference_coords,
                conformer_defs=conformer_defs,
                weight_mode=conformer_weight_mode,
                temperature_k=conformer_temperature_k,
                energy_unit=conformer_energy_unit,
            )
        self.analytic_jacobian = bool(analytic_jacobian)
        self.jacobian_degeneracy_tol = max(float(jacobian_degeneracy_tol), 1e-15)
        self.cd_weight = max(float(cd_weight), 0.0)
        self.fit_cd_constants = bool(fit_cd_constants)
        self._hess_bohr_for_cd = (
            np.asarray(hess_bohr_for_cd, dtype=float).copy()
            if hess_bohr_for_cd is not None
            else None
        )
        # The geometry the Hessian above was computed at, in its frame, when
        # known (set_hessian_for_cd). Without it the prediction takes the
        # trial geometry's frame as the Hessian's.
        self._hess_coords_for_cd = None
        self._cd_fd_delta = float(cd_fd_delta)
        self._cd_min_freq_cm = float(cd_min_freq_cm)
        self._cd_sigma_fraction = max(float(cd_sigma_fraction), 1e-6)
        # The model part of each distortion row's sigma, fixed from the
        # constants as observed so it is a constant of the objective: one
        # computed from the current values would move with a bootstrap draw
        # of them (and, from the prediction, with the geometry). A given
        # cd_sigma is the measurement part and is added in quadrature. One
        # that arrives with the entry (cd_model_sigma: stated, or carried by
        # an engine rebuilt from another's entries) is kept rather than
        # recomputed from whatever the observed values now are.
        #
        # cd_weight scales every distortion row by sqrt(cd_weight), so a
        # row's noise is its sigma / sqrt(cd_weight): only cd_weight = 1
        # keeps the 40% its model part stands for (1e4 states 0.4%).
        unfitted = set()
        for entry in self.isotopologues:
            unfitted.update(entry.get("cd_observed_dropped", ()))
            cd_obs = entry.get("cd_observed") or {}
            if not cd_obs:
                continue
            default = self._default_cd_sigma(cd_obs)
            stated = self._stated_cd_model_sigma(entry, cd_obs)
            entry["cd_model_sigma"] = {
                k: v for k, v in {**default, **stated}.items() if k in default}
            # Where each key's model sigma comes from, for the report.
            frac = max(float(self._cd_sigma_fraction), _CD_REDUCTION_ACCURACY)
            entry.setdefault("cd_model_sigma_source", {
                k: ("stated" if k in stated
                    else "the 0.01 MHz floor" if abs(float(cd_obs[k])) * frac < 0.01
                    else "cd_sigma_fraction" if frac > _CD_REDUCTION_ACCURACY
                    else "default")
                for k in default})
            red = entry.get("cd_reduction")
            if red is not None and str(red).strip().upper() == "AUTO":
                entry.pop("cd_reduction", None)          # the default, stated
                red = None
            if red is not None:
                red = str(red).strip().upper()
                if red not in ("A", "S", "LINEAR"):
                    raise ValueError(
                        f"cd_reduction on {entry.get('name', 'iso')} is {entry['cd_reduction']!r}; "
                        f"it names the Watson reduction the observed distortion constants "
                        f"are quoted in, 'A' or 'S' (or 'linear' for a linear molecule's D)")
                entry["cd_reduction"] = "linear" if red == "LINEAR" else red
                entry.setdefault("cd_reduction_source", "stated")
            unfitted.update(k for k in cd_obs if k not in CD_FIT_KEYS)
        #: Observed distortion constants no row is built for (reported by
        #: the posterior as well as printed: the print is once per process).
        self.cd_unfitted_keys = sorted(unfitted)
        if unfitted and self.cd_weight > 0.0 and self.fit_cd_constants:
            _cd_print_once(
                f"[cd-warning] observed {', '.join(sorted(unfitted))} not fitted: the "
                f"harmonic mapping is checked on {', '.join(CD_FIT_KEYS)} only (on "
                f"water the predicted delta_K is a quarter of the observed one).")
        self._cd_jacobian_cache: dict[tuple, np.ndarray] = {}

    @staticmethod
    def _stated_cd_model_sigma(entry: dict, cd_obs: dict) -> dict:
        """The model sigmas an entry states, checked: each a finite, positive
        number of MHz for an observed constant. A zero, negative or NaN used
        to fall back to 40% without a word, inf silently dropped the row from
        the fit, and a string raised without naming the key."""
        name = entry.get("name", "iso")
        out = {}
        for k, v in dict(entry.get("cd_model_sigma") or {}).items():
            try:
                fv = float(v)
            except (TypeError, ValueError):
                fv = float("nan")
            if not np.isfinite(fv) or fv <= 0.0:
                raise ValueError(
                    f"cd_model_sigma[{k!r}] on {name} is {v!r}; it must be a finite, "
                    f"positive number of MHz (the model's error on that constant)")
            if k not in cd_obs:
                _cd_print_once(f"[cd-warning] cd_model_sigma on {name} names {k}, which has "
                               f"no observed value: ignored.")
                continue
            out[k] = fv
        return out

    def set_hessian_for_cd(self, hess_bohr, coords=None) -> None:
        """Update Hessian used to predict harmonic CD constants during optimization.

        ``coords`` is the geometry the Hessian was computed at, in the
        Hessian's own Cartesian frame. With it, every prediction first turns
        the trial geometry onto that frame (_predict_cd_for_iso); without it
        the trial geometry's frame is taken as the Hessian's, as before.
        """
        if hess_bohr is None:
            self._hess_bohr_for_cd = None
            self._hess_coords_for_cd = None
        else:
            self._hess_bohr_for_cd = np.asarray(hess_bohr, dtype=float).copy()
            self._hess_coords_for_cd = (
                None if coords is None
                else np.asarray(coords, dtype=float).reshape(-1, 3).copy())
        self._cd_jacobian_cache.clear()

    def cd_frame_coords(self, coords):
        """``coords`` turned and shifted onto the frame of the Hessian the
        distortion constants are predicted from (unweighted least squares), or
        ``coords`` unchanged when that frame is not known.

        Unweighted rather than the mass-weighted Eckart frame, which is the
        principled one for separating rotation from vibration; at the
        geometries a fit visits the two differ by 0.3-2 degrees, the
        constants by 0.1-0.5% (at most 0.022 of a row's sigma) and the fitted
        bonds by at most 0.06 mA (T-36, formyl fluoride, vinyl fluoride and
        chlorofluoromethane at HF/6-31G) -- either removes the orientation
        dependence below, which is what matters.

        A Cartesian Hessian belongs to the orientation it was computed in.
        Predicting from it at a trial geometry in another orientation mixed
        the two frames, so the predicted constants changed when the molecule
        merely turned: formyl fluoride (HF/6-31G), DJ/DJK/DK up to 0.5% for a
        0.01 rad rotation while A, B and C moved 1e-15. A fit with distortion
        rows then turned the molecule to fit them -- a direction nothing else
        resists -- and every straight-line step along a rotation also
        stretched it, so steps over ~2 mA were refused and the fits crawled
        (5 of 9 still moving at 200 iterations with autoconfig off, T-32).
        """
        x = np.asarray(coords, dtype=float)
        ref = self._hess_coords_for_cd
        if ref is None or ref.shape != x.shape:
            return x
        p, q = x - x.mean(axis=0), ref - ref.mean(axis=0)
        u, _, vt = np.linalg.svd(p.T @ q)
        d = np.sign(np.linalg.det(vt.T @ u.T))
        rot = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
        return (rot @ p.T).T + ref.mean(axis=0)

    def _predict_cd_for_iso(self, iso: dict, coords) -> CDConstants | None:
        """The harmonic distortion constants at ``coords``, from the Hessian.

        At the given coordinates, whenever a Hessian is set. A prediction
        attached to the isotopologue (rovib_correction.pred_cd, which
        harmonic_cd_from_hessian writes at each Hessian refresh) used to win,
        and it does not move with the geometry: the rows built from it had a
        zero Jacobian (|J_cd| = 0.000 on water against 974 without it), so
        they constrained nothing and added a constant to the residual. The
        attached prediction is used only when there is no Hessian -- where
        no distortion rows are built at all.
        """
        if self._hess_bohr_for_cd is None:
            corr = iso.get("rovib_correction")
            if isinstance(corr, RovibCorrection) and corr.pred_cd is not None:
                return corr.pred_cd
            return None
        return compute_cd_constants(
            self._hess_bohr_for_cd,
            self.cd_frame_coords(coords),
            iso["masses"],
            reduction=self._cd_reduction(iso, coords),
            min_freq_cm=self._cd_min_freq_cm,
            fd_delta=self._cd_fd_delta,
            sigma_fraction=self._cd_sigma_fraction,
            with_residual=False,
        )

    def _cd_reduction(self, iso: dict, coords) -> str:
        """The Watson reduction an isotopologue's distortion rows are predicted
        in, fixed for the fit.

        DJ, DJK and DK are reduction-specific: from the same tau, A - S is
        -2 d2, +12 d2 and -10 d2 (water: -3.8%, +3.7%, -0.8%). The observed
        block's reduction, cd_reduction, is used when stated. Otherwise the
        asymmetry rule ('auto': S when |kappa| >= 0.9) is taken once, at the
        first geometry predicted, and kept: re-deciding it per call stepped
        every row by those amounts whenever kappa crossed 0.9 mid-fit."""
        red = iso.get("cd_reduction")
        if red:
            return str(red)
        # A linear molecule: decided here, once, like the reduction, so every
        # prediction of the fit -- and each finite-difference step of the
        # rows' Jacobian -- takes the same branch (CD_LINEAR_PIN_OFF_AXIS_ANG).
        b_only = all(sorted({int(i) for i in np.ravel(e.get("component_indices", []))}) == [1]
                     for e in self.isotopologues)
        off = _off_axis_ang(coords, iso["masses"])
        if b_only and off < CD_LINEAR_PIN_OFF_AXIS_ANG:
            iso["cd_reduction"] = "linear"
            iso["cd_reduction_source"] = (f"auto (linear: B alone observed, atoms within "
                                          f"{off:.2f} A of the axis at the start geometry)")
            # The rows are configured even if no Hessian is set yet (the
            # harmonic table pins first): say so then too.
            if self.cd_weight > 0.0 and self.fit_cd_constants:
                _cd_print_once(
                    f"[cd-note] {iso.get('name', 'iso')}: predicted as a linear molecule (D "
                    f"only, fitted as DJ; B alone observed, atoms within {off:.2f} A of the "
                    f"axis); state cd_reduction 'A' or 'S' if it is not linear.")
            return "linear"
        abc, where = self._observed_abc(iso)
        if abc is None:
            abc, where = rotational_constants_mhz(coords, iso["masses"]), "at the start geometry"
        red = reduction_for_asymmetry(abc)
        a, b, c = (float(v) for v in abc)
        kappa = (2.0 * b - a - c) / (a - c) if abs(a - c) > 1e-12 else float("nan")
        iso["cd_reduction"] = red
        iso["cd_reduction_source"] = f"auto (kappa {kappa:+.3f} {where})"
        if self.cd_weight > 0.0 and self.fit_cd_constants:
            _cd_print_once(
                f"[cd-note] {iso.get('name', 'iso')}: distortion rows are predicted in the "
                f"Watson {red} reduction (kappa {kappa:+.3f} {where}); state cd_reduction "
                f"if the observed constants are quoted in the other one.")
        return red

    def _observed_abc(self, iso: dict):
        """Observed A, B, C to take 'auto' from, and where they came from: the
        isotopologue's own when it has all three, else the first (parent)
        isotopologue's that has, else (None, ''). The data choose the same
        reduction in every start and restart; the start geometry did not
        (water started at 150 degrees pinned S, kappa -0.99, against the
        observed constants' -0.44)."""
        def full(entry):
            abc = entry.get("cd_abc_observed")
            return list(abc) if abc is not None else None
        own = full(iso)
        if own is not None:
            return own, "of the observed constants"
        for other in self.isotopologues:
            abc = full(other)
            if abc is not None:
                return abc, f"of {other.get('name', 'iso')}'s observed constants"
        return None, ""

    def _cd_rows_active(self) -> bool:
        return bool(self.cd_weight > 0.0 and self.fit_cd_constants
                    and self._hess_bohr_for_cd is not None)

    def _cd_rows(self, iso: dict, coords):
        """One isotopologue's distortion rows as stacked weights them:
        ``(keys, observed, predicted, sigma)``, or None without any."""
        obs = iso.get("cd_observed") or {}
        if not obs:
            return None
        pred = self._predict_cd_for_iso(iso, coords)
        if pred is None:
            return None
        keys = self._cd_keys(iso, obs, pred)
        if not keys:
            return None
        pred_d = pred.as_dict()
        # The measurement sigma (cd_sigma, when given) and the model's error
        # (cd_model_sigma, fixed at construction) in quadrature: the residual
        # is observed minus a harmonic prediction good to about 40%. A given
        # sigma alone treated the model as exact: at 1% (a literature-like
        # precision) the rows pulled water's geometry 0.4-0.6 widths with
        # pulls up to 31 on DJK.
        #
        # The 0.01 MHz floor below sets the sigma wherever 40% of the
        # constant is smaller: of nine reference molecules' HF/6-31G harmonic
        # constants (T-32), 13 of 27 rows -- every DJ but water's, and five
        # DJK / DK -- at 1.4-8.7x the model error. Measured with synthetic
        # data on three of them (T-36, after the frame fix), removing it moved
        # bonds at most 0.08 mA except formyl fluoride at 0.7x (2.9 mA, 1.1 mA
        # further from the reference) -- so it is kept, and the README says so.
        meas = iso.get("cd_sigma") or {}
        model = iso.get("cd_model_sigma") or self._default_cd_sigma(obs)
        sigma = np.array(
            [max(float(np.hypot(float(meas.get(k, 0.0)), float(model[k]))), 0.01)
             for k in keys], dtype=float)
        return (keys, np.array([float(obs[k]) for k in keys], dtype=float),
                np.array([float(pred_d[k]) for k in keys], dtype=float), sigma)

    def _cd_keys(self, iso: dict, obs: dict, pred) -> list:
        """The observed keys the rows fit: DJ, DJK, DK where observed; for a
        linear molecule (a prediction in the "linear" branch) DJ alone, which
        is its D -- DJK and DK do not exist, and a stated value of either is
        dropped with a note."""
        keys = [k for k in CD_FIT_KEYS if k in obs]
        if pred is not None and getattr(pred, "reduction", None) == "linear":
            dropped = [k for k in keys if k != "DJ"]
            if dropped:
                note = (f"  [cd-warning] {iso.get('name', 'iso')}: a linear molecule has one "
                        f"quartic constant, D (give it as DJ); {', '.join(dropped)} "
                        f"not fitted.")
                if note not in _CD_PRINTED:
                    _CD_PRINTED.add(note)
                    print(note)
            keys = [k for k in keys if k == "DJ"]
        return keys

    def _default_cd_sigma(self, obs: dict) -> dict:
        """The model part of the distortion rows' sigma: the harmonic model's
        accuracy (_CD_REDUCTION_ACCURACY, 40%, or the configured fraction if
        larger) times the OBSERVED constant. It was the same fraction of the
        PREDICTED constant, pred.sigma, which moves with the geometry while
        its derivative is not in J: the merit the fit stops on and the
        gradient its certificate reads then have different stationary points
        (water, cd_weight 1e4, 20% offset: the base fit stopped 4.2 widths
        from its own optimum, with no warning)."""
        frac = max(float(self._cd_sigma_fraction), _CD_REDUCTION_ACCURACY)
        return {k: max(abs(float(v)) * frac, 0.01) for k, v in obs.items()}

    def cd_row_sigmas(self, coords) -> list[dict]:
        """Per isotopologue, the noise each distortion row's weight implies:
        {name: sigma / sqrt(cd_weight)} for the rows stacked builds at
        ``coords``, {} for an isotopologue without any (all {} when the rows
        are off). What a draw of the observed distortion constants needs to
        match the precision the reported covariance gives them."""
        out = []
        active = self._cd_rows_active()
        for iso in self.isotopologues:
            rows = self._cd_rows(iso, coords) if active else None
            if rows is None:
                out.append({})
                continue
            keys, _obs, _pred, sigma = rows
            out.append({k: float(sg) / np.sqrt(self.cd_weight) for k, sg in zip(keys, sigma)})
        return out

    def cd_residuals_mhz(self, coords) -> tuple[np.ndarray, np.ndarray, list[str]]:
        """
        CD residual vector and per-term labels for isotopologues with observations.

        Returns (residuals, sigmas, labels): observed minus predicted, in MHz,
        and the sigma each row is weighted with -- the rows stacked builds,
        from the same helper, so a reader of this cannot pick up another sign
        or floor. Empty arrays if CD fitting is inactive.
        """
        coords = np.asarray(coords, dtype=float)
        if not self._cd_rows_active():
            return np.array([]), np.array([]), []
        r_list: list[float] = []
        s_list: list[float] = []
        labels: list[str] = []
        for iso in self.isotopologues:
            rows = self._cd_rows(iso, coords)
            if rows is None:
                continue
            keys, obs_v, pred_v, sigma = rows
            r_list.extend((obs_v - pred_v).tolist())
            s_list.extend(sigma.tolist())
            labels.extend(f"{iso.get('name', 'iso')}:{k}" for k in keys)
        return np.asarray(r_list, dtype=float), np.asarray(s_list, dtype=float), labels

    def _cd_jacobian(self, coords, iso: dict) -> np.ndarray:
        """(n_cd_terms × 3N) Jacobian of predicted CD constants w.r.t. coordinates (FD)."""
        if self._hess_bohr_for_cd is None:
            return np.zeros((0, 3 * len(coords)))
        masses = np.asarray(iso["masses"], dtype=float)
        obs = iso.get("cd_observed") or {}
        keys = [k for k in CD_FIT_KEYS if k in obs]
        if keys:
            keys = self._cd_keys(iso, obs, self._predict_cd_for_iso(iso, coords))
        if not keys:
            return np.zeros((0, 3 * len(coords)))
        cache_key = (
            iso["name"],
            tuple(np.round(coords.ravel(), 8)),
            tuple(np.round(masses, 8)),
            tuple(keys),
        )
        if cache_key in self._cd_jacobian_cache:
            return self._cd_jacobian_cache[cache_key]

        n = len(coords)
        flat = coords.ravel()
        eps = max(self.delta, 1e-4)
        base = self._predict_cd_for_iso(iso, coords)
        if base is None:
            J = np.zeros((len(keys), 3 * n))
            self._cd_jacobian_cache[cache_key] = J
            return J
        name_to_idx = {k: i for i, k in enumerate(CD_NAMES)}
        row_idx = [name_to_idx[k] for k in keys]
        J = np.zeros((len(keys), 3 * n))
        for p in range(3 * n):
            step = eps * max(abs(flat[p]), 1.0)
            fwd = flat.copy()
            bwd = flat.copy()
            fwd[p] += step
            bwd[p] -= step
            pf = self._predict_cd_for_iso(iso, fwd.reshape(n, 3))
            pb = self._predict_cd_for_iso(iso, bwd.reshape(n, 3))
            if pf is None or pb is None:
                continue
            J[:, p] = (pf.vector()[row_idx] - pb.vector()[row_idx]) / (2.0 * step)
        self._cd_jacobian_cache[cache_key] = J
        return J

    def _be_target(self, iso):
        """Return the Be target vector aligned with iso's component_indices.

        Uses ``delta_total_constants`` when present and finite for an entry,
        falling back to the legacy ``0.5 * alpha`` formula otherwise.
        """
        obs = np.asarray(iso["obs_constants"], dtype=float)
        alpha = np.asarray(iso.get("alpha_constants", np.zeros_like(obs)), dtype=float)
        dt = iso.get("delta_total_constants")
        if dt is None:
            return obs + 0.5 * alpha
        dt_arr = np.asarray(dt, dtype=float).ravel()
        out = obs + 0.5 * alpha
        n = min(out.size, dt_arr.size)
        for i in range(n):
            if np.isfinite(dt_arr[i]):
                out[i] = obs[i] + dt_arr[i]
        return out


    def _correction_sigma(self, iso, n):
        """Return length-``n`` correction sigma aligned with the iso's components."""
        out = np.zeros(int(n), dtype=float)
        rc = iso.get("rovib_correction")
        idx = np.asarray(iso.get("component_indices", list(range(int(n)))), dtype=int)
        if isinstance(rc, RovibCorrection):
            sd = rc.sigma_delta_vector()
            for k in range(int(n)):
                c = int(idx[k]) if k < len(idx) else -1
                if 0 <= c < 3 and np.isfinite(sd[c]):
                    out[k] = float(sd[c])
            return out
        sc = iso.get("sigma_correction_constants")
        if sc is not None:
            sc_arr = np.asarray(sc, dtype=float).ravel()
            for k in range(int(n)):
                if k < sc_arr.size and np.isfinite(sc_arr[k]):
                    out[k] = max(float(sc_arr[k]), 0.0)
        return out

    def _correction_delta(self, iso, n):
        """Length-``n`` vibrational correction applied to each of the iso's
        rows (MHz), NaN (never inf) where none is known. Per row, the first
        finite of: the one apply_corrections_to_isotopologues recorded
        (vibrational_correction_mhz) -- what was applied, on a row whose
        observation it already corrected; then a RovibCorrection's
        delta_vib; then delta_vib_constants; then delta_total_constants.

        The record comes first: MolecularOptimizer attaches a RovibCorrection
        to every isotopologue, and on a row the apply step corrected its
        alpha is zeroed, so its delta_vib reads 0 for every isotopologue --
        which made "spread" "total" on every optimizer path (T-158 verify).
        """
        n = int(n)
        out = np.full(n, np.nan)
        idx = np.asarray(iso.get("component_indices", list(range(n))), dtype=int)

        def _fill(vals):
            vals = np.asarray(vals, dtype=float)
            take = ~np.isfinite(out) & np.isfinite(vals)
            out[take] = vals[take]

        def _keyed(key):
            v = iso.get(key)
            if v is None:
                return None
            v = np.asarray(v, dtype=float).ravel()
            return v if v.size == n else None

        rec = _keyed("vibrational_correction_mhz")
        if rec is not None:
            _fill(rec)
        rc = iso.get("rovib_correction")
        if isinstance(rc, RovibCorrection):
            dv = rc.delta_vib_vector()
            per_row = np.full(n, np.nan)
            for k in range(min(n, idx.size)):
                if 0 <= int(idx[k]) < 3:
                    per_row[k] = float(dv[int(idx[k])])
            _fill(per_row)
        for key in ("delta_vib_constants", "delta_total_constants"):
            v = _keyed(key)
            if v is not None:
                _fill(v)
        return out

    #: correlated_floor "spread": the non-shared part of a correction's error
    #: is taken as at least this times the spread (population sd) across
    #: isotopologues of the corrections applied to a constant type. 1 is
    #: fixed a priori -- the harmonic isotope dependence known to no better
    #: than its own size -- not fitted: over 78 molecule x level x component
    #: groups the realised spread of the correction error ran 0.19 of it at
    #: the median, 1.15 at the 95th percentile (T-157).
    _SPREAD_FACTOR = 1.0

    def _effective_sigma(self, sigma, iso=None, model_error=True):
        """
        Apply optional sigma floor/cap and maximum weighting.

        When ``iso`` is provided and contains correction-uncertainty data, the
        observation sigma is first combined in quadrature with the correction
        sigma so downstream weights reflect the full uncertainty budget on Be.

        ``model_error=False`` leaves out the two model-error channels -- the
        correction sigma and the systematic floor -- and keeps the weighting
        policy (relative and absolute floors, cap, maximum weight). That is
        the measurement part of the weighting sigma, which the systematic
        propagation needs so that model error already inside the weights is
        not added a second time (MolecularOptimizer._systematic_covariance).
        """
        sigma_eff = np.asarray(sigma, dtype=float).copy()
        if iso is not None and model_error:
            sigma_corr = self._correction_sigma(iso, sigma_eff.size)
            if np.any(sigma_corr > 0.0):
                sigma_eff = np.sqrt(np.maximum(sigma_eff, 0.0) ** 2 + sigma_corr ** 2)
        sigma_eff = np.maximum(sigma_eff, 1e-12)
        # Relative floor: no stated uncertainty can claim the model is better
        # than the model is. These constants are fitted with a rigid rotor and
        # no centrifugal-distortion term, so the residual model error is a
        # fraction of each constant, not an absolute number of MHz. Measured
        # against published structures it runs from 0.06% (fluoroacetylene) to
        # 2.4% (water), so a floor of a tenth of a percent is conservative and
        # does not bite on honestly-quoted data.
        #
        # Without it, a sigma quoted far below the model error hands the data
        # block a weight the physics cannot support: at 0.2 MHz on water's
        # 435 GHz B constant the observation claims 5e-7 relative precision, the
        # data term then outweighs the quantum prior by seven orders of
        # magnitude, and the fit follows the data into directions -- such as a
        # soft bending angle -- where it has no business leading.
        # THE MEASURED MODEL ERROR AS THE FLOOR, WHEN ASKED FOR.
        #
        # `sigma_floor_rel` below is a flat fraction of each constant, the same
        # for every species -- a crude stand-in for the model error, and the
        # note beside it says so: the real figure runs from 0.06% to 2.4%
        # across the reference set. `sigma_systematic_constants` is that figure
        # measured per species and per component, so where it exists it is the
        # better floor.
        #
        # A floor rather than a quadrature sum, deliberately. The two are
        # numerically the same here, since the model gap exceeds the quoted
        # precision by around 1e5 -- but adding in quadrature would assert
        # that the model error is INDEPENDENT noise per constant, and it is
        # not: the B0-versus-Be gap of one constant type (A, B or C) moves
        # every isotopologue together, measured correlation 0.94-1.00 on
        # water, ozone, formyl fluoride and vinyl fluoride. (It is NOT coherent
        # across a species' A, B and C: water's gap is -1.8%, +0.4%, +2.6%.)
        # A floor claims only that the data cannot be better than the model,
        # which is all a diagonal weight can say; the correlation is carried
        # by the reported covariance (MolecularOptimizer._systematic_covariance),
        # which removes this floor from the measurement part so the error is
        # counted once.
        #
        # Skipped when a vibrational correction is in play: that correction
        # supersedes the gap, its residual uncertainty is already in
        # sigma_corr above, and flooring at the uncorrected gap as well would
        # count the same error twice.
        if (self.systematic_in_weighting and iso is not None and model_error
                and not np.any(self._correction_sigma(iso, sigma_eff.size) > 0.0)):
            sys_sig = iso.get("sigma_systematic_constants")
            if sys_sig is not None:
                sys_sig = np.asarray(sys_sig, dtype=float).ravel()
                if sys_sig.size == sigma_eff.size:
                    sigma_eff = np.maximum(sigma_eff, np.abs(sys_sig))

        if self.sigma_floor_rel > 0.0 and iso is not None:
            obs = np.asarray(iso.get("obs_constants", []), dtype=float)
            if obs.size == sigma_eff.size:
                sigma_eff = np.maximum(sigma_eff,
                                       self.sigma_floor_rel * np.abs(obs))
        if self.sigma_floor_mhz > 0.0:
            sigma_eff = np.maximum(sigma_eff, self.sigma_floor_mhz)
        if self.sigma_cap_mhz is not None:
            sigma_eff = np.minimum(sigma_eff, self.sigma_cap_mhz)
        if self.max_weight is not None:
            sigma_eff = np.maximum(sigma_eff, 1.0 / self.max_weight)
        return sigma_eff

    def set_adaptive_controls(self, sigma_floor_mhz=None, max_weight=None, torsion_a_weight=None):
        """
        Update runtime weighting controls from external adaptive policy.
        """
        if sigma_floor_mhz is not None:
            self.sigma_floor_mhz = max(float(sigma_floor_mhz), 0.0)
            if self.sigma_cap_mhz is not None:
                self.sigma_cap_mhz = max(self.sigma_cap_mhz, self.sigma_floor_mhz)
        if max_weight is not None:
            self.max_weight = max(float(max_weight), 1e-12)
        if torsion_a_weight is not None:
            self.torsion_a_weight = max(float(torsion_a_weight), 1e-12)

    def _component_weights(self, iso):
        idx = np.asarray(iso["component_indices"], dtype=int)
        w = np.ones(len(idx), dtype=float)
        for i, comp in enumerate(idx):
            if int(comp) in self.component_weight_map:
                w[i] *= float(self.component_weight_map[int(comp)])
        if self.torsion_aware_weighting and iso.get("torsion_sensitive", False):
            for i, comp in enumerate(idx):
                if int(comp) == 0:
                    w[i] *= self.torsion_a_weight
        return np.maximum(w, 1e-12)

    def rotational_constants(self, coords, masses):
        """Computed (A, B, C) in MHz for given geometry and masses."""
        return _rotational_constants(np.asarray(coords), np.asarray(masses))

    def fit_mass_dependent_correction(self, coords, frac_sigma=0.01):
        """Fit Watson's mass-dependent offset and install it as the B0 -> Be target.

        The gap between the measured B_0 and the equilibrium B_e is the largest
        systematic in any of these fits. Computing it needs a cubic force field,
        which at affordable levels of theory was measured to hurt more than it
        helped. Watson's alternative is to fit it: the rovibrational contribution
        to a moment of inertia is well described by

            I_obs = I_m + c_x sqrt(I_m)

        with three coefficients shared across every isotopologue.

        Fitting them *here* rather than as extra optimiser parameters is exact,
        not an approximation: the model is linear in c, so for any structure the
        best c follows in closed form, and substituting it back gives the same
        answer as optimising over structure and c jointly. This is variable
        projection. It also means the parameter vector, the trust radius, the
        symmetry projector and the SVD step are all untouched.

        The reason to do it inside the hybrid at all is that spectroscopy alone
        usually cannot afford these three parameters. A trifluorinated molecule
        has three heavy atoms that can never be isotopically substituted, and a
        standalone r_m fit on one comes out short by exactly three -- the c's.
        With the quantum surface holding the structure, the data are free to
        determine them.

        Parameters
        ----------
        coords : (N, 3)
            Current geometry, whose moments define I_m.
        frac_sigma : float
            Weak prior on the size of the correction, as a fraction of the
            moment. Without it a single isotopologue would let three
            coefficients absorb all three residuals exactly, driving the
            spectral term to zero and silently handing the fit to theory.

        Returns
        -------
        c : (3,) array in amu^(1/2) Angstrom, indexed by principal axis.
        """
        coords = np.asarray(coords, dtype=float)
        num = np.zeros(3)
        den = np.zeros(3)
        typ_sum = np.zeros(3)
        typ_n = np.zeros(3)
        rows = []
        for iso in self.isotopologues:
            masses = np.asarray(iso["masses"], dtype=float)
            i_m = _principal_moments(coords, masses)
            obs = np.asarray(iso["obs_constants"], dtype=float)
            sig = np.asarray(iso["sigma_constants"], dtype=float)
            idx = np.asarray(iso["component_indices"], dtype=int)
            for k, comp in enumerate(idx):
                comp = int(comp)
                if not (0 <= comp < 3) or obs[k] <= 0 or not np.isfinite(obs[k]):
                    continue
                if i_m[comp] <= 0 or not np.isfinite(i_m[comp]):
                    continue
                i_obs = _INERTIA_TO_MHZ / obs[k]
                # A fractional error on the constant is the same fractional
                # error on the moment, since I = k / B.
                s_i = abs(i_obs) * (sig[k] / obs[k]) if sig[k] > 0 else abs(i_obs) * 1e-4
                w = 1.0 / (s_i * s_i)
                root = np.sqrt(i_m[comp])
                num[comp] += w * root * (i_obs - i_m[comp])
                den[comp] += w * i_m[comp]
                typ_sum[comp] += i_m[comp]
                typ_n[comp] += 1
            rows.append((iso, i_m, idx))

        c = np.zeros(3)
        for comp in range(3):
            if typ_n[comp] == 0 or den[comp] <= 0:
                continue
            i_typ = typ_sum[comp] / typ_n[comp]
            # Prior expressed on the correction as a fraction of the moment:
            # c*sqrt(I) ~ frac_sigma * I, so sigma_c = frac_sigma * sqrt(I).
            sigma_c = frac_sigma * np.sqrt(max(i_typ, 1e-12))
            ridge = 1.0 / (sigma_c * sigma_c) if sigma_c > 0 else 0.0
            c[comp] = num[comp] / (den[comp] + ridge)

        # Install as delta_total_constants: the target constant is the one the
        # corrected moment implies, so the optimiser keeps comparing rigid
        # predictions against a target that already carries the offset.
        for iso, i_m, idx in rows:
            obs = np.asarray(iso["obs_constants"], dtype=float)
            delta = np.zeros(obs.size)
            for k, comp in enumerate(idx):
                comp = int(comp)
                if not (0 <= comp < 3) or obs[k] <= 0 or i_m[comp] <= 0:
                    continue
                i_obs = _INERTIA_TO_MHZ / obs[k]
                i_target = i_obs - c[comp] * np.sqrt(i_m[comp])
                if i_target > 0:
                    delta[k] = _INERTIA_TO_MHZ / i_target - obs[k]
            iso["delta_total_constants"] = delta
        return c

    def jacobian(self, coords, masses, component_indices=None):
        """
        (3 × 3N) Jacobian ∂(A,B,C)/∂(x₁,y₁,z₁,…,xₙ,yₙ,zₙ).
        Uses an analytic inertia derivative by default; finite differences when
        ``analytic_jacobian`` is False or when principal moments are nearly degenerate.
        Units: MHz / Å.
        """
        coords = np.asarray(coords, dtype=float)
        masses = np.asarray(masses, dtype=float)
        if self.analytic_jacobian:
            J_full = _jacobian_full_analytic(
                coords, masses, self.delta, self.jacobian_degeneracy_tol
            )
        else:
            J_full = _jacobian_full(coords, masses, self.delta)
        if component_indices is None:
            return J_full
        return J_full[np.asarray(component_indices, dtype=int)]

    def residuals(self, coords, masses, obs_constants, alpha_constants=None, component_indices=None, delta_total_constants=None):
        """
        Δ(A,B,C) = target equilibrium constants − calculated constants in MHz.
        If ``delta_total_constants`` are supplied, applies Be ≈ B0 + δ_total.
        Otherwise, if alpha_constants are supplied, applies Be ≈ B0 + 0.5 * alpha.
        """
        if alpha_constants is None:
            alpha_constants = np.zeros(len(obs_constants))
        if delta_total_constants is not None:
            dt = np.asarray(delta_total_constants, dtype=float)
            be_target = np.asarray(obs_constants, dtype=float).copy()
            n = min(be_target.size, dt.size)
            be_fallback = np.asarray(obs_constants, dtype=float) + 0.5 * np.asarray(alpha_constants, dtype=float)
            for i in range(be_target.size):
                if i < n and np.isfinite(dt[i]):
                    be_target[i] = float(obs_constants[i] + dt[i])
                else:
                    be_target[i] = float(be_fallback[i])
        else:
            be_target = obs_constants + 0.5 * np.asarray(alpha_constants, dtype=float)
        calc = _rotational_constants(np.asarray(coords), np.asarray(masses))
        if component_indices is not None:
            calc = calc[np.asarray(component_indices, dtype=int)]
        return be_target - calc

    def scale_sigma(self, factor: float) -> None:
        """Multiply every observation sigma by ``factor``.

        Used for chi-square rescaling: when a converged fit cannot reach a
        reduced chi-square near one, the stated uncertainties were optimistic,
        and the honest response is to widen them rather than to keep chasing
        residuals the model cannot represent.

        Scaling down is floored at the model-error part each sigma carries,
        sqrt(sigma^2 - sigma_measurement^2), where a separate
        sigma_measurement_constants says how much that is. A common-mode model offset -- the
        B0-versus-Be gap that dominates here -- produces no
        isotopologue-to-isotopologue scatter, so a small chi-square is
        structurally incapable of proving the systematic part of sigma too
        large; rescaling below that floor calibrates away an error the
        residuals cannot see. Measured consequence before this guard:
        ethylene oxide's ring bonds rescaled to sigma 1.7 mA against a +12 mA
        error (z = +4.6) on a chi2/nu of 0.05.

        Where sigma_constants is measurement only there is no systematic
        inside it to protect, and flooring it at the systematic folded the
        model error into the weights: a 0.2 MHz water constant "tightened" to
        2.4% of 835 GHz. No floor applies there.

        The measurement part follows the scaled total: chi-square sees the
        scatter that is not shared, so the rescaling is attributed to it.

        Under correlated weighting (whitening_active), on the rows a
        correction was applied to, the factor goes to the measurement part
        itself (sigma_meas -> f sigma_meas), and a widening also widens the
        correction's sigma: a Birge scale of the weighting covariance. Moving
        the whole row's change into the measurement part, as above, leaves
        the shared correction error where it was, and the differences between
        isotopologues -- most of that chi-square -- change by about
        (f^2 - rho)/(1 - rho) instead of f^2: chi2/nu 7.1 went to 0.06 in one
        pass, widths x6.5-7.2 (T-153 verify); a tightening collapsed the
        measurement part to nothing wherever the correction dominates. A
        tightening never lowers a correction's sigma. With correlated_floor
        "total" a widening scales each corrected row's whole weighting sigma,
        floor included, so the covariance scales by f^2 exactly; under
        "spread" the independent part, written back as the measurement part,
        carries the spread's share too, so the same holds.
        """
        f = float(factor)
        if not np.isfinite(f) or f <= 0.0:
            raise ValueError(f"sigma scale factor must be positive and finite, got {factor!r}")
        parts = self.constant_error_parts() if self.whitening_active() else None
        row = 0
        for iso in self.isotopologues:
            sig = np.abs(np.asarray(iso["sigma_constants"], dtype=float))
            scaled = sig * f
            corrected = np.zeros(scaled.size, dtype=bool)
            if parts is not None:
                k = int(np.asarray(iso["component_indices"]).size)
                if k == scaled.size:
                    corrected = parts["s_corr"][row:row + k] > 0.0
                row += k
            meas = iso.get("sigma_measurement_constants")
            if meas is not None and np.asarray(meas).size == scaled.size:
                meas = np.abs(np.asarray(meas, dtype=float).ravel())
                # Per row: a corrected row carries its correction's error, an
                # untouched one in the same species may carry none.
                inside = np.sqrt(np.maximum((sig - meas) * (sig + meas), 0.0))
                if f < 1.0:
                    scaled = np.maximum(scaled, inside)
                iso["sigma_measurement_constants"] = np.where(
                    corrected, meas * f,
                    np.sqrt(np.maximum((scaled - inside) * (scaled + inside), 0.0)))
                scaled = np.where(corrected, np.hypot(meas * f, inside * max(f, 1.0)), scaled)
            if corrected.any() and f > 1.0 and self.correlated_floor in ("total", "spread"):
                # With the floor on the total, a widening has to carry the
                # floor's share too. Scaling the stated measurement part
                # leaves a row the floor binds at the floor, while the
                # correction's sigma -- the shared part -- grows by f, so its
                # independent part sig_eff^2 - s^2 SHRANK: a widening that
                # tightened the isotopologue differences. The row's sigma
                # goes to f times what sig_eff holds besides the correction
                # sigma _effective_sigma adds itself, so sig_eff -> f sig_eff
                # and, with s -> f s below, the covariance -> f^2 times itself.
                k = scaled.size
                sl = slice(row - k, row)
                c_in = np.asarray(self._correction_sigma(iso, k), dtype=float)
                se = parts["sig_eff"][sl]
                scaled = np.where(
                    corrected, f * np.sqrt(np.maximum((se - c_in) * (se + c_in), 0.0)), scaled)
                if meas is not None and np.asarray(meas).size == k:
                    iso["sigma_measurement_constants"] = np.where(
                        corrected, f * parts["sig_meas"][sl],
                        iso["sigma_measurement_constants"])
                if self.correlated_floor == "spread":
                    iso["correction_spread_scale"] = f * float(iso.get("correction_spread_scale", 1.0))
            if corrected.any() and f > 1.0:
                self._widen_correction_sigma(iso, corrected, f)
            iso["sigma_constants"] = scaled

    def _widen_correction_sigma(self, iso, rows, f):
        """Multiply the correction sigma on ``rows`` by ``f``, from wherever
        constant_error_parts reads it: the RovibCorrection's, else
        sigma_correction_constants, else (a marked row) sigma_systematic_constants."""
        n = rows.size
        corr = np.asarray(self._correction_sigma(iso, n), dtype=float)
        idx = np.asarray(iso.get("component_indices", list(range(n))), dtype=int)
        rc = iso.get("rovib_correction")
        if isinstance(rc, RovibCorrection):
            sd = rc.sigma_delta_vector()
            upd = {}
            for k in np.flatnonzero(rows & (corr > 0.0)):
                c = int(idx[k])
                upd[f"sigma_delta_{'ABC'[c]}"] = float(sd[c]) * f
            if upd:
                iso["rovib_correction"] = dataclasses.replace(rc, **upd)
        elif np.any(rows & (corr > 0.0)):
            sc = np.asarray(iso["sigma_correction_constants"], dtype=float).ravel().copy()
            sc[rows & (corr > 0.0)] *= f
            iso["sigma_correction_constants"] = sc
        marked = rows & (corr <= 0.0)
        if np.any(marked):
            sys_sig = np.asarray(iso["sigma_systematic_constants"], dtype=float).ravel().copy()
            sys_sig[marked] *= f
            iso["sigma_systematic_constants"] = sys_sig

    def _robust_weight(self, scaled_residual):
        """
        Return diagonal robust reweighting for scaled residuals.
        """
        a = np.abs(scaled_residual)
        if self.robust_loss == "none":
            return np.ones_like(scaled_residual)
        if self.robust_loss == "huber":
            c = self.robust_param
            return np.where(a <= c, 1.0, c / np.maximum(a, 1e-12))
        if self.robust_loss == "cauchy":
            c = self.robust_param
            return 1.0 / (1.0 + (a / c) ** 2)
        raise ValueError(f"Unknown robust_loss='{self.robust_loss}'. Use none|huber|cauchy.")

    def rows_with_two_correction_sigmas(self):
        """{isotopologue name: [component labels]} for rows that carry two
        correction sigmas. The first comes from a correction this run applied
        (apply_corrections_to_isotopologues marked the row in
        vibrational_correction_rows, folded the sigma into sigma_constants and
        wrote it to sigma_systematic_constants). The second is a correction
        sigma not yet folded in: sigma_correction_constants, or a
        RovibCorrection's. On such a row _effective_sigma adds the second
        sigma on top of the first, and constant_error_parts takes the second
        as the row's correction sigma, so the applied correction's sigma lands
        in the independent part. It reads as a misconfiguration (B10 (b));
        the engine reports it and changes nothing. Empty when there are none.
        """
        out = {}
        for iso in self.isotopologues:
            idx = np.asarray(iso["component_indices"], dtype=int)
            marked = iso.get("vibrational_correction_rows")
            if marked is None or len(marked) != idx.size:
                continue
            both = (np.asarray(marked, dtype=bool)
                    & (np.asarray(self._correction_sigma(iso, idx.size), dtype=float) > 0.0))
            if both.any():
                out[str(iso.get("name", "iso"))] = [
                    "ABC"[int(c)] if 0 <= int(c) < 3 else str(int(c)) for c in idx[both]]
        return out

    def constant_error_parts(self):
        """Per stacked constant (isotopologue, then component_indices): the
        pieces of the constants' error model, from which both the fit's
        weights (stacked) and the reported covariance
        (MolecularOptimizer._constant_error_rows) are built.

        ``sig_eff`` the weighting sigma (_effective_sigma); ``sig_meas`` its
        measurement part (no model-error channels, the floors kept; under
        correlated weighting with correlated_floor "total", on a corrected
        row, what sig_eff leaves over s_corr, never below the stated
        measurement sigma, and under "spread" at least the corrections'
        spread across isotopologues for that constant type; only where the
        weights can be correlated -- robust or component weights keep the
        old parts);
        ``s_corr`` the sigma of the vibrational correction applied to the row
        (0 where none with a stated sigma was): the correction sigma not yet
        folded in (sigma_correction_constants, a RovibCorrection's), or, on a
        row apply_corrections_to_isotopologues marked
        (vibrational_correction_rows), the systematic sigma it wrote there;
        ``s_model`` the model-error
        sigma -- s_corr where there is one (the gap it stood for is gone),
        else sigma_systematic_constants, else 0; ``comp`` and ``iso`` each
        row's component and isotopologue index. None without constants.
        """
        sig_rows, meas_rows, corr_rows, model_rows, comp_rows, iso_rows = [], [], [], [], [], []
        delta_rows, spread_scale_rows = [], []
        floor_on_total = (self.correlated_floor in ("total", "spread")
                          and self._correlated_weighting_applies())
        for i_iso, iso in enumerate(self.isotopologues):
            idx = np.asarray(iso["component_indices"], dtype=int)
            n = idx.size

            def _row_vec(key, _iso=iso, _n=n):
                v = _iso.get(key)
                if v is None:
                    return None
                v = np.asarray(v, dtype=float).ravel()
                return v if v.size == _n else None

            sig_eff = np.asarray(self._effective_sigma(iso["sigma_constants"], iso=iso),
                                 dtype=float).ravel()
            meas_raw = _row_vec("sigma_measurement_constants")
            if meas_raw is None:
                meas_raw = np.asarray(iso["sigma_constants"], dtype=float).ravel()
            sig_meas = np.asarray(self._effective_sigma(meas_raw, iso=iso, model_error=False),
                                  dtype=float).ravel()
            sys_sig = _row_vec("sigma_systematic_constants")
            s_model = np.zeros(n) if sys_sig is None else np.abs(sys_sig)
            # A row a vibrational correction with a stated sigma was applied
            # to: the gap is gone, and what is left of the model error is the
            # correction's sigma. A correction of unstated quality does not
            # retire the gap -- the same rule the weighting's floor follows.
            corr = np.asarray(self._correction_sigma(iso, n), dtype=float)
            s_corr = np.where(corr > 0.0, corr, 0.0)
            vib_rows = iso.get("vibrational_correction_rows")
            if vib_rows is not None and sys_sig is not None and len(vib_rows) == n:
                s_corr = np.where(np.asarray(vib_rows, dtype=bool) & (s_corr == 0.0),
                                  np.abs(sys_sig), s_corr)
            if floor_on_total:
                # THE FLOOR BOUNDS THE TOTAL, AS IT DOES ON EVERY OTHER ROW.
                # sig_eff floors the whole sigma, correction included; the
                # measurement part floored on its own and the correction's
                # sigma added on top (D-292) charge the 0.1% relative floor
                # a second time, as noise independent per constant -- the
                # quadrature sum _effective_sigma's floor exists to avoid.
                # Here the independent part is what the total leaves over the
                # correction's, sig_eff^2 - s^2, so the weights' diagonal is
                # sig_eff^2 and the isotopologue differences are weighed at
                # sig_eff^2 - rho s^2 rather than sig_meas^2 + (1 - rho) s^2
                # (pyrimidine A: 0.7 against 5.7 MHz). Never below the stated
                # measurement sigma: a row whose sigma_constants came out
                # below hypot(measurement, s) upstream, or a cap under s,
                # would otherwise lose its measurement error altogether --
                # and with rho = 1 or a singular Q the covariance with it.
                left = np.sqrt(np.maximum((sig_eff - s_corr) * (sig_eff + s_corr), 0.0))
                sig_meas = np.where(s_corr > 0.0,
                                    np.maximum(left, np.maximum(np.abs(meas_raw), 1e-12)),
                                    sig_meas)
            sig_rows.append(sig_eff)
            meas_rows.append(sig_meas)
            delta_rows.append(self._correction_delta(iso, n))
            spread_scale_rows.append(np.full(n, float(iso.get("correction_spread_scale", 1.0))))
            corr_rows.append(s_corr)
            model_rows.append(np.where(corr > 0.0, corr, s_model))
            comp_rows.append(idx)
            iso_rows.append(np.full(n, i_iso))
        if not sig_rows:
            return None
        sig_meas = np.concatenate(meas_rows)
        s_corr = np.concatenate(corr_rows)
        comp = np.concatenate(comp_rows)
        if floor_on_total and self.correlated_floor == "spread":
            # THE NON-SHARED PART OF THE CORRECTION'S ERROR, SIZED FROM THE
            # CORRECTIONS. rho 0.99 leaves a correction's error 10% unshared
            # between isotopologues, and "total" adds nothing independent
            # where the correction's sigma fills the floor -- 4.8x too little
            # on ozone and water, where the harmonic isotope dependence is
            # off by more than its share (T-156, T-157). The spread across
            # isotopologues of the corrections applied to a constant type
            # tracks that error (log-log correlation 0.90 over 78 groups), so
            # a corrected row's independent part is at least
            # _SPREAD_FACTOR times it, per component; "total" where that is
            # less. Nothing changes where one isotopologue carries the type.
            # A chi-square widening scales it with the rest of the row
            # (correction_spread_scale, scale_sigma).
            delta = np.concatenate(delta_rows)
            scale = np.concatenate(spread_scale_rows)
            for c in np.unique(comp):
                on = (comp == c) & (s_corr > 0.0)
                known = on & np.isfinite(delta)
                if np.count_nonzero(known) < 2:
                    continue
                spread = self._SPREAD_FACTOR * float(np.std(delta[known])) * scale
                sig_meas = np.where(on, np.maximum(sig_meas, spread), sig_meas)
        return {"sig_eff": np.concatenate(sig_rows), "sig_meas": sig_meas,
                "s_corr": s_corr, "s_model": np.concatenate(model_rows),
                "comp": comp, "iso": np.concatenate(iso_rows)}

    def error_correlation(self, comp, iso):
        """R_ab = Q[comp_a, comp_b] * (1 if the same isotopologue else rho),
        from correlated_weighting's (rho, Q)."""
        rho, Q = self.correlated_weighting
        Q = np.eye(3) if Q is None else np.asarray(Q, dtype=float)
        comp = np.asarray(comp, dtype=int)
        iso = np.asarray(iso, dtype=int)
        return Q[np.ix_(comp, comp)] * np.where(iso[:, None] == iso[None, :], 1.0, float(rho))

    def _correlated_weighting_applies(self):
        """Whether correlated_weighting can set the weights: it is on, and no
        robust loss or component weight asks for per-row factors (which are
        not a covariance). weighting_covariance then needs a corrected row."""
        if self.correlated_weighting is None or self.robust_loss != "none":
            return False
        return not any(np.any(self._component_weights(iso) != 1.0) for iso in self.isotopologues)

    def weighting_covariance(self):
        """The covariance the rotational rows are weighted with (MHz^2), and
        the parts it was built from; None when they are weighted on their own
        (each divided by its effective sigma, as before).

        Correlated weighting (D-292, T-151's arm 2): on rows a vibrational
        correction with a stated sigma was applied to, the constants' error
        model the reported covariance propagates,

            Sigma_w = diag(sigma_meas^2) + S R S,  S = the correction sigma,

        so the correction's error, shared by a constant type across
        isotopologues (rho 0.99, one force field), constrains their common
        offset once rather than once per isotopologue, and their differences
        -- what the geometry is read from -- at the measurement's weight.
        With correlated_floor "total" (D-297; opt-in since D-299) sigma_meas
        is what the floored total leaves over S, so the diagonal is
        sigma_eff^2 (constant_error_parts): bond RMS 2.93 -> 1.25 mA on the
        same thirteen (T-155), but worse outside them (T-156: B3LYP/6-31G(d),
        nine molecules, 0.87 -> 1.22 mA, pooled z rms 0.46 -> 1.31).
        Rows without one keep sigma_eff^2 on the diagonal: their model error
        (the flat gap estimate) stays out of the weights, as it always has
        (widths only). Robust or component weights keep the independent
        weighting (their per-row factors are not a covariance). Through
        quantize run at HF/6-31G, the thirteen held out: bond RMS 3.19 ->
        2.92 mA (10 better, 3 worse), median bond width 7.2 -> 6.7 mA,
        pooled z rms 0.51 (T-151, T-153).
        """
        if not self._correlated_weighting_applies():
            return None
        parts = self.constant_error_parts()
        if parts is None or not np.any(parts["s_corr"] > 0.0):
            return None
        s = parts["s_corr"]
        Sig = (s[:, None] * self.error_correlation(parts["comp"], parts["iso"])) * s[None, :]
        Sig[np.diag_indices_from(Sig)] = np.where(s > 0.0, parts["sig_meas"] ** 2 + s ** 2,
                                                  parts["sig_eff"] ** 2)
        return 0.5 * (Sig + Sig.T), parts

    def _weighting_factor(self):
        """Lower Cholesky factor of weighting_covariance, cached by what it
        was built from; None when the rows are weighted on their own."""
        built = self.weighting_covariance()
        if built is None:
            return None
        Sig, _parts = built
        key = Sig.tobytes()
        cache = self._weighting_cache
        if cache is not None and cache[0] == key:
            return cache[1]
        L = np.linalg.cholesky(Sig)
        self._weighting_cache = (key, L)
        return L

    def whitening_active(self):
        """Whether stacked weights the rotational rows with a full covariance
        (weighting_covariance) rather than row by row."""
        return self.weighting_covariance() is not None

    def row_weight_matrix(self, coords):
        """W, taking a shift in the stacked constants (MHz) to the shift it
        makes in stacked's rotational rows: L^-1 under correlated weighting
        (Sigma_w = L L^T), else diag(row scale)."""
        L = self._weighting_factor()
        if L is not None:
            from scipy.linalg import solve_triangular  # pylint: disable=import-outside-toplevel
            return solve_triangular(L, np.eye(L.shape[0]), lower=True)
        _J, _r, scale = self.stacked(coords, want_jacobian=False, return_row_scale=True)
        return np.diag(np.asarray(scale, dtype=float))

    def stacked(self, coords, want_jacobian: bool = True, return_row_scale: bool = False):
        """
        Stacked (3k × 3N) Jacobian and (3k,) residual vector across all k isotopologues.
        The SVD of the Jacobian determines which structural parameters are experimentally
        constrained vs. assigned to the quantum null space.

        ``want_jacobian=False`` returns ``(None, residuals)`` and skips the
        Jacobian entirely. The Jacobian is analytic by default (an
        inertia-derivative assembly per isotopologue, with finite differences
        only near degenerate principal moments) and still costs many times
        the residuals, so a caller that only needs residuals pays for a
        matrix it discards by taking the default. One such caller is
        :meth:`MolecularOptimizer.gauss_newton_discrepancy`, which probes
        chi-squared curvature at displaced geometries.

        It is a flag rather than a second method because the weighting below
        -- effective sigma, component weights, robust weights, the
        centrifugal-distortion block -- is what must not be reimplemented
        anywhere. The residuals this returns are bit-identical to the ones
        the full call returns.

        ``return_row_scale=True`` appends a third value: the factor each
        rotational-constant row was multiplied by (component weight times the
        square root of the robust weight, over the effective sigma), one per
        stacked constant, so a caller propagating a shift in the constants
        uses the units J carries. Centrifugal-distortion rows follow the
        constants in J and r and are not included.

        Under correlated weighting (weighting_covariance) the rotational rows
        are instead (target - calculated) and its Jacobian whitened by the
        covariance's Cholesky factor, L^-1; the row scale returned is still
        the diagonal one, and row_weight_matrix gives the transform itself.
        """
        coords = np.asarray(coords, dtype=float)
        J_blocks, r_blocks, scale_blocks = [], [], []
        L_w = self._weighting_factor()
        raw_r, raw_J = [], []
        conf_coords = [coords]
        conf_weights = np.array([1.0], dtype=float)
        if self.conformer_mixture is not None:
            conf_coords = self.conformer_mixture.conformer_coords(coords)
            conf_weights = self.conformer_mixture.weights()
        for iso in self.isotopologues:
            j_mix = None
            calc_mix = None
            be_target = self._be_target(iso)
            idx = np.asarray(iso["component_indices"], dtype=int)
            for w, cxyz in zip(conf_weights, conf_coords):
                calc_c = _rotational_constants(np.asarray(cxyz), np.asarray(iso["masses"]))[idx]
                Jc = self.jacobian(cxyz, iso["masses"], idx) if want_jacobian else None
                if calc_mix is None:
                    calc_mix = w * calc_c
                    j_mix = None if Jc is None else w * Jc
                else:
                    calc_mix += w * calc_c
                    if Jc is not None:
                        j_mix += w * Jc
            r = be_target - calc_mix
            if L_w is not None:
                raw_r.append(r)
                if want_jacobian:
                    raw_J.append(j_mix)
            sigma = self._effective_sigma(iso["sigma_constants"], iso=iso)
            rw = r / sigma
            comp_w = self._component_weights(iso)
            rw = comp_w * rw
            robust_w = np.sqrt(self._robust_weight(rw))
            r_blocks.append(robust_w * rw)
            scale_blocks.append(robust_w * comp_w / sigma)
            if want_jacobian:
                Jw = comp_w[:, None] * (j_mix / sigma[:, None])
                J_blocks.append(robust_w[:, None] * Jw)

        if L_w is not None and raw_r:
            from scipy.linalg import solve_triangular  # pylint: disable=import-outside-toplevel
            r_blocks = [solve_triangular(L_w, np.concatenate(raw_r), lower=True)]
            if want_jacobian:
                J_blocks = [solve_triangular(L_w, np.vstack(raw_J), lower=True)]

        if self._cd_rows_active():
            w_cd = np.sqrt(self.cd_weight)
            for iso in self.isotopologues:
                rows = self._cd_rows(iso, coords)
                if rows is None:
                    continue
                _keys, obs_v, pred_v, sigma_cd = rows
                # Observed minus predicted, as the rotational rows are target
                # minus calculated: J below is d(predicted)/dx, so the step and
                # the posterior gradient (-J^T r) need this sign. It was
                # predicted minus observed, which turned -J^T r into the
                # gradient of -1/2 |r_cd|^2 (cosine -1.0000 against finite
                # differences): every fit with distortion rows was pushed away
                # from the observed constants, and its own convergence check
                # put it 4.7-22.9 widths from its optimum.
                rw_cd = w_cd * (obs_v - pred_v) / sigma_cd
                r_blocks.append(rw_cd)
                if want_jacobian:
                    J_cd = self._cd_jacobian(coords, iso)
                    J_blocks.append(w_cd * J_cd / sigma_cd[:, None])

        # Emptiness is decided on the residual blocks, since J_blocks is
        # deliberately empty whenever want_jacobian is False.
        if not r_blocks:
            n = len(np.asarray(coords, dtype=float)) * 3
            out = ((np.zeros((0, n)) if want_jacobian else None), np.array([]))
            return out + (np.array([]),) if return_row_scale else out
        r_all = np.concatenate(r_blocks)
        J_all = np.vstack(J_blocks) if want_jacobian else None
        if return_row_scale:
            return J_all, r_all, np.concatenate(scale_blocks)
        return J_all, r_all

    def stacked_unweighted(self, coords, want_jacobian: bool = True):
        """
        Return unweighted stacked Jacobian and residual vector in physical units.
        Jacobian units: MHz/Å, residual units: MHz.

        ``want_jacobian=False`` returns ``(None, residuals)`` without the
        Jacobian (analytic by default; finite differences only near
        degenerate moments): the posterior predictive check over 2000 formyl
        fluoride draws spent 3.3 s of its 3.4 on Jacobians it discarded.
        """
        coords = np.asarray(coords, dtype=float)
        J_blocks, r_blocks = [], []
        conf_coords = [coords]
        conf_weights = np.array([1.0], dtype=float)
        if self.conformer_mixture is not None:
            conf_coords = self.conformer_mixture.conformer_coords(coords)
            conf_weights = self.conformer_mixture.weights()
        for iso in self.isotopologues:
            idx = np.asarray(iso["component_indices"], dtype=int)
            j_mix = None
            calc_mix = None
            be_target = self._be_target(iso)
            for w, cxyz in zip(conf_weights, conf_coords):
                Jc = self.jacobian(cxyz, iso["masses"], idx) if want_jacobian else None
                calc_c = _rotational_constants(np.asarray(cxyz), np.asarray(iso["masses"]))[idx]
                if calc_mix is None:
                    j_mix = None if Jc is None else w * Jc
                    calc_mix = w * calc_c
                else:
                    if Jc is not None:
                        j_mix += w * Jc
                    calc_mix += w * calc_c
            J_blocks.append(j_mix)
            r_blocks.append(be_target - calc_mix)
        J_all = np.vstack(J_blocks) if want_jacobian else None
        return J_all, np.concatenate(r_blocks)

    def conformer_diagnostics(self):
        if self.conformer_mixture is None:
            return None
        return self.conformer_mixture.diagnostics()
