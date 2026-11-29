"""The quartic distortion constants include Watson's tau_abab terms (N58, T-111).

compute_cd_constants handed the reduction tau_aabb alone (from dB/dQ), so the
2 tau_abab terms of tau'_ab = tau_aabb + 2 tau_abab were missing. They come
from the off-diagonal inertia derivatives and carry the K-dependent constants:
on B3LYP/6-31G(d) thiophene the S-reduced d2 was -102% from experiment and DJK
-483% (now -2.7% and +9.6%); on the analytic water PES, DJK -36% (now +2.2%)
and delta_K of the wrong sign.

The check here needs no textbook relation: the full Kivelson-Wilson operator
1/4 sum_abcd tau_abcd Pa Pb Pc Pd, built from Jx, Jy, Jz and reduced with the
module's own design matrix, must give the constants compute_cd_constants does.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_ROOT / ".github"))
sys.path.insert(0, str(_ROOT))

import dev.analytic_water_backend  # noqa: F401,E402  (registers analytic_water)
import backend.spectral.cd_reduction as R  # noqa: E402
import backend.spectral.centrifugal_distortion as CD  # noqa: E402
from backend.registry import get_backend  # noqa: E402

MASSES = np.array([15.9949146196, 1.00782503207, 1.00782503207])
#: H2-16O ground state, Watson A, I^r (MHz), as in test_cd_mapping_validation.
EXPERIMENT = {"DJ": 37.59, "DJK": -172.9, "DK": 973.3, "delta_J": 15.26, "delta_K": 41.05}


@pytest.fixture(scope="module")
def water():
    r, th = 0.95785, np.radians(104.508)
    x = np.array([[0.0, 0.0, 0.0],
                  [r * np.sin(th / 2), r * np.cos(th / 2), 0.0],
                  [-r * np.sin(th / 2), r * np.cos(th / 2), 0.0]])
    h = get_backend("analytic_water")(elems=["O", "H", "H"]).run_hessian(x).hessian_bohr
    return np.asarray(h, float), x


def _j_ops(j):
    """(Pa, Pb, Pc) = (Jz, Jx, Jy) in |J, K>, the I^r association."""
    ks = np.arange(-j, j + 1, dtype=float)
    jj = j * (j + 1.0)
    n = 2 * j + 1
    jp = np.zeros((n, n))
    for i, k in enumerate(ks):
        if i + 1 < n:
            jp[i + 1, i] = np.sqrt(max(jj - k * (k + 1.0), 0.0))
    return (np.diag(ks).astype(complex), (0.5 * (jp + jp.T)).astype(complex),
            (jp - jp.T) / 2j)


#: A non-planar asymmetric top (CH2F2-like, slightly off C2v) with a
#: pair-spring force field: every atom pair a spring, so all nine modes are
#: real and all three tau_abab are non-zero. Water is planar and has only the
#: ab one, which hides a bc/ac pairing error (T-111 review: such a mutant passed
#: every water test).
NONPLANAR_X = np.array([[0.0, 0.0, 0.0], [0.02, 1.10, 0.78], [-0.01, -1.08, 0.80],
                        [0.89, 0.03, -0.63], [-0.90, -0.02, -0.61]])
NONPLANAR_M = np.array([12.0, 18.99840316, 18.99840316, 1.00782503207, 1.00782503207])


def _pair_spring_hessian(x):
    """Hessian (Ha/bohr^2) of sum_ij 1/2 k_ij (r_ij - r0_ij)^2 at r0: rigid-invariant."""
    n = len(x)
    h = np.zeros((3 * n, 3 * n))
    idx = 0
    for i in range(n):
        for j in range(i + 1, n):
            u = (x[j] - x[i]) / np.linalg.norm(x[j] - x[i])
            k = (0.30 + 0.07 * idx) * np.outer(u, u)
            idx += 1
            for p_, q_, sgn in ((i, i, 1), (j, j, 1), (i, j, -1), (j, i, -1)):
                h[3 * p_:3 * p_ + 3, 3 * q_:3 * q_ + 3] += sgn * k
    return h


def _full_operator_constants(h, x, reduction, jmax=6, masses=MASSES):
    om, lm = CD.normal_modes(h, masses, n_rigid=CD.rigid_mode_count(x, masses))
    keep = om >= 50.0
    om, lm = om[keep], lm[:, keep]
    abc = CD.rotational_constants_mhz(x, masses)
    inertia, _, _ = CD.inertia_paf(x, masses)
    a = CD.inertia_mode_derivatives(x, masses, lm, fd_delta=0.05)
    t4 = CD.tau_tensor_cm(a, inertia, om) * CD._CM_TO_MHZ
    levels = []
    for j in range(jmax + 1):
        p = _j_ops(j)
        hm = sum(abc[i] * p[i] @ p[i] for i in range(3))
        for ia in range(3):
            for ib in range(3):
                for ic in range(3):
                    for id_ in range(3):
                        if t4[ia, ib, ic, id_] != 0.0:
                            hm = hm + 0.25 * t4[ia, ib, ic, id_] * (p[ia] @ p[ib] @ p[ic] @ p[id_])
        levels.append(np.sort(np.linalg.eigvalsh(0.5 * (hm + hm.conj().T))))
    design = R._reduced_basis_levels(jmax, reduction, 4)(*abc)
    sol, *_ = np.linalg.lstsq(design, np.concatenate(levels), rcond=None)
    return dict(zip(R.reduction_params(reduction, 4), sol))


@pytest.mark.parametrize("reduction, keys", [
    ("A", ("DJ", "DJK", "DK", "delta_J", "delta_K")),
    ("S", ("DJ", "DJK", "DK", "d1", "d2")),
])
def test_the_constants_are_the_full_kivelson_wilson_operators(water, reduction, keys):
    h, x = water
    got = CD.compute_cd_constants(h, x, MASSES, reduction=reduction)
    want = _full_operator_constants(h, x, reduction)
    for k in keys:
        # Within 1% of the full operator's (the reductions differ only by
        # higher-order terms each fit absorbs differently).
        assert getattr(got, k) == pytest.approx(want[k], rel=0.01, abs=1e-3), k


@pytest.mark.parametrize("reduction, keys", [
    ("A", ("DJ", "DJK", "DK", "delta_J", "delta_K")),
    ("S", ("DJ", "DJK", "DK", "d1", "d2")),
])
def test_a_nonplanar_top_matches_the_full_operator_too(reduction, keys):
    x, m = NONPLANAR_X, NONPLANAR_M
    h = _pair_spring_hessian(x)
    om, lm = CD.normal_modes(h, m, n_rigid=6)
    inertia, _, _ = CD.inertia_paf(x, m)
    t4 = CD.tau_tensor_cm(CD.inertia_mode_derivatives(x, m, lm), inertia, om)
    # all three in play, each against its own tau_aabb (0.48 / 0.009 / 0.20 here)
    ratio = [abs(t4[i, k, i, k] / t4[i, i, k, k]) for i, k in ((0, 1), (1, 2), (0, 2))]
    assert min(ratio) > 0.005, ratio
    got = CD.compute_cd_constants(h, x, m, reduction=reduction)
    want = _full_operator_constants(h, x, reduction, masses=m)
    for k in keys:
        assert getattr(got, k) == pytest.approx(want[k], rel=0.01, abs=1e-6), k


def test_a_hessian_from_another_geometry_is_projected_where_it_is_used(water):
    """The distortion rows evaluate trial geometries with a Hessian taken
    elsewhere; the rotation leaking into its modes there entered the tau_abab
    terms at first order (delta_K moved 1e-2 MHz 5 mA from the Hessian's
    geometry). Projecting at the evaluation geometry inside
    compute_cd_constants makes a raw and a pre-projected Hessian agree."""
    from backend.spectral.harmonic_alpha import _project_rigid_mw
    h, x = water
    y = x + 0.01 * np.array([[0.3, -0.5, 0.2], [-0.4, 0.1, 0.6], [0.2, 0.7, -0.3]])
    raw = CD.compute_cd_constants(h, y, MASSES, reduction="A", with_residual=False)
    pre = CD.compute_cd_constants(_project_rigid_mw(h, y, MASSES), y, MASSES,
                                  reduction="A", with_residual=False)
    for k in ("DJ", "DJK", "DK", "delta_J", "delta_K"):
        assert getattr(raw, k) == pytest.approx(getattr(pre, k), rel=1e-7, abs=1e-9), k


def test_water_k_terms_against_experiment(water):
    """On the analytic (near-exact) water PES: DJK within 5% of the measured
    -172.9 (it read -235, 36% out, without tau_abab) and delta_K with the
    measured sign (it was negative)."""
    h, x = water
    cd = CD.compute_cd_constants(h, x, MASSES, reduction="A")
    assert cd.DJK == pytest.approx(EXPERIMENT["DJK"], rel=0.05)
    assert cd.delta_K > 0.0
    assert cd.DJ == pytest.approx(EXPERIMENT["DJ"], rel=0.05)


def test_watson_tau_prime_is_tau_aabb_plus_twice_tau_abab(water):
    h, x = water
    om, lm = CD.normal_modes(h, MASSES, n_rigid=CD.rigid_mode_count(x, MASSES))
    keep = om >= 50.0
    om, lm = om[keep], lm[:, keep]
    inertia, _, _ = CD.inertia_paf(x, MASSES)
    a = CD.inertia_mode_derivatives(x, MASSES, lm, fd_delta=0.05)
    t4 = CD.tau_tensor_cm(a, inertia, om)
    tp = CD.watson_tau_prime_cm(a, inertia, om)
    assert tp[0, 1] == pytest.approx(t4[0, 0, 1, 1] + 2 * t4[0, 1, 0, 1])
    assert tp[1, 1] == pytest.approx(t4[1, 1, 1, 1])
    # water's ab bend-stretch coupling: tau_abab is not small here
    assert abs(t4[0, 1, 0, 1]) > 0.1 * abs(t4[0, 0, 1, 1])
