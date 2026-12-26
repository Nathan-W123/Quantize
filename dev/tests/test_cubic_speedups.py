"""Opt-in speedups for the normal-mode cubic force field (T-181, D-375).

The cubic term costs 2(3N-6) displaced Hessians, about 90% of a fit's quantum
time (benzene 60 of 67 Hessians). Two opt-in changes, both off by default:

* ``cubic_symmetry``: where an operation of the molecule carries the plus-step
  geometry onto the minus-step one, the minus-step Hessian is the plus-step one
  transformed (H(Mg) = M H(g) M^T), with no quantum call.
* ``hessian_workers``: the displaced Hessians go to the backend as one batch
  (hessian_map), which PySCF computes in separate processes.

These tests pin: the operations found; that the transformed Hessian is the
computed one on an exact symmetric surface; that off is the old loop, call for
call; that the batch path gives what the one-at-a-time path gives; PySCF's
parallel Hessians against its own; and the config plumbing.
"""
from __future__ import annotations

import contextlib
import copy
import io
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_ROOT / ".github"))
sys.path.insert(0, str(_ROOT))

from backend.spectral import harmonic_alpha as HA  # noqa: E402


# ── an exact, symmetric model surface ────────────────────────────────────────
# Morse springs between every pair of atoms, each with its own equilibrium
# distance taken from the reference geometry, so the reference is a minimum and
# the surface has exactly the geometry's symmetry (springs depend only on the
# pair's element pair and distance). Analytic gradient and Hessian: no noise.

_BOHR = 1.0 / 0.529177210903


def _morse_hessian_factory(coords_ang, elems):
    x0 = np.asarray(coords_ang, dtype=float)
    n = len(x0)
    r0 = np.linalg.norm(x0[:, None] - x0[None, :], axis=2)
    zmap = {"H": 1, "C": 6, "N": 7, "O": 8, "F": 9, "S": 16}
    z = np.array([zmap[e] for e in elems], dtype=float)

    def hessian(coords):
        x = np.asarray(coords, dtype=float).reshape(n, 3)
        H = np.zeros((3 * n, 3 * n))
        for i in range(n):
            for j in range(i + 1, n):
                d = x[i] - x[j]
                r = np.linalg.norm(d)
                u = d / r
                D = 0.1 * (1.0 + 0.05 * z[i] * z[j]) / (1.0 + r0[i, j])
                a = 1.5
                e = np.exp(-a * (r - r0[i, j]))
                v1 = 2 * D * a * e * (1 - e)                 # dV/dr
                v2 = 2 * D * a * a * e * (2 * e - 1)         # d2V/dr2
                blk = v2 * np.outer(u, u) + (v1 / r) * (np.eye(3) - np.outer(u, u))
                for p, q, s in ((i, i, 1), (j, j, 1), (i, j, -1), (j, i, -1)):
                    H[3 * p:3 * p + 3, 3 * q:3 * q + 3] += s * blk
        return H / _BOHR ** 2                                # per Bohr^2, as the backends return
    return hessian


def _formaldehyde():
    # C2v, planar (yz), C=O along z
    elems = ["C", "O", "H", "H"]
    x = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.205], [0.0, 0.94, -0.585], [0.0, -0.94, -0.585]])
    masses = [12.0, 15.9949, 1.00783, 1.00783]
    return elems, x, masses


def _benzene(masses_h=(1.00783,) * 6):
    elems = ["C"] * 6 + ["H"] * 6
    ang = np.arange(6) * np.pi / 3
    c = np.column_stack([1.39 * np.cos(ang), 1.39 * np.sin(ang), np.zeros(6)])
    h = np.column_stack([2.47 * np.cos(ang), 2.47 * np.sin(ang), np.zeros(6)])
    return elems, np.vstack([c, h]), [12.0] * 6 + list(masses_h)


def _ammonia():
    elems = ["N", "H", "H", "H"]
    ang = np.arange(3) * 2 * np.pi / 3
    h = np.column_stack([0.94 * np.cos(ang), 0.94 * np.sin(ang), np.full(3, -0.38)])
    return elems, np.vstack([[0.0, 0.0, 0.0], h]), [14.003, 1.00783, 1.00783, 1.00783]


def _chiral():
    elems = ["C", "H", "F", "O", "S"]
    x = np.array([[0.0, 0.0, 0.0], [0.6, 0.6, 0.6], [-0.7, 0.8, -0.5], [0.9, -0.6, -0.4], [-0.8, -0.9, 0.7]])
    return elems, x, [12.0, 1.00783, 18.998, 15.995, 31.972]


def _co2():
    elems = ["O", "C", "O"]
    x = np.array([[0.0, 0.0, -1.16], [0.0, 0.0, 0.0], [0.0, 0.0, 1.16]])
    return elems, x, [15.995, 12.0, 15.995]


def _pinwheel():
    """Chiral C4: four arms twisted out of every mirror plane. Its b modes go
    to minus themselves only under C4 and C4^3, rotations that are not their
    own inverse, so M is not symmetric and M H M differs from M H M^T."""
    elems = ["C"] * 4 + ["O"] * 4
    ang = np.arange(4) * np.pi / 2
    c = np.column_stack([1.0 * np.cos(ang), 1.0 * np.sin(ang), np.zeros(4)])
    o = np.column_stack([1.8 * np.cos(ang + 0.5), 1.8 * np.sin(ang + 0.5), np.full(4, 0.6)])
    return elems, np.vstack([c, o]), [12.0] * 4 + [15.995] * 4


def _invariant_hessian(n, elems):
    """A surface invariant under every rotation, reflection and swap of like
    atoms: Morse springs whose parameters depend only on the element pair."""
    zmap = {"H": 1, "C": 6, "N": 7, "O": 8, "F": 9, "S": 16}
    z = np.array([zmap[e] for e in elems], dtype=float)

    def hessian(coords):
        x = np.asarray(coords, dtype=float).reshape(n, 3)
        H = np.zeros((3 * n, 3 * n))
        for i in range(n):
            for j in range(i + 1, n):
                d = x[i] - x[j]
                r = np.linalg.norm(d)
                u = d / r
                re = 0.9 + 0.02 * (z[i] + z[j])
                D, a = 0.1 + 0.01 * z[i] * z[j], 1.3
                e = np.exp(-a * (r - re))
                v1 = 2 * D * a * e * (1 - e)
                v2 = 2 * D * a * a * e * (2 * e - 1)
                blk = v2 * np.outer(u, u) + (v1 / r) * (np.eye(3) - np.outer(u, u))
                for p, q, sg in ((i, i, 1), (j, j, 1), (i, j, -1), (j, i, -1)):
                    H[3 * p:3 * p + 3, 3 * q:3 * q + 3] += sg * blk
        return H
    return hessian


def test_the_operation_matrix_convention():
    """H(M g) = M H(g) M^T, for a rotation, a reflection and a 3-cycle of like
    atoms, at a geometry with no symmetry at all. The alternatives (M H M,
    O^T blocks, the inverse permutation) are wrong by order one."""
    rng = np.random.default_rng(7)
    elems = ["C", "H", "H", "H", "O"]
    n = len(elems)
    g = rng.normal(scale=1.2, size=(n, 3))
    hfn = _invariant_hessian(n, elems)
    perm = np.array([0, 2, 3, 1, 4])                     # H1 -> H2 -> H3 -> H1
    for det in (1, -1):
        Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        if np.sign(np.linalg.det(Q)) != det:
            Q[:, 0] *= -1
        img = np.empty_like(g)
        img[perm] = g @ Q.T
        M = HA._operation_matrix(Q, perm)
        assert np.allclose(M @ g.ravel(), img.ravel())
        want = hfn(img)
        got = M @ hfn(g) @ M.T
        assert np.max(np.abs(got - want)) <= 1e-10 * np.max(np.abs(want))
        assert np.max(np.abs(M @ hfn(g) @ M - want)) > 1e-3 * np.max(np.abs(want))


# ── the operations ───────────────────────────────────────────────────────────

@pytest.mark.parametrize("build, order", [
    (_formaldehyde, 4),                     # C2v
    (_benzene, 24),                         # D6h
    (_ammonia, 6),                          # C3v
    (_chiral, 1),                           # C1
    (_co2, 4),                              # E, C2(axis), sigma_h, i
    (_pinwheel, 4),                         # C4: E, C4, C2, C4^3
])
def test_the_operations_found_are_the_point_group(build, order):
    _, x, m = build()
    ops = HA.cubic_symmetry_operations(x, m)
    assert len(ops) == order
    assert np.allclose(ops[0][0], np.eye(3)) and list(ops[0][1]) == list(range(len(x)))
    com = (np.asarray(m)[:, None] * x).sum(0) / np.sum(m)
    for O, perm in ops:
        assert np.allclose(O @ O.T, np.eye(3), atol=1e-10)
        # every operation maps the geometry onto itself, like mass onto like mass
        assert np.allclose(((x - com) @ O.T), (x - com)[perm], atol=1e-6)
        assert np.allclose(np.asarray(m)[perm], m)


def test_a_substituted_isotopologue_keeps_only_its_own_symmetry():
    """The cubic's modes are the reference isotopologue's: in C6H5D only the
    operations that keep the D in place can map one step onto the other."""
    _, x, m = _benzene(masses_h=(2.0141,) + (1.00783,) * 5)
    assert len(HA.cubic_symmetry_operations(x, m)) == 4


# ── the transformed Hessian is the computed one ──────────────────────────────

def _run(build, **kw):
    elems, x, m = build()
    hfn = _morse_hessian_factory(x, elems)
    calls = []

    def counted(c):
        calls.append(np.array(c, dtype=float))
        return hfn(c)
    out = HA.normal_mode_hessian_derivatives(counted, x, hfn(x), m, **kw)
    return out, calls


def _symmetrised(x, m, hess):
    """The reference the symmetrised loop samples about, built independently
    of normal_mode_hessian_derivatives."""
    found = HA.symmetrized_reference(x, m, HA.cubic_symmetry_operations(x, m))
    assert found is not None
    xs, ops, shift = found
    return xs, HA.symmetrized_hessian(hess, ops), ops, shift


@pytest.mark.parametrize("symmetrize", [True, False])
@pytest.mark.parametrize("build, skipped", [(_formaldehyde, 2), (_benzene, None), (_ammonia, 0),
                                            (_pinwheel, None)])
def test_symmetry_reproduces_the_computed_minus_steps(build, skipped, symmetrize):
    """Ammonia skips none: its e modes come out of the diagonaliser in an
    arbitrary basis of their plane, and no single reflection maps such a
    vector onto its negative; only its a1 modes are fixed, and those are
    totally symmetric. The minus steps are then all computed, as before.

    The reference is the plain loop (every minus step computed) about the same
    geometry and Hessian: the raw ones, or, symmetrised, the symmetrised ones
    (averaging makes a degenerate pair exactly degenerate, which changes the
    basis the diagonaliser picks inside it, so the raw loop is not a
    mode-by-mode reference there)."""
    elems, x, m = build()
    hfn = _morse_hessian_factory(x, elems)
    if symmetrize:
        xr, hr, _, shift = _symmetrised(x, m, hfn(x))
        assert shift < 1e-12
    else:
        xr, hr = x, hfn(x)
    calls_off, calls_on = [], []
    off = HA.normal_mode_hessian_derivatives(lambda c: (calls_off.append(c), hfn(c))[1], xr, hr, m)
    on = HA.normal_mode_hessian_derivatives(lambda c: (calls_on.append(c), hfn(c))[1], x, hfn(x), m,
                                            symmetry=True, symmetrize_reference=symmetrize)
    n_skip = on["n_minus_steps_from_symmetry"]
    assert n_skip > 0 if skipped is None else n_skip == skipped
    if build is _formaldehyde:
        # formaldehyde: its two b2 modes. Pair springs at their rest lengths
        # give a planar molecule no out-of-plane restoring force, so the b1
        # mode falls under the 50 cm-1 cut: 5 modes, 3 a1 and 2 b2.
        assert off["D_ref"].shape[1] == 5
    assert np.allclose(on["coords_ang"], xr, rtol=0, atol=1e-14)
    assert len(calls_on) == len(calls_off) - n_skip
    assert on["n_hessians"] == len(calls_on) and off["n_hessians"] == len(calls_off)
    scale = np.max(np.abs(off["dH"]))
    assert np.max(np.abs(on["dH"] - off["dH"])) <= 1e-9 * scale
    if n_skip:
        assert on["symmetry_max_residual_ang"] <= 1e-10


def test_no_symmetry_no_skip():
    off, calls_off = _run(_chiral)
    on, calls_on = _run(_chiral, symmetry=True)
    assert on["n_minus_steps_from_symmetry"] == 0
    assert len(calls_on) == len(calls_off)
    assert np.array_equal(on["dH"], off["dH"])


@pytest.mark.parametrize("shift, skips", [(1e-3, 0), (1e-4, 0), (2e-6, 2)])
def test_a_geometry_off_its_symmetry_is_not_treated_as_symmetric(shift, skips):
    """Unsymmetrised, past the tolerance (1e-5 A RMS per atom) the minus step
    is computed. At 1e-4 A the operations are still found (to 1e-3 A), so it
    is the per-step residual that refuses them."""
    elems, x, m = _formaldehyde()
    x = x.copy()
    x[2, 1] += shift                      # one H moved
    if shift < 1e-3:
        assert len(HA.cubic_symmetry_operations(x, m)) == 4
    hfn = _morse_hessian_factory(x, elems)
    on = HA.normal_mode_hessian_derivatives(hfn, x, hfn(x), m, symmetry=True,
                                            symmetrize_reference=False)
    assert on["n_minus_steps_from_symmetry"] == skips


@pytest.mark.parametrize("shift", [1e-4, 2e-5, 2e-6])
def test_a_minimum_short_of_its_symmetry_is_symmetrised(shift):
    """An optimised minimum symmetric only to 1e-5 .. 1e-4 A (T-182): the
    reference is made exactly symmetric, moved by about its own asymmetry, and
    the b2 minus steps then come from symmetry. On a surface invariant under
    the operations, the result is the plain loop's about that reference."""
    elems, x, m = _formaldehyde()
    x, m = x.copy(), np.asarray(m, dtype=float)
    x[2, 1] += shift
    hfn = _invariant_hessian(len(x), elems)
    xs, hs, ops, moved = _symmetrised(x, m, hfn(x))
    assert 0.2 * shift / np.sqrt(len(x)) < moved < shift
    for O, perm in ops:
        img = np.empty_like(xs)
        c = xs - (m[:, None] * xs).sum(0) / m.sum()
        img[perm] = c @ O.T
        assert np.max(np.abs(img - c)) < 1e-12
        M = HA._operation_matrix(O, perm)
        assert np.max(np.abs(M @ hs @ M.T - hs)) < 1e-12 * np.max(np.abs(hs))
    assert np.allclose((m[:, None] * xs).sum(0), (m[:, None] * x).sum(0), rtol=0, atol=1e-13)
    on = HA.normal_mode_hessian_derivatives(hfn, x, hfn(x), m, symmetry=True)
    off = HA.normal_mode_hessian_derivatives(hfn, xs, hs, m)
    assert on["n_minus_steps_from_symmetry"] >= 2
    assert abs(on["symmetrize_shift_ang"] - moved) < 1e-15
    assert np.max(np.abs(on["dH"] - off["dH"])) <= 1e-9 * np.max(np.abs(off["dH"]))
    # the cap: a geometry that would have to move further is left as found,
    # and the per-step residual decides (refuses at 1e-4 and 2e-5 A)
    assert HA.symmetrized_reference(x, m, HA.cubic_symmetry_operations(x, m), max_shift_ang=1e-9) is None


@pytest.mark.parametrize("build", [_ammonia, _benzene, _pinwheel])
def test_the_symmetrised_hessian_is_invariant_under_rotations(build):
    """M H_s M^T = H_s for every operation, including the C3, C6 and C4
    rotations that are not their own inverse (M H M would pass on mirrors)."""
    elems, x, m = build()
    m = np.asarray(m, dtype=float)
    rng = np.random.default_rng(11)
    H = _invariant_hessian(len(x), elems)(x)
    H = H + 1e-3 * np.max(np.abs(H)) * (lambda a: a + a.T)(rng.normal(size=H.shape))
    ops = HA.cubic_symmetry_operations(x, m)
    assert any(np.linalg.matrix_power(O, 2).trace() < 2.9 for O, _ in ops)   # order > 2 present
    hs = HA.symmetrized_hessian(H, ops)
    for O, perm in ops:
        M = HA._operation_matrix(O, perm)
        assert np.max(np.abs(M @ hs @ M.T - hs)) < 1e-12 * np.max(np.abs(hs))


def test_symmetrisation_of_benzene_and_c6h5d():
    """24 and 4 operations: random 3e-5 A noise is removed to 1e-12, and the
    identity of each refitted operation's handedness and permutation kept."""
    rng = np.random.default_rng(3)
    for build in (_benzene, lambda: _benzene(masses_h=(2.0141,) + (1.00783,) * 5)):
        elems, x, m = build()
        m = np.asarray(m, dtype=float)
        ops0 = HA.cubic_symmetry_operations(x, m)
        noisy = x + rng.normal(scale=3e-5, size=x.shape)
        ops = HA.cubic_symmetry_operations(noisy, m)
        assert len(ops) == len(ops0)
        xs, ops_s, moved = HA.symmetrized_reference(noisy, m, ops)
        assert moved < 1e-4
        c = xs - (m[:, None] * xs).sum(0) / m.sum()
        for (O, perm), (O0, perm0) in zip(ops_s, ops):
            assert np.array_equal(perm, perm0)
            assert np.sign(np.linalg.det(O)) == np.sign(np.linalg.det(O0))
            img = np.empty_like(c)
            img[perm] = c @ O.T
            assert np.max(np.abs(img - c)) < 1e-12


def test_the_sum_rule_is_imposed_before_the_transform():
    """On a surface whose Hessian breaks the translational sum rule, the
    transformed minus step must come from the sum-rule-imposed plus step, as
    the computed one does."""
    elems, x, m = _formaldehyde()
    base = _morse_hessian_factory(x, elems)

    def hfn(c):
        return base(c) + 0.3 * np.diag(np.arange(1.0, 3 * len(x) + 1))
    off = HA.normal_mode_hessian_derivatives(hfn, x, base(x), m)
    on = HA.normal_mode_hessian_derivatives(hfn, x, base(x), m, symmetry=True)
    assert on["n_minus_steps_from_symmetry"] == 2
    assert np.max(np.abs(on["dH"] - off["dH"])) <= 1e-9 * np.max(np.abs(off["dH"]))


# ── off is the old loop, call for call ───────────────────────────────────────

def test_off_requests_plus_then_minus_mode_by_mode():
    elems, x, m = _formaldehyde()
    out, calls = _run(_formaldehyde)
    D, steps = out["D_ref"], out["steps_q"]
    want = []
    for r in range(D.shape[1]):
        dx = (steps[r] * D[:, r]).reshape(x.shape)
        want += [x + dx, x - dx]
    assert len(calls) == len(want)
    for got, exp in zip(calls, want):
        assert np.array_equal(got, exp)


def test_the_batch_path_gives_the_one_at_a_time_result():
    elems, x, m = _formaldehyde()
    hfn = _morse_hessian_factory(x, elems)
    seen = []

    def hmap(coords_list):
        seen.append(len(coords_list))
        return [hfn(c) for c in coords_list]
    a = HA.normal_mode_hessian_derivatives(hfn, x, hfn(x), m)
    b = HA.normal_mode_hessian_derivatives(None, x, hfn(x), m, hessian_map=hmap)
    assert seen == [2 * a["D_ref"].shape[1]]          # one batch, every geometry
    assert np.array_equal(a["dH"], b["dH"])
    with pytest.raises(ValueError, match="hessian_map returned"):
        HA.normal_mode_hessian_derivatives(None, x, hfn(x), m,
                                           hessian_map=lambda cs: [hfn(c) for c in cs][:-1])


def test_the_table_builder_passes_both_through():
    elems, x, m = _formaldehyde()
    hfn = _morse_hessian_factory(x, elems)
    iso = [{"name": "parent", "masses": m, "components": ["A", "B", "C"]}]
    n_map = []

    def hmap(cs):
        n_map.append(len(cs))
        return [hfn(c) for c in cs]
    _, info_off = HA.build_correction_table_from_hessian(hfn(x), x, iso, hessian_fn=hfn)
    _, info_on = HA.build_correction_table_from_hessian(hfn(x), x, iso, hessian_fn=hfn,
                                                        cubic_symmetry=True, hessian_map=hmap)
    assert info_off["cubic_minus_steps_from_symmetry"] == 0
    assert info_on["cubic_minus_steps_from_symmetry"] == 2
    assert n_map == [info_on["cubic_hessians"]] == [info_off["cubic_hessians"] - 2]


# ── PySCF's parallel Hessians ────────────────────────────────────────────────

def test_pyscf_parallel_hessians_match_its_own():
    pytest.importorskip("pyscf")
    from dev.pyscf_backend import PySCFBackend
    elems = ["O", "H", "H"]
    x = np.array([[0.0, 0.0, 0.117], [0.0, 0.757, -0.469], [0.0, -0.757, -0.469]])
    be = PySCFBackend(elems, method="hf", basis="sto-3g")
    be.run_hessian(x)
    dm_before = be._last_dm.copy()
    rng = np.random.default_rng(3)
    geoms = [x + 0.01 * rng.standard_normal(x.shape) for _ in range(3)]
    cache_before = be._cache
    keys_before = list(cache_before)
    par = be.run_hessians(geoms, workers=2)
    assert np.array_equal(be._last_dm, dm_before)          # this backend's state is untouched
    assert be._cache is cache_before and list(be._cache) == keys_before
    for g, r in zip(geoms, par):
        ref = PySCFBackend(elems, method="hf", basis="sto-3g")
        ref._last_dm = dm_before.copy()                    # the same starting density
        want = ref.run_hessian(g)
        assert np.max(np.abs(r.hessian_bohr - want.hessian_bohr)) < 1e-8
        assert abs(r.energy - want.energy) < 1e-9
    assert be.run_hessians([], workers=2) == []


def test_a_failing_worker_raises():
    pytest.importorskip("pyscf")
    from dev.pyscf_backend import PySCFBackend
    be = PySCFBackend(["H", "H"], method="hf", basis="no-such-basis")
    with pytest.raises(RuntimeError, match="worker failed"):
        be.run_hessians([np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]])], workers=1)


# ── config ───────────────────────────────────────────────────────────────────

CONFIG = _ROOT / "dev" / "configs" / "water_analytic_endtoend.yaml"


def _cfg(tmp_path, rc=None, quantum=None):
    import dev.analytic_water_backend  # noqa: F401  (registers analytic_water)
    cfg = copy.deepcopy(yaml.safe_load(CONFIG.read_text(encoding="utf-8")))
    cfg["rovibrational_corrections"].update(rc or {})
    cfg["quantum"].update(quantum or {})
    cfg["output"] = {"root": str(tmp_path / "runs"), "artifacts": False}
    return cfg


def _kwargs(cfg):
    from runner.run_generic import build_run_inputs
    with contextlib.redirect_stdout(io.StringIO()):
        return build_run_inputs(cfg, verbose=False)["optimizer_kwargs"]


def test_config_defaults_are_off(tmp_path):
    import inspect
    from backend.quantize import MolecularOptimizer
    sig = inspect.signature(MolecularOptimizer.__init__).parameters
    assert sig["cubic_symmetry"].default is False and sig["hessian_workers"].default == 1
    assert inspect.signature(HA.build_correction_table_from_hessian).parameters["cubic_symmetry"].default is False
    kw = _kwargs(_cfg(tmp_path))
    assert kw["cubic_symmetry"] is False and kw["hessian_workers"] == 1


def test_config_reaches_the_optimizer_and_is_validated(tmp_path):
    from runner.usability import ConfigError, validate_config
    cfg = _cfg(tmp_path, rc={"cubic_symmetry": True}, quantum={"hessian_workers": 2})
    validate_config(cfg)
    kw = _kwargs(cfg)
    assert kw["cubic_symmetry"] is True and kw["hessian_workers"] == 2
    for bad in (0, -1, "two", True, 1.5):
        with pytest.raises(ConfigError, match="hessian_workers"):
            validate_config(_cfg(tmp_path, quantum={"hessian_workers": bad}))
    with pytest.raises(ConfigError, match="cubic_symmetry"):
        validate_config(_cfg(tmp_path, rc={"cubic_symmetry": "yes"}))


def test_the_optimizer_builds_a_map_only_when_asked():
    from backend.quantize import MolecularOptimizer

    class _Be:
        def run_hessians(self, cs, workers=2):
            raise AssertionError("not called here")

    class _Plain:
        pass
    opt = MolecularOptimizer.__new__(MolecularOptimizer)
    opt._hessian_workers = 1
    assert opt._hessian_map(_Be()) is None
    opt._hessian_workers = 2
    assert callable(opt._hessian_map(_Be()))
    assert opt._hessian_map(_Plain()) is None
    # A wrapper that forwards attributes (the bond-offset tilt) must not offer
    # the wrapped backend's run_hessians: it would compute the untilted surface.
    from backend.spectral.bond_offset_tilt import TiltedBackend
    tilted = TiltedBackend(_Be(), [(0, 1)], [0.0])
    assert hasattr(tilted, "run_hessians")
    assert opt._hessian_map(tilted) is None


def test_workers_are_capped_at_the_usable_cpus(monkeypatch):
    pytest.importorskip("pyscf")
    import subprocess

    import dev.pyscf_backend as PB
    started = []
    real_popen = subprocess.Popen

    def counting_popen(*a, **kw):
        started.append(1)
        return real_popen(*a, **kw)
    monkeypatch.setattr(PB, "_usable_cpus", lambda: 1)
    monkeypatch.setattr(subprocess, "Popen", counting_popen)
    elems = ["H", "H"]
    be = PB.PySCFBackend(elems, method="hf", basis="sto-3g")
    geoms = [np.array([[0.0, 0.0, 0.0], [0.0, 0.0, d]]) for d in (0.72, 0.74, 0.76)]
    out = be.run_hessians(geoms, workers=3)
    assert len(started) == 1 and len(out) == 3


@pytest.mark.parametrize("at_min", [True, False])
def test_both_reach_the_table_builder_through_a_fit(tmp_path, monkeypatch, at_min):
    """config -> build_run_inputs -> MolecularOptimizer -> both call sites of
    build_correction_table_from_hessian (corrections at the theory minimum and
    at the fit's Hessian), with the workers passed on to run_hessians."""
    from backend.quantize import MolecularOptimizer
    seen, calls = [], []
    orig = HA.build_correction_table_from_hessian

    def spy(*a, **kw):
        seen.append((kw.get("cubic_symmetry"), kw.get("hessian_map") is not None))
        return orig(*a, **kw)
    monkeypatch.setattr(HA, "build_correction_table_from_hessian", spy)
    for sym, workers in ((False, 1), (True, 3)):
        cfg = _cfg(tmp_path, rc={"cubic_scheme": "normal_mode", "cubic_symmetry": sym,
                                 "corrections_at_theory_minimum": at_min},
                   quantum={"hessian_workers": workers})
        kw = dict(_kwargs(cfg))
        kw.pop("base_workdir", None)
        kw.pop("job_name", None)
        kw["workdir"] = str(tmp_path / "wd")
        coords = np.asarray(cfg["geometry"]["coords_angstrom"], float)
        from runner.run_generic import build_run_inputs
        with contextlib.redirect_stdout(io.StringIO()):
            isos = build_run_inputs(cfg, verbose=False).get("isotopologues", cfg["isotopologues"])
            opt = MolecularOptimizer(coords=coords, elems=cfg["elements"], isotopologues=isos, **kw)
        for be in {id(b): b for b in (opt._backend, getattr(opt, "_corr_backend", None))
                   if b is not None}.values():
            cls = type(be)

            def run_hessians(self, coords_list, workers=2):
                calls.append((len(coords_list), workers))
                return [self.run_hessian(c) for c in coords_list]
            monkeypatch.setattr(cls, "run_hessians", run_hessians, raising=False)
        seen.clear()
        calls.clear()
        with contextlib.redirect_stdout(io.StringIO()):
            if opt.quantum is None:
                opt._run_hessian()
            opt._apply_harmonic_alpha_corrections()
        assert seen and all(s == (sym, workers > 1) for s in seen), seen
        if workers > 1:
            assert calls and all(w == workers for _, w in calls), calls
        else:
            assert calls == []


def test_a_linear_molecule_keeps_its_operations_when_symmetrised():
    """On collinear atoms a least-squares refit cannot tell the C2 about the
    axis from the identity; the geometry is put on its axis and the operations
    rebuilt there, so noisy CO2 keeps E, C2, sigma_h, i and HCN E, C2."""
    rng = np.random.default_rng(5)
    hcn = (["H", "C", "N"], np.array([[0.0, 0.0, -1.66], [0.0, 0.0, -0.59], [0.0, 0.0, 0.56]]),
           np.array([1.00783, 12.0, 14.003]))
    for elems, x, m in (_co2(), hcn):
        m = np.asarray(m, dtype=float)
        noisy = x + rng.normal(scale=1e-5, size=x.shape)
        ops = HA.cubic_symmetry_operations(noisy, m)
        xs, ops_s, moved = HA.symmetrized_reference(noisy, m, ops)
        assert moved < 1e-4
        assert np.linalg.matrix_rank(xs - xs.mean(0), tol=1e-12) == 1
        assert sorted((round(float(np.linalg.det(O))), tuple(p)) for O, p in ops_s) == \
            sorted((round(float(np.linalg.det(O))), tuple(p)) for O, p in ops)
        c = xs - (m[:, None] * xs).sum(0) / m.sum()
        distinct = []
        for O, perm in ops_s:
            img = np.empty_like(c)
            img[perm] = c @ O.T
            assert np.max(np.abs(img - c)) < 1e-12
            assert not any(np.allclose(O, P, atol=1e-6) for P in distinct)
            distinct.append(O)


def test_a_worker_whose_parent_is_gone_exits():
    """A worker started after its parent died (the pid it was given is not its
    parent) exits at once instead of computing (Linux; elsewhere skipped)."""
    import subprocess
    import sys
    if not sys.platform.startswith("linux"):
        pytest.skip("parent-death signal is Linux only")
    worker = str(Path(__file__).resolve().parents[1] / "pyscf_hessian_worker.py")
    gone = subprocess.Popen(["true"])
    gone.wait()
    env = dict(os.environ, QUANTIZE_HESSIAN_PARENT=str(gone.pid))
    r = subprocess.run([sys.executable, worker, "/nonexistent", "job", "out"], env=env,
                       capture_output=True, timeout=60)
    assert r.returncode == 3
    # a live fit two levels up (a launcher that does not exec in between) is
    # not taken for a dead one: the worker goes on (and fails on the bad job)
    env = dict(os.environ, QUANTIZE_HESSIAN_PARENT=str(os.getpid()))
    r = subprocess.run(["bash", "-c", f'"{sys.executable}" "{worker}" /nonexistent job out; exit $?'],
                       env=env, capture_output=True, timeout=60)
    assert r.returncode not in (0, 3)


def test_a_worker_asks_to_die_with_its_parent():
    """The worker sets the kernel's parent-death signal to SIGTERM (Linux)."""
    import subprocess
    import sys
    if not sys.platform.startswith("linux"):
        pytest.skip("parent-death signal is Linux only")
    here = Path(__file__).resolve().parents[1]
    code = ("import ctypes, os, sys; sys.path.insert(0, %r); import pyscf_hessian_worker as W; "
            "W._die_with_parent(); s = ctypes.c_int(0); ctypes.CDLL(None).prctl(2, ctypes.byref(s)); "
            "print(s.value)" % str(here))
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60,
                       env=dict(os.environ, QUANTIZE_HESSIAN_PARENT=str(os.getpid())))
    import signal
    assert r.returncode == 0 and int(r.stdout.strip()) == int(signal.SIGTERM)


def test_an_interrupted_wait_stops_every_worker(monkeypatch):
    pytest.importorskip("pyscf")
    import subprocess

    import dev.pyscf_backend as PB

    class Fake:
        made = []

        def __init__(self, *a, **kw):
            self.killed = False
            self.n_wait = 0
            Fake.made.append(self)

        def wait(self):
            self.n_wait += 1
            if self is Fake.made[0] and self.n_wait == 1:
                raise KeyboardInterrupt
            return 0

        def poll(self):
            return None if not self.killed else -9

        def kill(self):
            self.killed = True
    monkeypatch.setattr(subprocess, "Popen", Fake)
    monkeypatch.setattr(PB, "_usable_cpus", lambda: 4)
    be = PB.PySCFBackend(["H", "H"], method="hf", basis="sto-3g")
    geoms = [np.array([[0.0, 0.0, 0.0], [0.0, 0.0, d]]) for d in (0.72, 0.74, 0.76)]
    with pytest.raises(KeyboardInterrupt):
        be.run_hessians(geoms, workers=3)
    assert len(Fake.made) == 3 and all(f.killed for f in Fake.made)


def test_workers_get_the_fit_pid_and_an_interrupt_while_starting_stops_them(monkeypatch):
    pytest.importorskip("pyscf")
    import subprocess

    import dev.pyscf_backend as PB
    made, envs = [], []

    class Fake:
        def __init__(self, *a, env=None, **kw):
            if len(made) == 1:
                raise KeyboardInterrupt          # while starting the second worker
            envs.append(env)
            self.killed = False
            made.append(self)

        def wait(self):
            return 0

        def poll(self):
            return None if not self.killed else -9

        def kill(self):
            self.killed = True
    monkeypatch.setattr(subprocess, "Popen", Fake)
    monkeypatch.setattr(PB, "_usable_cpus", lambda: 4)
    be = PB.PySCFBackend(["H", "H"], method="hf", basis="sto-3g")
    geoms = [np.array([[0.0, 0.0, 0.0], [0.0, 0.0, d]]) for d in (0.72, 0.74, 0.76)]
    with pytest.raises(KeyboardInterrupt):
        be.run_hessians(geoms, workers=3)
    assert len(made) == 1 and made[0].killed
    assert envs[0]["QUANTIZE_HESSIAN_PARENT"] == str(os.getpid())
