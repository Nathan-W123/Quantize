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


# ── the operations ───────────────────────────────────────────────────────────

@pytest.mark.parametrize("build, order", [
    (_formaldehyde, 4),                     # C2v
    (_benzene, 24),                         # D6h
    (_ammonia, 6),                          # C3v
    (_chiral, 1),                           # C1
    (_co2, 4),                              # E, C2(axis), sigma_h, i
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


@pytest.mark.parametrize("build, skipped", [(_formaldehyde, 2), (_benzene, None), (_ammonia, 0)])
def test_symmetry_reproduces_the_computed_minus_steps(build, skipped):
    """Ammonia skips none: its e modes come out of the diagonaliser in an
    arbitrary basis of their plane, and no single reflection maps such a
    vector onto its negative; only its a1 modes are fixed, and those are
    totally symmetric. The minus steps are then all computed, as before."""
    off, calls_off = _run(build)
    on, calls_on = _run(build, symmetry=True)
    n_skip = on["n_minus_steps_from_symmetry"]
    assert n_skip > 0 if skipped is None else n_skip == skipped
    if build is _formaldehyde:
        # formaldehyde: its two b2 modes. Pair springs at their rest lengths
        # give a planar molecule no out-of-plane restoring force, so the b1
        # mode falls under the 50 cm-1 cut: 5 modes, 3 a1 and 2 b2.
        assert off["D_ref"].shape[1] == 5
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


def test_a_geometry_off_its_symmetry_is_not_treated_as_symmetric():
    """Past the tolerance (1e-5 A RMS per atom) the minus step is computed."""
    elems, x, m = _formaldehyde()
    x = x.copy()
    x[2, 1] += 1e-3                       # one H moved: C2v broken by 1e-3 A
    hfn = _morse_hessian_factory(x, elems)
    on = HA.normal_mode_hessian_derivatives(hfn, x, hfn(x), m, symmetry=True)
    assert on["n_minus_steps_from_symmetry"] == 0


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
    par = be.run_hessians(geoms, workers=2)
    assert np.array_equal(be._last_dm, dm_before)          # this backend's state is untouched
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
