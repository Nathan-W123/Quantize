"""Opt-in speedup for the normal-mode cubic force field (T-181, D-375).

The cubic term costs 2(3N-6) displaced Hessians, about 90% of a fit's quantum
time (benzene 60 of 67 Hessians). ``hessian_workers`` (off by default) sends
them to the backend as one batch (hessian_map), which PySCF computes in
separate processes. (``cubic_symmetry``, its T-181 sibling, was removed:
D-379, D-380.)

These tests pin: that off is the old loop, call for call; that the batch path
gives what the one-at-a-time path gives; PySCF's parallel Hessians against its
own; the workers' start-up and clean-up; and the config plumbing, including
the refusal of the removed key.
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


# ── an exact model surface ───────────────────────────────────────────────────
# Morse springs between every pair of atoms, each with its own equilibrium
# distance taken from the reference geometry, so the reference is a minimum and
# the springs depend only on the pair's elements and distance. Analytic
# Hessian: no noise.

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




def _run(build, **kw):
    elems, x, m = build()
    hfn = _morse_hessian_factory(x, elems)
    calls = []

    def counted(c):
        calls.append(np.array(c, dtype=float))
        return hfn(c)
    out = HA.normal_mode_hessian_derivatives(counted, x, hfn(x), m, **kw)
    return out, calls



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


def test_the_table_builder_passes_the_map_through():
    elems, x, m = _formaldehyde()
    hfn = _morse_hessian_factory(x, elems)
    iso = [{"name": "parent", "masses": m, "components": ["A", "B", "C"]}]
    n_map = []

    def hmap(cs):
        n_map.append(len(cs))
        return [hfn(c) for c in cs]
    t_off, info_off = HA.build_correction_table_from_hessian(hfn(x), x, iso, hessian_fn=hfn)
    t_on, info_on = HA.build_correction_table_from_hessian(hfn(x), x, iso, hessian_fn=hfn,
                                                           hessian_map=hmap)
    assert n_map == [info_on["cubic_hessians"]] == [info_off["cubic_hessians"]]
    assert t_on == t_off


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
    assert sig["hessian_workers"].default == 1 and "cubic_symmetry" not in sig
    assert "cubic_symmetry" not in inspect.signature(HA.build_correction_table_from_hessian).parameters
    kw = _kwargs(_cfg(tmp_path))
    assert kw["hessian_workers"] == 1 and "cubic_symmetry" not in kw


def test_config_reaches_the_optimizer_and_is_validated(tmp_path):
    from runner.usability import ConfigError, validate_config
    cfg = _cfg(tmp_path, quantum={"hessian_workers": 2})
    validate_config(cfg)
    assert _kwargs(cfg)["hessian_workers"] == 2
    for bad in (0, -1, "two", True, 1.5):
        with pytest.raises(ConfigError, match="hessian_workers"):
            validate_config(_cfg(tmp_path, quantum={"hessian_workers": bad}))


@pytest.mark.parametrize("value", [True, False])
def test_the_removed_key_is_refused(tmp_path, value):
    """cubic_symmetry was removed (D-380); a config that still sets it is told
    so rather than silently ignored."""
    from runner.usability import ConfigError, validate_config
    with pytest.raises(ConfigError, match="cubic_symmetry' was removed"):
        validate_config(_cfg(tmp_path, rc={"cubic_symmetry": value}))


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
        seen.append(kw.get("hessian_map") is not None)
        return orig(*a, **kw)
    monkeypatch.setattr(HA, "build_correction_table_from_hessian", spy)
    for workers in (1, 3):
        cfg = _cfg(tmp_path, rc={"cubic_scheme": "normal_mode",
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
        assert seen and all(s == (workers > 1) for s in seen), seen
        if workers > 1:
            assert calls and all(w == workers for _, w in calls), calls
        else:
            assert calls == []


def test_a_worker_whose_parent_is_gone_exits():
    """A worker started after its fit died (the pid it was given is gone)
    exits at once instead of computing (Linux; elsewhere skipped)."""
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
