"""The opt-in disk cache for quantum Hessians and gradients (output.cache_dir, D-473).

With output.cache_dir set, the fit-level and correction-level pyscf backends
are wrapped so each gradient and Hessian is stored and read back when the same
calculation, from the same carried state, comes round again. The claim tested
here is the strong one: a cached run returns what an uncached run would, bit
for bit, whether it repeats a cached run's calls or leaves their path.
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

pytest.importorskip("pyscf")

import dev.analytic_water_backend  # noqa: F401,E402  (registers analytic_water)
import dev.pyscf_backend as PB  # noqa: E402  (registers pyscf_hf)
from backend import quantum_cache as QC  # noqa: E402
from backend.registry import get_backend  # noqa: E402

W = np.array([[0.0, 0.0, 0.1173], [0.0, 0.7572, -0.4692], [0.0, -0.7572, -0.4692]])
P = {"A": W,
     "B": W + np.array([[0, 0, 0.01], [0, 0.005, 0], [0, -0.005, 0]]),
     "C": W + np.array([[0, 0, -0.01], [0, 0.002, 0.003], [0, -0.002, 0.003]])}
FIRST = ["gA", "hA", "gB", "hB", "gA"]


def _be(method="b3lyp", basis="sto-3g", **kw):
    return get_backend("pyscf_hf")(elems=["O", "H", "H"], method=method, basis=basis, **kw)


def _run(be, calls):
    out = []
    for c in calls:
        g = P[c[1]]
        r = be.run_gradient(g) if c[0] == "g" else be.run_hessian(g)
        parts = [np.atleast_1d(float(r.energy)), np.ravel(r.gradient_bohr)]
        if c[0] == "h":
            parts.append(np.ravel(r.hessian_bohr))
        out.append(np.concatenate(parts).tobytes())
    return out


def _reads(be):
    s = be.cache_stats()
    return sum(v["read"] for v in s.values())


def _computed(be):
    s = be.cache_stats()
    return sum(v["computed"] for v in s.values())


def _files(root):
    return sorted((Path(root) / "quantum").rglob("*.npz"))


# ── bit for bit ─────────────────────────────────────────────────────────────

@pytest.mark.parametrize("level", [("b3lyp", "sto-3g"), ("hf", "sto-3g")])
def test_a_cached_run_and_its_repeat_equal_an_uncached_run_bit_for_bit(tmp_path, level):
    plain = _run(_be(*level), FIRST)
    c1 = QC.cached_backend(_be(*level), tmp_path)
    assert isinstance(c1, QC.CachedBatchBackend)
    assert _run(c1, FIRST) == plain
    # The repeated A at the end has another guess than the first A, so it is
    # computed, as an uncached run computes it.
    assert c1.cache_stats()["gradient"] == {"read": 0, "computed": 3, "stored": 3}
    c2 = QC.cached_backend(_be(*level), tmp_path)
    assert _run(c2, FIRST) == plain
    assert _reads(c2) == 5 and _computed(c2) == 0


@pytest.mark.parametrize("calls, reads, computed", [
    (["gA", "hA", "gB", "hB", "gC"], 4, 1),     # a new geometry after hits
    (["gA", "hA", "gB", "gB"], 3, 1),           # the held mean field at B, rebuilt
    (["gA", "hA", "gA", "hB"], 2, 2),           # A again with A's mean field held
    (["hA", "gA", "gB", "hA"], 1, 3),           # another order: other states
    (["gA", "gB", "hB", "hA", "gC", "hC"], 3, 3),
])
def test_a_run_that_leaves_the_cached_path_computes_what_an_uncached_run_would(
        tmp_path, calls, reads, computed):
    _run(QC.cached_backend(_be(), tmp_path), FIRST)
    plain = _run(_be(), calls)
    cb = QC.cached_backend(_be(), tmp_path)
    assert _run(cb, calls) == plain
    assert (_reads(cb), _computed(cb)) == (reads, computed)


def test_a_finite_difference_hessian_clears_the_state_and_is_cached(tmp_path):
    """MP2: the Hessian is a finite difference of gradients, which clears the
    guess and the held mean field before and after."""
    seed = ["gA", "hA", "gB"]
    _run(QC.cached_backend(_be("mp2", "sto-3g"), tmp_path), seed)
    calls = ["gA", "hA", "gC", "hC"]
    plain = _run(_be("mp2", "sto-3g"), calls)
    cb = QC.cached_backend(_be("mp2", "sto-3g"), tmp_path)
    assert _run(cb, calls) == plain
    assert (_reads(cb), _computed(cb)) == (2, 2)
    assert cb.cache_state() == {}


def test_a_hit_restores_the_state_the_call_left(tmp_path):
    ref = _be()
    _run(ref, ["gA", "hA", "gB"])
    want = ref.cache_state()
    _run(QC.cached_backend(_be(), tmp_path), ["gA", "hA", "gB"])
    cb = QC.cached_backend(_be(), tmp_path)
    _run(cb, ["gA", "hA", "gB"])
    got = cb.cache_state()
    assert _reads(cb) == 3
    assert sorted(got) == sorted(want) and "held_coords" in got and "guess_mo_coeff" in got
    assert all(np.asarray(got[k]).tobytes() == np.asarray(want[k]).tobytes() for k in want)
    assert cb._inner._cache == {} and cb._inner._replay is not None


def test_a_fresh_backend_carries_no_state_and_an_empty_state_resets_one():
    be = _be()
    assert be.cache_state() == {}
    be.run_gradient(W)
    assert set(be.cache_state()) >= {"guess_dm", "guess_mo_coeff", "guess_mo_occ", "held_coords"}
    be.restore_cache_state({})
    assert be.cache_state() == {} and be._last_dm is None and be._cache == {} and be._replay is None


def test_without_the_key_or_the_cache_nothing_changes_in_the_backend():
    """The replay slot is empty unless a cached result was restored, so an
    uncached backend runs exactly as before."""
    be = _be()
    r1 = _run(be, FIRST)
    assert be._replay is None
    assert _run(_be(), FIRST) == r1


# ── what misses ──────────────────────────────────────────────────────────────

def _seed_h(tmp_path, be=None, at=W):
    c = QC.cached_backend(be or _be(), tmp_path)
    c.run_hessian(at)
    return c


@pytest.mark.parametrize("variant", ["ulp", "basis", "method", "scf_conv_tol", "tight", "software",
                                     "state"])
def test_each_part_of_the_key_misses(tmp_path, monkeypatch, variant):
    _seed_h(tmp_path)
    at, be = W, _be()
    if variant == "ulp":
        at = W.copy()
        at[1, 1] = np.nextafter(at[1, 1], 1.0)
    elif variant == "basis":
        be = _be(basis="6-31g")
    elif variant == "method":
        be = _be(method="hf")
    elif variant == "scf_conv_tol":
        be = _be(scf_conv_tol=1e-10)
    elif variant == "tight":
        be._tight = True
    elif variant == "software":
        real = QC.software
        monkeypatch.setattr(QC, "software", lambda inner: {**real(inner), "pyscf": "0.0"})
    elif variant == "state":
        be.run_gradient(P["B"])
    c = QC.cached_backend(be, tmp_path)
    c.run_hessian(at)
    assert c.cache_stats()["hessian"] == {"read": 0, "computed": 1, "stored": 1}
    assert len(_files(tmp_path)) == 2


def test_a_gradient_does_not_serve_a_hessian_or_a_batch_a_sequential_call(tmp_path):
    c = QC.cached_backend(_be(), tmp_path)
    c.run_gradient(W)
    c2 = QC.cached_backend(_be(), tmp_path)
    c2.run_hessian(W)
    assert c2.cache_stats()["hessian"]["read"] == 0
    c3 = QC.cached_backend(_be(), tmp_path)
    c3.run_hessians([W], workers=1)
    c4 = QC.cached_backend(_be(), tmp_path)
    c4.run_hessians([W], workers=1)
    assert c4.cache_stats()["hessian_batch"]["read"] == 1
    c5 = QC.cached_backend(_be(), tmp_path)
    c5.run_gradient(P["C"])           # a state no sequential entry has
    c5.restore_cache_state({})
    c5.run_hessian(W)                 # the fresh state c2 stored from
    assert c5.cache_stats()["hessian"]["read"] == 1


def test_the_key_covers_the_code_files_and_versions():
    sw = QC.software(_be())
    assert set(sw["files"]) == {"backend_module", "base_backend", "pyscf_hessian_worker.py", "quantum.py"}
    assert all(v != "unknown" for v in sw["files"].values())
    assert sw["numpy"] == np.__version__ and sw["pyscf"] is not None and sw["scipy"] is not None
    import hashlib
    assert sw["files"]["backend_module"] == hashlib.sha256(Path(PB.__file__).read_bytes()).hexdigest()


# ── damaged files ────────────────────────────────────────────────────────────

def _rewrite(path, edit):
    with np.load(path, allow_pickle=False) as z:
        d = {k: np.array(z[k]) for k in z.files}
    edit(d)
    with open(path, "wb") as fh:
        np.savez(fh, **d)


@pytest.mark.parametrize("damage", ["truncate", "number", "coords", "key", "nonfinite", "extra",
                                    "state_names", "no_hessian"])
def test_a_damaged_file_is_a_miss_and_is_replaced(tmp_path, damage):
    _seed_h(tmp_path)
    (path,) = _files(tmp_path)
    if damage == "truncate":
        path.write_bytes(path.read_bytes()[:200])
    else:
        import json

        def edit(d):
            h = json.loads(str(d["header"][()]))
            if damage == "number":
                d["hessian"][0, 0] += 1e-9
            elif damage == "coords":
                d["coords"][0, 2] += 1e-3
            elif damage == "key":
                h["key"] = "0" * 64
            elif damage == "nonfinite":
                d["energy"] = np.asarray(np.nan)
                h["payload_sha256"] = QC._payload_digest({k: v for k, v in d.items() if k != "header"})
            elif damage == "extra":
                d["extra"] = np.zeros(2)
                h["payload_sha256"] = QC._payload_digest({k: v for k, v in d.items() if k != "header"})
            elif damage == "state_names":
                h["state"] = None
            elif damage == "no_hessian":
                del d["hessian"]
                h["payload_sha256"] = QC._payload_digest({k: v for k, v in d.items() if k != "header"})
            d["header"] = np.array(json.dumps(h, sort_keys=True))
        _rewrite(path, edit)
    plain = _be().run_hessian(W)
    c = QC.cached_backend(_be(), tmp_path)
    got = c.run_hessian(W)
    assert c.cache_stats()["hessian"] == {"read": 0, "computed": 1, "stored": 1}
    assert np.asarray(got.hessian_bohr).tobytes() == np.asarray(plain.hessian_bohr).tobytes()
    c2 = QC.cached_backend(_be(), tmp_path)
    c2.run_hessian(W)
    assert c2.cache_stats()["hessian"]["read"] == 1


def test_a_result_that_is_not_finite_is_not_stored(tmp_path):
    store = QC.QuantumCallCache(tmp_path)
    assert store.store("k" * 64, "gradient", {}, {}, W, np.nan, np.zeros(9)) is None
    assert not _files(tmp_path)


def test_a_write_that_fails_midway_leaves_the_old_file_and_no_temporary(tmp_path, monkeypatch):
    store = QC.QuantumCallCache(tmp_path)
    where = store.store("k" * 64, "gradient", {}, {}, W, -1.0, np.zeros(9))
    before = where.read_bytes()

    def boom(fd):
        raise OSError("disk full")

    monkeypatch.setattr(QC.os, "fsync", boom)
    with pytest.raises(OSError, match="disk full"):
        store.store("k" * 64, "gradient", {}, {}, W, -2.0, np.zeros(9))
    assert where.read_bytes() == before
    assert [p.name for p in where.parent.iterdir()] == [where.name]


def test_a_cache_that_cannot_be_written_computes_and_warns_once(tmp_path):
    blocker = tmp_path / "afile"
    blocker.write_text("not a folder")
    plain = _run(_be(), ["gA", "hA"])
    c = QC.cached_backend(_be(), blocker)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        got = _run(c, ["gA", "hA"])
    assert got == plain
    assert buf.getvalue().count("[cache] WARNING: quantum results cannot be stored") == 1
    assert c.cache_stats()["gradient"] == {"read": 0, "computed": 1, "stored": 0}


# ── what is cached ───────────────────────────────────────────────────────────

def test_a_backend_that_declares_no_state_or_has_a_setting_that_is_not_json_is_not_wrapped(tmp_path):
    an = get_backend("analytic_water")(elems=["O", "H", "H"])
    assert QC.cached_backend(an, tmp_path) is an
    be = _be()
    be.extra = object()
    assert QC.cached_backend(be, tmp_path) is be
    assert QC.cached_backend(None, tmp_path) is None
    c = QC.cached_backend(_be(), tmp_path)
    assert QC.cached_backend(c, tmp_path) is c


def test_a_setting_that_stops_being_json_turns_the_cache_off_for_the_call(tmp_path):
    c = QC.cached_backend(_be(), tmp_path)
    c.extra = {1, 2}                     # forwarded to the backend: a set is not JSON
    c.run_gradient(W)
    assert not _files(tmp_path)
    assert c.cache_stats()["gradient"] == {"read": 0, "computed": 1, "stored": 0}


def test_the_wrapper_forwards_reads_and_writes_and_offers_run_hessians_only_when_the_backend_does(tmp_path):
    be = _be()
    c = QC.cached_backend(be, tmp_path)
    assert c.method == "b3lyp" and c.basis == "sto-3g" and c.elems == ["O", "H", "H"]
    c._tight = True
    assert be._tight is True
    assert c.optimise.__func__ is PB.PySCFBackend.optimise

    class NoBatch(PB.PySCFBackend):
        run_hessians = None

    nb = QC.cached_backend(NoBatch(elems=["O", "H", "H"], method="hf", basis="sto-3g"), tmp_path)
    assert type(nb) is QC.CachedBackend and not callable(getattr(type(nb), "run_hessians", None))


def test_run_hessians_reads_what_it_has_computes_the_rest_in_order_and_keeps_the_state(tmp_path):
    seed = QC.cached_backend(_be(), tmp_path)
    seed.run_hessians([P["B"]], workers=1)
    plain = _be().run_hessians([P["A"], P["B"], P["C"]], workers=2)
    c = QC.cached_backend(_be(), tmp_path)
    before = c.cache_state()
    got = c.run_hessians([P["A"], P["B"], P["C"]], workers=2)
    assert c.cache_stats()["hessian_batch"] == {"read": 1, "computed": 2, "stored": 2}
    assert [np.asarray(r.hessian_bohr).tobytes() for r in got] == \
        [np.asarray(r.hessian_bohr).tobytes() for r in plain]
    assert c.cache_state() == before == {}


def test_tally_line_says_what_was_read():
    t0 = QC.tally()
    assert QC.tally_line(t0, t0) is None
    t1 = copy.deepcopy(t0)
    t1["hessian"]["read"] += 2
    t1["hessian_batch"]["computed"] += 3
    t1["gradient"]["read"] += 1
    t1["gradient"]["computed"] += 4
    assert QC.tally_line(t0, t1) == ("2 of 5 Hessians and 1 of 5 gradients read from output.cache_dir; "
                                     "the rest computed")
    t2 = copy.deepcopy(t0)
    t2["hessian"]["read"] += 7
    assert QC.tally_line(t0, t2) == "7 of 7 Hessians read from output.cache_dir"


# ── wiring ───────────────────────────────────────────────────────────────────

def _cfg():
    return copy.deepcopy(yaml.safe_load((_ROOT / "dev" / "configs" / "water_analytic_endtoend.yaml").read_text()))


def test_translate_passes_the_cache_dir_to_every_optimizer(tmp_path):
    from runner.run_generic import translate_config

    cfg = _cfg()
    with contextlib.redirect_stdout(io.StringIO()):
        assert "quantum_cache_dir" not in translate_config(copy.deepcopy(cfg))["optimizer_kwargs"]
    cfg["output"] = {"cache_dir": str(tmp_path / "qc")}
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        kw = translate_config(cfg)["optimizer_kwargs"]
    assert kw["quantum_cache_dir"] == str(tmp_path / "qc")
    assert "cache        : " in buf.getvalue()


def test_translate_expands_a_home_cache_dir_and_skips_a_spectral_only_fit(tmp_path):
    from runner.run_generic import translate_config

    cfg = _cfg()
    cfg["output"] = {"cache_dir": "~/qc233"}
    with contextlib.redirect_stdout(io.StringIO()):
        kw = translate_config(copy.deepcopy(cfg))["optimizer_kwargs"]
    assert kw["quantum_cache_dir"] == str(Path("~/qc233").expanduser())
    cfg["quantum"] = {"backend": "none"}
    cfg.pop("rovibrational_corrections", None)
    with contextlib.redirect_stdout(io.StringIO()):
        inputs = translate_config(cfg)
    assert inputs["spectral_only"]
    assert "quantum_cache_dir" not in inputs["optimizer_kwargs"]


def _optimizer(tmp_path, cache, **extra):
    from backend.quantize import MolecularOptimizer
    from runner.run_generic import translate_config

    cfg = _cfg()
    with contextlib.redirect_stdout(io.StringIO()):
        inputs = translate_config(cfg)
    kw = dict(inputs["optimizer_kwargs"])
    kw.update(quantum_backend="pyscf_hf", orca_method="hf", orca_basis="sto-3g", workdir=str(tmp_path))
    for k in ("method_preset", "base_workdir", "job_name"):     # as multistart pops them
        kw.pop(k, None)
    if cache:
        kw["quantum_cache_dir"] = str(tmp_path / "qc")
    kw.update(extra)
    with contextlib.redirect_stdout(io.StringIO()):
        return MolecularOptimizer(coords=np.asarray(inputs["starts"][0], dtype=float), elems=inputs["elems"],
                                  isotopologues=inputs["isotopologues"], **kw)


def test_the_optimizer_wraps_its_real_backend_only_with_the_key(tmp_path):
    off = _optimizer(tmp_path, cache=False)
    assert not isinstance(off._backend, QC.CachedBackend)
    on = _optimizer(tmp_path, cache=True)
    assert isinstance(on._backend, QC.CachedBackend)
    assert on._backend._qcache.root == tmp_path / "qc"
    # The corrections at the fit's own level use this same object (D-182).
    assert on._corr_at_fit_level and on._corr_backend is on._backend


def test_a_separate_correction_level_and_the_tilt_wrap_around_the_cache(tmp_path):
    on = _optimizer(tmp_path, cache=True, correction_method="hf", correction_basis="6-31g",
                    harmonic_from_hessian=True,
                    quantum_tilt={"pairs": [[0, 1]], "tau_ha_per_bohr": [0.001]})
    assert isinstance(on._corr_backend, QC.CachedBackend)
    assert on._corr_backend._inner.basis == "6-31g"
    assert on._corr_backend is not on._real_backend()
    assert isinstance(on._real_backend(), QC.CachedBackend)
    from backend.spectral.bond_offset_tilt import TiltedBackend
    assert isinstance(on._backend, TiltedBackend) and on._backend._inner is on._real_backend()
