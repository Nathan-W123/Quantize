"""The opt-in disk cache for quantum Hessians and gradients (output.cache_dir, D-473).

With output.cache_dir set, the fit-level and correction-level pyscf backends
are wrapped so each gradient and Hessian is stored and read back when the same
calculation, from the same carried state, comes round again. The claim tested
here is the strong one: a cached run returns what an uncached run would, bit
for bit, whether it repeats a cached run's calls or leaves their path. It holds
on one thread, where pyscf repeats itself exactly; on more threads pyscf's own
repeats differ in the last bits, and a result from other threads is a miss.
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
_a = W.copy()
_a[1, 1] = np.nextafter(_a[1, 1], 1.0)
_a[0, 2] += 1e-13
P["a"] = _a          # rounds to A's 1e-10 key, differs in the last bits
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


def _ops(be, ops):
    """Like _run, with T / t (tight SCF on / off) and Hxy.. (run_hessians on
    x, y, ..., one worker)."""
    out = []
    for op in ops:
        if op in ("T", "t"):
            be._tight = op == "T"
        elif op[0] == "H":
            out.append(b"".join(np.concatenate([[r.energy], np.ravel(r.gradient_bohr), np.ravel(r.hessian_bohr)]).tobytes()
                                for r in be.run_hessians([P[c] for c in op[1:]], workers=1)))
        else:
            out.extend(_run(be, [op]))
    return out


def _vs_uncached(tmp_path, seeds, ops, **level):
    """Seed the cache with each call list in ``seeds`` (a fresh backend each),
    then run ``ops`` on an uncached and on a cached backend."""
    for s in seeds:
        _ops(QC.cached_backend(_be(**level), tmp_path), s)
    plain_be = _be(**level)
    plain = _ops(plain_be, ops)
    cb = QC.cached_backend(_be(**level), tmp_path)
    return plain, _ops(cb, ops), cb, plain_be


def _same_state(a, b):
    sa, sb = a.cache_state(), b.cache_state()
    return sorted(sa) == sorted(sb) and all(np.asarray(sa[k]).tobytes() == np.asarray(sb[k]).tobytes()
                                            for k in sa)


@contextlib.contextmanager
def _threads(n):
    from pyscf import lib
    n0 = lib.num_threads()
    lib.num_threads(n)
    try:
        yield
    finally:
        lib.num_threads(n0)


def _process_threads():
    try:
        import os
        return len(os.listdir("/proc/self/task"))
    except OSError:
        return None


_THREADS_FOUND = []


@pytest.fixture(autouse=True)
def _one_thread():
    """Bit for bit is a claim for one thread (pyscf's repeats on more differ),
    so every test runs on one unless it sets more itself."""
    if not _THREADS_FOUND:
        _THREADS_FOUND.append(_process_threads())
    with _threads(1):
        yield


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
    # The minimum search goes through the cache (D-476), not straight through.
    assert c.optimise.__func__ is QC.CachedBackend._cached_optimise and c.optimise.__self__ is c

    class NoBatch(PB.PySCFBackend):
        run_hessians = None

    nb = QC.cached_backend(NoBatch(elems=["O", "H", "H"], method="hf", basis="sto-3g"), tmp_path)
    assert type(nb) is QC.CachedBackend and not callable(getattr(type(nb), "run_hessians", None))


def test_a_batch_is_read_only_whole_and_a_batch_with_a_miss_is_computed_whole(tmp_path):
    # D-475: a worker's threads depend on the batch's length, so a batch with
    # a miss is computed whole, as an uncached run computes it.
    QC.cached_backend(_be(), tmp_path).run_hessians([P["A"], P["C"]], workers=1)   # all but the middle
    plain = _be().run_hessians([P["A"], P["B"], P["C"]], workers=2)
    want = [np.asarray(r.hessian_bohr).tobytes() for r in plain]
    c = QC.cached_backend(_be(), tmp_path)
    got = c.run_hessians([P["A"], P["B"], P["C"]], workers=2)
    assert c.cache_stats()["hessian_batch"] == {"read": 0, "computed": 3, "stored": 3}
    assert [np.asarray(r.hessian_bohr).tobytes() for r in got] == want
    assert c.cache_state() == {}
    again = QC.cached_backend(_be(), tmp_path)
    got = again.run_hessians([P["A"], P["B"], P["C"]], workers=2)
    assert again.cache_stats()["hessian_batch"] == {"read": 3, "computed": 0, "stored": 0}
    assert [np.asarray(r.hessian_bohr).tobytes() for r in got] == want
    assert [r.energy for r in got] == [r.energy for r in plain]
    assert again.cache_state() == {}


# ── the minimum search (D-476) ───────────────────────────────────────────────

S0 = np.array([[0.0, 0.0, 0.0], [0.0, 0.78, 0.6], [0.0, -0.78, 0.6]])   # the configs' water start


def _search_flow(be, pre=(), **kw):
    """What the held corrections do: search, then a Hessian and a gradient at
    the answer (after the calls in ``pre``). Returns the bytes, the record in
    its order, what was printed, and the backend."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        got = _run(be, list(pre))
        x = be.optimise(S0, **kw)
        h = be.run_hessian(x)
        g = be.run_gradient(x)
    got += [x.tobytes(), np.asarray(h.hessian_bohr).tobytes(), np.asarray(g.gradient_bohr).tobytes()]
    return got, list(be.last_optimise.items()), out.getvalue()


@pytest.mark.parametrize("method", ["b3lyp", "hf", "mp2"])
def test_a_cached_minimum_search_and_what_follows_equal_an_uncached_run(tmp_path, method):
    plain_be = _be(method=method)
    plain = _search_flow(plain_be)
    c1 = QC.cached_backend(_be(method=method), tmp_path)
    assert _search_flow(c1) == plain
    assert c1.cache_stats()["optimise"] == {"read": 0, "computed": 1, "stored": 1}
    c2 = QC.cached_backend(_be(method=method), tmp_path)
    assert _search_flow(c2) == plain
    assert c2.cache_stats()["optimise"] == {"read": 1, "computed": 0, "stored": 0}
    assert c2.cache_stats()["hessian"]["read"] == 1 and c2.cache_stats()["gradient"]["read"] == 1
    assert _same_state(c2, plain_be)


def test_a_search_from_a_carried_state_is_keyed_on_it(tmp_path):
    _search_flow(QC.cached_backend(_be(), tmp_path))                   # stored from a fresh state
    plain = _search_flow(_be(), pre=["gA"])
    c = QC.cached_backend(_be(), tmp_path)
    assert _search_flow(c, pre=["gA"]) == plain
    assert c.cache_stats()["optimise"]["read"] == 0                    # another guess: computed
    again = QC.cached_backend(_be(), tmp_path)
    assert _search_flow(again, pre=["gA"]) == plain
    assert again.cache_stats()["optimise"]["read"] == 1


def test_a_search_that_did_not_converge_prints_its_warning_again(tmp_path):
    plain = _search_flow(_be(), max_steps=2)
    assert "did not converge" in plain[2] and dict(plain[1])["converged"] is False
    QC.cached_backend(_be(), tmp_path).optimise(S0, max_steps=2)
    c = QC.cached_backend(_be(), tmp_path)
    assert _search_flow(c, max_steps=2) == plain
    assert c.cache_stats()["optimise"]["read"] == 1


def test_the_search_arguments_are_in_the_key_however_they_are_passed(tmp_path):
    with contextlib.redirect_stdout(io.StringIO()):
        QC.cached_backend(_be(method="hf"), tmp_path).optimise(S0)
        # Each from a fresh backend: a second search would start from the
        # state the first left, another key.
        for args, kw in (((200,), {}), ((), {"max_steps": 200, "gtol": 2e-5})):
            same = QC.cached_backend(_be(method="hf"), tmp_path)
            same.optimise(S0, *args, **kw)
            assert same.cache_stats()["optimise"]["read"] == 1
        for kw in ({"gtol": 1e-5}, {"max_displacement_ang": 0.4}):
            other = QC.cached_backend(_be(method="hf"), tmp_path)
            other.optimise(S0, **kw)
            assert other.cache_stats()["optimise"] == {"read": 0, "computed": 1, "stored": 1}


def test_a_search_argument_or_record_that_is_not_json_is_not_cached(tmp_path):
    c = QC.cached_backend(_be(method="hf"), tmp_path)
    plain = _be(method="hf").optimise(S0, max_displacement_ang=0.5)
    got = c.optimise(S0, max_displacement_ang=np.array(0.5))
    assert got.tobytes() == plain.tobytes()
    assert c.cache_stats()["optimise"] == {"read": 0, "computed": 0, "stored": 0} and not _files(tmp_path)

    class OddRecord(PB.PySCFBackend):
        def optimise(self, coords_ang, **kw):
            out = super().optimise(coords_ang, **kw)
            self.last_optimise = dict(self.last_optimise, g=np.zeros(2))
            return out
    odd = QC.cached_backend(OddRecord(elems=["O", "H", "H"], method="hf", basis="sto-3g"), tmp_path)
    odd.optimise(S0)
    assert odd.cache_stats()["optimise"] == {"read": 0, "computed": 1, "stored": 0} and not _files(tmp_path)


class _Tagged(PB.PySCFBackend):
    """A search with one more argument, and a record that may hold a tuple."""
    def optimise(self, coords_ang, max_steps=200, gtol=2e-5, max_displacement_ang=0.5, tag=None, span=None):
        out = super().optimise(coords_ang, max_steps=max_steps, gtol=gtol,
                               max_displacement_ang=max_displacement_ang)
        if span == "tuple":
            self.last_optimise = dict(self.last_optimise, span=(1, 2))
        elif span == "list":
            self.last_optimise = dict(self.last_optimise, span=[1, 2])
        return out


def test_an_argument_or_record_that_json_changes_is_not_cached(tmp_path):
    # JSON writes a tuple as a list: cached, a tuple argument would share the
    # list's key, and a tuple in the record would come back a list.
    def tagged():
        return QC.cached_backend(_Tagged(elems=["O", "H", "H"], method="hf", basis="sto-3g"), tmp_path)
    with contextlib.redirect_stdout(io.StringIO()):
        c = tagged()
        c.optimise(S0, tag=(1, 2))
        assert c.cache_stats()["optimise"] == {"read": 0, "computed": 0, "stored": 0} and not _files(tmp_path)
        c = tagged()
        c.optimise(S0, span="tuple")
        assert c.cache_stats()["optimise"] == {"read": 0, "computed": 1, "stored": 0} and not _files(tmp_path)
        assert c.last_optimise["span"] == (1, 2)
        c = tagged()
        c.optimise(S0, span="list")       # the same record with a list: kept
        assert c.cache_stats()["optimise"]["stored"] == 1 and len(_files(tmp_path)) == 1


def test_a_change_of_environment_is_a_miss_for_a_search(tmp_path, monkeypatch):
    with contextlib.redirect_stdout(io.StringIO()):
        QC.cached_backend(_be(method="hf"), tmp_path).optimise(S0)
        monkeypatch.setattr(QC, "_cpu", lambda: {"arch": "x", "model": "another", "flags": None})
        c = QC.cached_backend(_be(method="hf"), tmp_path)
        c.optimise(S0)
    assert c.cache_stats()["optimise"] == {"read": 0, "computed": 1, "stored": 1}


def test_a_wrapper_offers_optimise_only_when_the_backend_has_one(tmp_path):
    class NoSearch(PB.PySCFBackend):
        optimise = None
    c = QC.cached_backend(NoSearch(elems=["O", "H", "H"], method="hf", basis="sto-3g"), tmp_path)
    assert isinstance(c, QC.CachedBackend)
    assert getattr(c, "optimise", None) is None and not hasattr(c, "optimise")
    assert callable(getattr(QC.cached_backend(_be(), tmp_path), "optimise", None))


@pytest.mark.parametrize("damage", ["answer_shape", "printed", "record", "energy"])
def test_a_damaged_search_file_is_a_miss(tmp_path, damage):
    import json
    with contextlib.redirect_stdout(io.StringIO()):
        QC.cached_backend(_be(method="hf"), tmp_path).optimise(S0)
    (path,) = _files(tmp_path)
    with np.load(path, allow_pickle=False) as z:
        d = {k: np.array(z[k]) for k in z.files}
    h = json.loads(str(d["header"][()]))
    if damage == "answer_shape":
        d["answer"] = d["answer"].ravel()
    elif damage == "printed":
        h["result"]["printed"] = "forged"        # its digest left as it was
    elif damage == "record":
        h["result"]["record"] = {"converged": True}
        h["result_sha256"] = QC._result_digest(h["result"])
    else:
        d["energy"] = np.asarray(-1.0)
    h["payload_sha256"] = QC._payload_digest({k: v for k, v in d.items() if k != "header"})
    d["header"] = np.array(json.dumps(h, sort_keys=True))
    with open(path, "wb") as fh:
        np.savez(fh, **d)
    c = QC.cached_backend(_be(method="hf"), tmp_path)
    with contextlib.redirect_stdout(io.StringIO()):
        c.optimise(S0)
    assert c.cache_stats()["optimise"]["read"] == 0


def test_tally_line_counts_minimum_searches():
    t0 = QC.tally()
    t1 = copy.deepcopy(t0)
    t1["hessian"]["read"] += 7
    t1["optimise"]["read"] += 1
    assert QC.tally_line(t0, t1) == "7 of 7 Hessians and 1 of 1 minimum searches read from output.cache_dir"
    t1["gradient"]["computed"] += 2
    assert QC.tally_line(t0, t1) == ("7 of 7 Hessians, 0 of 2 gradients and 1 of 1 minimum searches read "
                                     "from output.cache_dir; the rest computed")


# ── the environment (D-475) ──────────────────────────────────────────────────

# Checks that compute on two threads run in a fresh process (_in_child):
# pyscf's OpenMP keeps a second thread alive after a two-thread call, and a
# later test that forks would fork a multi-threaded process (the hang T-42
# saw; Python warns "use of fork() may lead to deadlocks").

def _in_child(check, tmp_path):
    import os
    import subprocess
    code = ("import sys; sys.path.insert(0, sys.argv[1]); import test_quantum_cache as T; "
            "r = getattr(T, sys.argv[2])(T.Path(sys.argv[3])); print('SKIP:' + r if r else 'CHECK OK')")
    out = subprocess.run([sys.executable, "-B", "-c", code, str(Path(__file__).resolve().parent), check,
                          str(tmp_path)], cwd=_ROOT, capture_output=True, text=True, timeout=500,
                         env=dict(os.environ, OMP_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1"),
                         stdin=subprocess.DEVNULL)
    lines = out.stdout.strip().splitlines()
    assert out.returncode == 0 and lines, out.stdout[-2000:] + out.stderr[-4000:]
    if lines[-1].startswith("SKIP:"):
        pytest.skip(lines[-1][5:])
    assert lines[-1] == "CHECK OK", out.stdout[-2000:]


def _check_other_threads(root):
    with _threads(2):
        _run(QC.cached_backend(_be(), root), ["gA", "hA"])
    with _threads(1):
        plain = _run(_be(), ["gA", "hA"])
        c = QC.cached_backend(_be(), root)
        assert _run(c, ["gA", "hA"]) == plain
        assert _reads(c) == 0
        again = QC.cached_backend(_be(), root)
        assert _run(again, ["gA", "hA"]) == plain
        assert _reads(again) == 2


def _check_batch_other_worker_threads(root):
    with _threads(2):
        # One geometry gets both threads; in a batch of three each worker gets one.
        QC.cached_backend(_be(), root).run_hessians([P["B"]], workers=2)
        plain = _be().run_hessians([P["A"], P["B"], P["C"]], workers=2)
        c = QC.cached_backend(_be(), root)
        got = c.run_hessians([P["A"], P["B"], P["C"]], workers=2)
        one_each = PB._worker_split(3, 2)[1] == 1
    assert c.cache_stats()["hessian_batch"]["read"] == 0
    if one_each:      # a thread per worker: deterministic, so comparable
        assert [np.asarray(r.hessian_bohr).tobytes() for r in got] == \
            [np.asarray(r.hessian_bohr).tobytes() for r in plain]


def _check_whole_batch_other_split(root):
    # Only the miss is asserted: on two threads pyscf's own repeats differ in
    # the last bits (t233/det: three uncached repeats were not equal), so
    # there is no single uncached answer to compare with.
    batch = [P["A"], P["B"], P["C"]]
    with _threads(2):
        QC.cached_backend(_be(), root).run_hessians(batch, workers=2)     # a thread each
        c = QC.cached_backend(_be(), root)
        c.run_hessians(batch, workers=1)                                # one worker, two threads
        assert c.cache_stats()["hessian_batch"] == {"read": 0, "computed": 3, "stored": 3}
        again = QC.cached_backend(_be(), root)
        again.run_hessians(batch, workers=2)
        assert again.cache_stats()["hessian_batch"]["read"] == 3


def _check_partly_stored_batch_own_split(root):
    # On two threads a batch of two or three gives each worker one thread, a
    # batch of one gives its worker both. A and C are stored from a batch of
    # two; computing only B would run it on both threads and store that
    # under the one-thread key. The whole batch, as uncached, keeps it right.
    with _threads(2):
        if not (PB._worker_split(2, 2)[1] == PB._worker_split(3, 2)[1] == 1 and PB._worker_split(1, 2)[1] == 2):
            return "needs two usable CPUs"
        QC.cached_backend(_be(), root).run_hessians([P["A"], P["C"]], workers=2)
        plain = _be().run_hessians([P["A"], P["B"], P["C"]], workers=2)
        got = QC.cached_backend(_be(), root).run_hessians([P["A"], P["B"], P["C"]], workers=2)
    assert [np.asarray(r.hessian_bohr).tobytes() for r in got] == \
        [np.asarray(r.hessian_bohr).tobytes() for r in plain]
    return None


def test_a_result_computed_on_other_threads_is_not_served(tmp_path):
    _in_child("_check_other_threads", tmp_path)


def test_a_batch_on_other_worker_threads_is_not_served(tmp_path):
    _in_child("_check_batch_other_worker_threads", tmp_path)


def test_a_whole_batch_stored_on_one_split_is_not_served_on_another(tmp_path):
    _in_child("_check_whole_batch_other_split", tmp_path)


def test_a_partly_stored_batch_is_computed_on_its_own_split(tmp_path):
    _in_child("_check_partly_stored_batch_own_split", tmp_path)


def test_the_environment_covers_threads_cpus_and_pyscf_config(monkeypatch):
    be = _be()
    with _threads(1):
        e1 = QC.environment(be)
    with _threads(2):
        e2 = QC.environment(be)
    assert e1 != e2 and e1["backend"]["pyscf_threads"] == 1 and e2["backend"]["pyscf_threads"] == 2
    try:
        import threadpoolctl  # noqa: F401
    except ImportError:
        assert e1["machine"]["threadpools"] is None
    else:   # it sees the OpenMP threads pyscf set
        assert e1["machine"]["threadpools"] != e2["machine"]["threadpools"]
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "3")
    with _threads(1):
        assert QC.environment(be)["machine"]["thread_env"]["OPENBLAS_NUM_THREADS"] == "3"
        assert QC.environment(be) != e1
    import pyscf.__config__ as cfg
    monkeypatch.setattr(cfg, "MAX_MEMORY", 123, raising=False)
    with _threads(1):
        assert QC.environment(be)["backend"]["pyscf_config"]["MAX_MEMORY"] == 123
    monkeypatch.setattr(QC, "_cpu", lambda: {"arch": "x", "model": "another", "flags": None})
    with _threads(1):
        assert QC.environment(be)["machine"]["cpu"]["model"] == "another"
    # A batch keys the threads its workers get, not this process's.
    with _threads(2):
        assert QC.environment(be, batch_size=1, workers=2)["backend"]["worker_threads"] == 2
        assert QC.environment(be, batch_size=3, workers=2)["backend"]["worker_threads"] == 1


def test_a_change_of_environment_mid_run_is_a_miss(tmp_path, monkeypatch):
    with _threads(1):
        _run(QC.cached_backend(_be(), tmp_path), ["gA"])
        monkeypatch.setattr(QC, "_cpu", lambda: {"arch": "x", "model": "another", "flags": None})
        c = QC.cached_backend(_be(), tmp_path)
        _run(c, ["gA"])
        assert _reads(c) == 0


def test_a_call_that_raises_after_a_hit_keeps_the_held_mean_field(tmp_path):
    bad = W.copy()
    bad[1] = np.nan
    _run(QC.cached_backend(_be(), tmp_path), ["gB", "gA"])

    def go(b):
        out = _run(b, ["gB", "gA"])
        with pytest.raises(Exception):
            b.run_gradient(bad)
        return out + _run(b, ["gA", "hA"])
    assert go(QC.cached_backend(_be(), tmp_path)) == go(_be())


# ── the verifier's cases (each killed a mutant the tests above missed) ──────

def test_a_batch_hit_leaves_the_carried_state_alone(tmp_path):
    plain, got, _, _ = _vs_uncached(tmp_path, [["gB", "HA"]], ["gB", "HA", "gC"])
    assert got == plain


def test_a_tight_held_mean_field_is_rebuilt_tight_and_the_state_says_so(tmp_path):
    plain, got, cb, plain_be = _vs_uncached(tmp_path, [["T", "gA", "t", "gA"]], ["T", "gA", "t", "gA", "hA"])
    assert got == plain
    assert cb.cache_stats()["gradient"]["read"] == 2
    assert _same_state(cb, plain_be)


def test_a_rebuild_is_at_the_held_geometry_not_the_callers(tmp_path):
    plain, got, _, _ = _vs_uncached(tmp_path, [["gA", "hA"]], ["gA", "ga", "ha"])
    assert got == plain


def test_a_rebuild_is_used_once(tmp_path):
    plain, got, cb, _ = _vs_uncached(tmp_path, [["gA"]], ["gA", "gB", "gA"])
    assert cb.cache_stats()["gradient"]["read"] == 1
    assert got == plain


def test_an_mp2_hessian_after_a_hit_starts_clean(tmp_path):
    plain, got, cb, _ = _vs_uncached(tmp_path, [["gA"]], ["gA", "hA"], method="mp2", basis="sto-3g")
    assert cb.cache_stats()["hessian"]["computed"] == 1
    assert got == plain


def test_the_state_after_a_rebuild_equals_the_uncached_state(tmp_path):
    plain, got, cb, plain_be = _vs_uncached(tmp_path, [["gA", "hA"]], ["gA", "hA", "gA"])
    assert got == plain
    assert _same_state(cb, plain_be)


def test_a_hit_drops_the_mean_field_an_earlier_computed_call_held(tmp_path):
    _run(QC.cached_backend(_be(), tmp_path), ["gB", "gA"])
    gb = np.ascontiguousarray(P["B"], dtype="<f8").tobytes()
    for f in _files(tmp_path):          # forget gB, keep gA
        with np.load(f) as z:
            drop = np.array(z["coords"]).tobytes() == gb
        if drop:
            f.unlink()
    plain = _run(_be(), ["gB", "gA", "gB"])
    c = QC.cached_backend(_be(), tmp_path)
    assert _run(c, ["gB", "gA", "gB"]) == plain
    assert c.cache_stats()["gradient"]["read"] == 1


def test_a_result_that_is_not_stored_is_not_counted_as_stored(tmp_path):
    from backend.base_backend import GradientResult

    class NaNBackend(PB.PySCFBackend):
        def run_gradient(self, coords_ang):
            return GradientResult(energy=float("nan"), gradient_bohr=np.zeros(9))
    c = QC.cached_backend(NaNBackend(elems=["O", "H", "H"], method="hf", basis="sto-3g"), tmp_path)
    c.run_gradient(W)
    assert c.cache_stats()["gradient"] == {"read": 0, "computed": 1, "stored": 0}


def test_tally_counts_batch_reads():
    t0 = QC.tally()
    t1 = copy.deepcopy(t0)
    t1["hessian_batch"]["read"] += 3
    assert QC.tally_line(t0, t1) == "3 of 3 Hessians read from output.cache_dir"


def test_a_file_is_put_in_place_by_os_replace(tmp_path, monkeypatch):
    calls = []
    real = QC.os.replace
    monkeypatch.setattr(QC.os, "replace", lambda s, d: (calls.append((s, d)), real(s, d)))
    where = QC.QuantumCallCache(tmp_path).store("k" * 64, "gradient", {}, {}, W, -1.0, np.zeros(9))
    assert len(calls) == 1 and Path(calls[0][1]) == where and str(calls[0][0]).endswith(".npz.tmp")


@pytest.mark.parametrize("what", ["coords", "gradient_shape", "energy_shape"])
def test_a_consistent_but_foreign_payload_is_a_miss(tmp_path, what):
    import json
    QC.cached_backend(_be(), tmp_path).run_hessian(W)
    (path,) = _files(tmp_path)
    with np.load(path, allow_pickle=False) as z:
        d = {k: np.array(z[k]) for k in z.files}
    h = json.loads(str(d["header"][()]))
    if what == "coords":
        d["coords"] = d["coords"] + 1e-3
    elif what == "gradient_shape":
        d["gradient"] = d["gradient"][:6]
    else:
        d["energy"] = np.asarray([float(d["energy"])])
    h["payload_sha256"] = QC._payload_digest({k: v for k, v in d.items() if k != "header"})
    d["header"] = np.array(json.dumps(h, sort_keys=True))
    with open(path, "wb") as fh:
        np.savez(fh, **d)
    c = QC.cached_backend(_be(), tmp_path)
    c.run_hessian(W)
    assert c.cache_stats()["hessian"]["read"] == 0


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


def test_translate_says_which_backends_the_cache_covers(tmp_path):
    from runner.run_generic import translate_config

    cfg = _cfg()
    cfg["output"] = {"cache_dir": str(tmp_path / "qc")}
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        translate_config(copy.deepcopy(cfg))
    assert "the analytic_water backend's Hessians, gradients and minimum searches are not cached" in buf.getvalue()
    cfg["quantum"] = {"backend": "pyscf_hf", "method": "HF", "basis": "STO-3G"}
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        translate_config(cfg)
    assert "(Hessians, gradients and minimum searches read when computed before with the same inputs)" in buf.getvalue()


def test_the_run_log_says_what_was_read(tmp_path):
    import os
    import subprocess

    cfg = _cfg()
    cfg["quantum"] = {"backend": "pyscf_hf", "method": "HF", "basis": "STO-3G"}
    cfg["preset"] = "FAST_DEBUG"
    cfg["output"] = {"root": str(tmp_path / "runs"), "cache_dir": str(tmp_path / "qc")}
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg))
    env = dict(os.environ, OMP_NUM_THREADS="1")
    outs = [subprocess.run([sys.executable, "-B", "cli.py", "run", str(path)], cwd=_ROOT, env=env,
                           capture_output=True, text=True, timeout=500, stdin=subprocess.DEVNULL)
            for _ in range(2)]
    assert all(o.returncode == 0 for o in outs), outs[-1].stderr[-2000:]
    first, second = outs[0].stdout, outs[1].stdout
    assert "[multistart] held corrections: 0 of" in first
    held = [ln for ln in second.splitlines() if ln.startswith("[multistart] held corrections: ")]
    assert len(held) == 1 and "read from output.cache_dir" in held[0] and "the rest computed" not in held[0]
    assert "1 of 1 minimum searches" in held[0]
    start = [ln for ln in second.splitlines() if ln.startswith("[multistart] start 1: ")]
    assert len(start) == 1 and "read from output.cache_dir" in start[0]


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


def test_zz_this_file_leaves_the_process_with_no_more_threads_than_it_found():
    # Runs last (file order): a later test that forks must not fork a
    # multi-threaded process because of this file.
    now = _process_threads()
    if now is None or not _THREADS_FOUND or _THREADS_FOUND[0] is None:
        pytest.skip("no /proc/self/task here")
    assert now <= _THREADS_FOUND[0]

