"""Opt-in disk cache for quantum results: Hessians, gradients and minimum
searches (D-473, D-476).

WHY. ``quantize uncertainty`` after ``quantize run`` repeats the run's quantum
work before it adds anything: the held corrections (the minimum, its Hessian,
the cubic field's displaced Hessians) and the whole multistart. A re-run of
the same config repeats all of it too. On a ring at B3LYP that is hours. With
``output.cache_dir`` set, every Hessian and gradient the fit-level and
correction-level backends compute, and the held corrections' minimum search
(its answer, record and printed warnings), is written to disk and read back
when the same calculation comes round again. Without the key nothing is read or
written.

WHAT MAKES A HIT, and why each part is in the key. A result is a function of
the geometry, of every setting the backend holds, and of the code and
libraries that compute it. So the key is a sha256 over:

  * the call (``gradient``, ``hessian``, ``hessian_batch``): run_hessians
    starts every SCF from the backend's current density and leaves the
    backend as it was, run_hessian chains its guess, so their results agree
    to SCF convergence, not to the last bit, and they are kept apart;
  * the geometry, as its exact float64 bytes and shape: no rounding, so a
    neighbouring point never borrows a Hessian (the benchmark's
    spectral/hessian_cache.py rounds to 1e-9 A; this does not);
  * the backend's carried state at the start of the call (below);
  * every attribute of the backend that it does not declare as state, as
    JSON (method, basis, charge, spin, frozen core, SCF tolerance, the tight
    flag the finite-difference Hessian raises, ...). A backend lists its
    state in ``CACHE_STATE_ATTRS``; one that lists none is not cached at all
    (ORCA, psi4), and an attribute that cannot be written as JSON turns the
    cache off for that backend rather than being left out of the key;
  * the sha256 of the backend class's module, of every file in its
    ``CACHE_CODE_FILES`` and of base_backend.py, and the python, numpy,
    scipy and pyscf versions, so edited code or an upgraded library misses;
  * the environment (D-475): the processor, the CPUs this process may use,
    the thread variables, the maths libraries' threads and kernels (with
    threadpoolctl, when installed), and the backend's own (pyscf: its
    OpenMP threads, or a batch worker's, and its configuration). Threads
    change the order of additions, so a result computed on 2 threads is not
    the one 1 thread computes (water's Hessian moved by up to 1.4e-12).
    On one thread pyscf repeats itself bit for bit; on more it does not
    even uncached (three repeats of water at 2 threads differed), so the
    bit-for-bit claim below is for one thread, and on more a hit is one
    run's answer among those that differ in the last bits.

THE CARRIED STATE. The pyscf backend starts each SCF from the density it
last converged and reuses its mean field for a second call at the same
geometry, so what a call returns depends on what came before it. A backend
that carries state says so with ``cache_state()`` (arrays; for pyscf the
guess and the held mean field's origin) and ``restore_cache_state()``. The
state at the start of a call is part of its key, and a hit restores the
state the call left: so a hit is always the result this backend would have
computed here, a cached run returns what an uncached one would, bit for bit,
and a run that leaves a cached run's path computes its next call from the
same state an uncached run would hold. (The guess alone, untagged, moved the
next gradient by 2e-15 Ha/bohr; no guess, by 1e-7.)

VERIFIED ON READ. Each file carries its key, call, settings, software,
geometry and a sha256 of its arrays; a load checks all of them, the arrays'
shapes and that every number is finite. A damaged, half-written or foreign
file is a miss and is replaced. The digest guards against accidents, not
intent: whoever can write the folder can forge an entry, as they can edit
the config, so keep the folder as private as the run's other inputs.

NOT COVERED. pyscf picks some block sizes from the memory still free, so a
process close to its MAX_MEMORY can differ in the last bits; uncached runs
already differ the same way between such processes.

WRITES ARE ATOMIC (a temporary file, fsync, os.replace), and a cache that
cannot be written costs only the reuse: the result just computed is returned
and the run goes on, with one warning.
"""

from __future__ import annotations

import contextlib
import hashlib
import inspect
import io
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

SCHEMA = "quantize-quantum-call-1"
CALLS = ("gradient", "hessian", "hessian_batch", "optimise")


def _file_digest(path) -> str:
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except (OSError, TypeError):
        return "unknown"


def software(inner) -> dict:
    """What computes the results: the code files' digests and the library
    versions."""
    from importlib import metadata

    cls = type(inner)
    files = {}
    try:
        files["backend_module"] = _file_digest(inspect.getsourcefile(cls))
    except TypeError:
        files["backend_module"] = "unknown"
    from backend import base_backend

    files["base_backend"] = _file_digest(inspect.getsourcefile(base_backend))
    for f in getattr(cls, "CACHE_CODE_FILES", ()) or ():
        files[Path(str(f)).name] = _file_digest(f)
    out = {"files": files, "python": sys.version.split()[0]}
    for lib in ("numpy", "scipy", "pyscf"):
        try:
            out[lib] = metadata.version(lib)
        except metadata.PackageNotFoundError:
            out[lib] = None
    return out


def settings(inner):
    """Every attribute of ``inner`` that is not declared state, or None when
    the backend declares no state or one of its settings is not JSON."""
    state = getattr(type(inner), "CACHE_STATE_ATTRS", None)
    if not state:
        return None
    out = {}
    for k, v in sorted(vars(inner).items()):
        if k in state:
            continue
        try:
            json.dumps(v, sort_keys=True, allow_nan=False)
        except (TypeError, ValueError):
            return None
        out[k] = v
    return out


_CPU = None


def _cpu() -> dict:
    """The processor: its model and instruction-set flags, which choose the
    BLAS kernels and numpy's SIMD loops (Linux /proc/cpuinfo; elsewhere what
    platform reports). Read once per process."""
    global _CPU
    if _CPU is None:
        import platform
        model = flags = None
        try:
            with open("/proc/cpuinfo", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    name, _, value = line.partition(":")
                    name = name.strip()
                    if name == "model name" and model is None:
                        model = value.strip()
                    elif name in ("flags", "Features") and flags is None:
                        flags = hashlib.sha256(" ".join(sorted(value.split())).encode()).hexdigest()
                    if model is not None and flags is not None:
                        break
        except OSError:
            pass
        _CPU = {"arch": platform.machine(), "model": model or platform.processor() or None, "flags": flags}
    return dict(_CPU)


def _usable_cpus() -> int:
    fn = getattr(os, "process_cpu_count", None)
    if fn is not None:
        return int(fn() or 1)
    try:
        return len(os.sched_getaffinity(0)) or 1
    except AttributeError:
        return int(os.cpu_count() or 1)


def _threadpools():
    """The BLAS and OpenMP libraries loaded, with their versions, threads and
    the kernel set each chose, when threadpoolctl is installed (it is not
    required); None otherwise, and the thread variables stand in."""
    try:
        from threadpoolctl import threadpool_info
        info = threadpool_info()
    except Exception:  # noqa: BLE001 — absent or failing: keyed as None
        return None
    rows = [[d.get("internal_api"), d.get("version"), d.get("num_threads"), d.get("architecture"),
             Path(str(d.get("filepath") or "")).name] for d in info]
    return sorted(rows, key=lambda r: json.dumps(r, default=str))


def machine() -> dict:
    """What on this machine changes a quantum result's last bits, for the
    key (D-475): the processor, the CPUs this process may use, the thread
    variables and the loaded maths libraries' threads and kernels. Read on
    every call: threads can change within a run."""
    return {"cpu": _cpu(), "cpus": _usable_cpus(),
            "thread_env": {k: os.environ.get(k) for k in
                           ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
            "threadpools": _threadpools()}


def environment(inner, batch_size=None, workers=None) -> dict:
    """The machine's part and the backend's (its cache_environment, where it
    has one) of what changes a result besides its inputs. For a batch of
    ``batch_size`` over ``workers``, the batch's own."""
    env = {"machine": machine()}
    fn = getattr(inner, "cache_environment", None)
    if callable(fn):
        env["backend"] = fn(batch_size=batch_size, workers=workers)
    elif batch_size is not None:
        env["batch"] = [int(batch_size), int(workers)]
    return json.loads(json.dumps(env, sort_keys=True, default=repr))


def _coords(coords_ang) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(coords_ang, dtype=float), dtype="<f8")


def _arrays_digest(arrays) -> str:
    """sha256 over named arrays (exact float64 bytes and shapes), or of
    "none" for None."""
    h = hashlib.sha256()
    if arrays is None:
        h.update(b"none")
        return h.hexdigest()
    for name in sorted(arrays):
        a = np.ascontiguousarray(arrays[name], dtype="<f8")
        h.update(name.encode())
        h.update(b"\x00")
        h.update(repr(tuple(a.shape)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def call_key(call: str, sets: dict, soft: dict, coords_ang, state=None) -> str:
    """sha256 of one calculation: the call, settings, software, the exact
    geometry and the backend's carried state at the start of the call."""
    if call not in CALLS:
        raise ValueError(f"unknown quantum call {call!r}")
    x = _coords(coords_ang)
    h = hashlib.sha256()
    for part in (SCHEMA, call, json.dumps(sets, sort_keys=True), json.dumps(soft, sort_keys=True),
                 repr(tuple(x.shape)), _arrays_digest(state)):
        h.update(part.encode())
        h.update(b"\x00")
    h.update(x.tobytes())
    return h.hexdigest()


_payload_digest = _arrays_digest


def _result_digest(result) -> str:
    return hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()


def _state_of(arrays: dict):
    return {n[len("state_"):]: arrays[n] for n in arrays if n.startswith("state_")}


class QuantumCallCache:
    """Files under ``<root>/quantum/<key[:2]>/<key>.npz``."""

    def __init__(self, root):
        self.root = Path(root)

    def path_for(self, key: str) -> Path:
        return self.root / "quantum" / key[:2] / f"{key}.npz"

    def load(self, key: str, call: str, sets: dict, soft: dict, coords_ang):
        """The stored arrays, or ``(None, reason)``: reason is None for an
        absent file and says why a present one was rejected."""
        path = self.path_for(key)
        if not path.exists():
            return None, None
        try:
            with np.load(path, allow_pickle=False) as z:
                header = json.loads(str(z["header"][()]))
                arrays = {n: np.array(z[n], dtype=float) for n in z.files if n != "header"}
        except Exception as exc:  # noqa: BLE001 - any unreadable file is a miss
            return None, f"unreadable ({type(exc).__name__})"
        x = _coords(coords_ang)
        n3 = x.size
        hess = arrays.get("hessian")
        state = _state_of(arrays)
        if not isinstance(header, dict):
            return None, "rejected (it does not match this calculation or is damaged)"
        # The state the call left: a list of its arrays' names (possibly
        # empty: a fresh state), or None for a call that leaves the backend
        # as it was (hessian_batch, or a backend that carries none).
        names = header.get("state")
        checks = [
            header.get("schema") == SCHEMA, header.get("key") == key, header.get("call") == call,
            json.dumps(header.get("settings"), sort_keys=True) == json.dumps(sets, sort_keys=True),
            json.dumps(header.get("software"), sort_keys=True) == json.dumps(soft, sort_keys=True),
            header.get("payload_sha256") == _payload_digest(arrays),
            (names is None and not state) or (isinstance(names, list) and names == sorted(state)),
            "coords" in arrays and arrays["coords"].shape == x.shape
            and _coords(arrays["coords"]).tobytes() == x.tobytes(),
            all(bool(np.all(np.isfinite(a))) for a in arrays.values()),
        ]
        if call == "optimise":
            # A minimum search: the answer, and in the header what the search
            # recorded (last_optimise) and printed, under their own digest.
            result = header.get("result")
            ans = arrays.get("answer")
            checks += [
                set(arrays) <= {"coords", "answer"} | {f"state_{n}" for n in state},
                ans is not None and ans.shape == x.shape,
                isinstance(result, dict) and set(result) == {"record", "printed"}
                and isinstance(result["printed"], str)
                and (result["record"] is None or (isinstance(result["record"], list) and all(
                    isinstance(kv, list) and len(kv) == 2 and isinstance(kv[0], str)
                    for kv in result["record"]))),
                header.get("result_sha256") == _result_digest(result),
            ]
        else:
            checks += [
                set(arrays) <= {"coords", "energy", "gradient", "hessian"} | {f"state_{n}" for n in state},
                "energy" in arrays and arrays["energy"].shape == (),
                "gradient" in arrays and arrays["gradient"].shape == (n3,),
                (hess is None) if call == "gradient" else (hess is not None and hess.shape == (n3, n3)),
            ]
        if not all(checks):
            return None, "rejected (it does not match this calculation or is damaged)"
        arrays["state"] = None if names is None else state
        if call == "optimise":
            arrays["result"] = header["result"]
        return arrays, None

    def store(self, key: str, call: str, sets: dict, soft: dict, coords_ang, energy=None, gradient=None,
              hessian=None, state=None, answer=None, result=None):
        """Write one result and the state the call left (None: the call
        leaves the backend as it was) atomically; returns the path, or None
        when a number is not finite (nothing stored). A minimum search
        ("optimise") stores its ``answer`` and ``result`` (what it recorded
        and printed) instead of an energy and gradient. OSError propagates."""
        arrays = {"coords": _coords(coords_ang)}
        if call == "optimise":
            arrays["answer"] = np.asarray(answer, dtype=float)
        else:
            arrays["energy"] = np.asarray(float(energy))
            arrays["gradient"] = np.asarray(gradient, dtype=float).ravel()
        if hessian is not None:
            arrays["hessian"] = np.asarray(hessian, dtype=float)
        for n, a in (state or {}).items():
            arrays[f"state_{n}"] = np.asarray(a, dtype=float)
        if not all(bool(np.all(np.isfinite(a))) for a in arrays.values()):
            return None
        header = {"schema": SCHEMA, "key": key, "call": call, "settings": sets, "software": soft,
                  "payload_sha256": _payload_digest(arrays),
                  "state": None if state is None else sorted(state)}
        if call == "optimise":
            header["result"] = result
            header["result_sha256"] = _result_digest(result)
        buf = io.BytesIO()
        np.savez(buf, header=np.array(json.dumps(header, sort_keys=True)), **arrays)
        path = self.path_for(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".npz.tmp")
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(buf.getvalue())
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, path)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
        return path


#: This process's reads and computations through every CachedBackend, per
#: call: what a run reports (tally_line). Per process because the starts run
#: in worker processes.
_TALLY = {c: {"read": 0, "computed": 0, "stored": 0} for c in CALLS}


def tally() -> dict:
    return {c: dict(v) for c, v in _TALLY.items()}


def tally_line(before: dict, after: dict):
    """'N of M Hessians, K of L gradients and J of I minimum searches read
    from output.cache_dir' between two tallies (a kind with none left out),
    or None when nothing went through the cache."""
    d = {c: {k: after[c][k] - before[c][k] for k in after[c]} for c in CALLS}
    hr = d["hessian"]["read"] + d["hessian_batch"]["read"]
    hn = hr + d["hessian"]["computed"] + d["hessian_batch"]["computed"]
    gr, gn = d["gradient"]["read"], d["gradient"]["read"] + d["gradient"]["computed"]
    orr, on = d["optimise"]["read"], d["optimise"]["read"] + d["optimise"]["computed"]
    if hn + gn + on == 0:
        return None
    parts = [f"{r} of {n} {what}" for r, n, what in
             ((hr, hn, "Hessians"), (gr, gn, "gradients"), (orr, on, "minimum searches")) if n]
    rest = "; the rest computed" if hr + gr + orr < hn + gn + on else ""
    said = parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]
    return said + " read from output.cache_dir" + rest


def _count(stats, call, what):
    stats[call][what] += 1
    _TALLY[call][what] += 1


class _Tee(io.TextIOBase):
    """Writes through to ``out`` and keeps a copy: what a minimum search
    printed, replayed on a hit."""

    def __init__(self, out):
        super().__init__()
        self._out = out
        self._buf = io.StringIO()

    def write(self, s):
        self._buf.write(s)
        return self._out.write(s)

    def flush(self):
        self._out.flush()

    def fileno(self):
        return self._out.fileno()

    def text(self) -> str:
        return self._buf.getvalue()


class CachedBackend:
    """A backend whose gradients and Hessians go through a QuantumCallCache.

    Forwards everything else to the backend it wraps (optimise, run_rovib,
    method, basis, ...), and attribute writes too, so it can stand wherever
    that backend stood. Build it with :func:`cached_backend`.
    """

    _OWN = ("_inner", "_qcache", "_qsoft", "_qstats", "_qwarned")

    def __init__(self, inner, cache: QuantumCallCache, soft: dict):
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "_qcache", cache)
        object.__setattr__(self, "_qsoft", soft)
        object.__setattr__(self, "_qstats", {c: {"read": 0, "computed": 0, "stored": 0} for c in CALLS})
        object.__setattr__(self, "_qwarned", False)

    def __getattr__(self, name):
        if name in CachedBackend._OWN:
            raise AttributeError(name)
        if name == "optimise":
            # Offered only when the backend has one: callers ask with
            # getattr(backend, "optimise", None).
            if callable(getattr(self._inner, "optimise", None)):
                return self._cached_optimise
            raise AttributeError(name)
        return getattr(self._inner, name)

    def __setattr__(self, name, value):
        if name in CachedBackend._OWN:
            object.__setattr__(self, name, value)
        else:
            setattr(self._inner, name, value)

    def cache_stats(self) -> dict:
        return {c: dict(v) for c, v in self._qstats.items()}

    # ── internals ────────────────────────────────────────────────────────

    def _state(self):
        fn = getattr(self._inner, "cache_state", None)
        return fn() if callable(fn) else None

    def _lookup(self, call, coords_ang, env=None):
        """(key, settings, software, the stored arrays or None). The software
        record carries the environment too (D-475): the machine's and the
        backend's, read now unless a batch passes its own."""
        sets = settings(self._inner)
        if sets is None:
            return None, None, None, None
        soft = dict(self._qsoft, environment=environment(self._inner) if env is None else env)
        key = call_key(call, sets, soft, coords_ang, self._state())
        arrays, _ = self._qcache.load(key, call, sets, soft, coords_ang)
        return key, sets, soft, arrays

    def _store(self, key, call, sets, soft, coords_ang, result, state):
        try:
            where = self._qcache.store(key, call, sets, soft, coords_ang, result.energy,
                                       result.gradient_bohr,
                                       hessian=getattr(result, "hessian_bohr", None) if call != "gradient" else None,
                                       state=state)
        except OSError as exc:
            self._warn_unwritable(exc)
            return
        if where is not None:
            _count(self._qstats, call, "stored")

    def _warn_unwritable(self, exc):
        if not self._qwarned:
            print(f"[cache] WARNING: quantum results cannot be stored in output.cache_dir "
                  f"({type(exc).__name__}: {exc}); this run computes them as usual.", flush=True)
            object.__setattr__(self, "_qwarned", True)

    def _result(self, call, arrays):
        from backend.base_backend import GradientResult, HessianResult

        if call == "gradient":
            return GradientResult(energy=float(arrays["energy"]), gradient_bohr=np.array(arrays["gradient"]))
        return HessianResult(energy=float(arrays["energy"]), gradient_bohr=np.array(arrays["gradient"]),
                             hessian_bohr=np.array(arrays["hessian"]))

    def _call(self, call, coords_ang, compute):
        key, sets, soft, arrays = self._lookup(call, coords_ang)
        if arrays is not None:
            restore = getattr(self._inner, "restore_cache_state", None)
            if callable(restore):
                restore(arrays["state"])
            _count(self._qstats, call, "read")
            return self._result(call, arrays)
        result = compute()
        _count(self._qstats, call, "computed")
        if key is not None:
            self._store(key, call, sets, soft, coords_ang, result, self._state())
        return result

    # ── the cached calls ─────────────────────────────────────────────────

    def _cached_optimise(self, coords_ang, *args, **kwargs):
        """The backend's own minimum search, cached (D-476): keyed like a
        gradient plus the search's arguments as its signature binds them;
        the file keeps the answer, the backend's last_optimise record and
        what the search printed, so a hit sets the record and prints the same
        warnings. An argument that is not JSON, or a record that is not,
        leaves the search uncached."""
        fn = self._inner.optimise
        try:
            sig = inspect.signature(fn)
            bound = sig.bind(coords_ang, *args, **kwargs)
            bound.apply_defaults()
            first = next(iter(sig.parameters))
            call_args = {k: v for k, v in bound.arguments.items() if k != first}
            if json.loads(json.dumps(call_args)) != call_args:
                raise TypeError("arguments change through JSON")
        except (TypeError, ValueError):
            return fn(coords_ang, *args, **kwargs)
        sets = settings(self._inner)
        if sets is None:
            return fn(coords_ang, *args, **kwargs)
        sets = dict(sets, **{"(optimise arguments)": call_args})
        soft = dict(self._qsoft, environment=environment(self._inner))
        key = call_key("optimise", sets, soft, coords_ang, self._state())
        arrays, _ = self._qcache.load(key, "optimise", sets, soft, coords_ang)
        if arrays is not None:
            restore = getattr(self._inner, "restore_cache_state", None)
            if callable(restore):
                restore(arrays["state"])
            rec = arrays["result"]["record"]     # [key, value] pairs, in the record's order
            setattr(self._inner, "last_optimise", None if rec is None else {k: v for k, v in rec})
            if arrays["result"]["printed"]:
                sys.stdout.write(arrays["result"]["printed"])
                sys.stdout.flush()
            _count(self._qstats, "optimise", "read")
            return np.array(arrays["answer"])
        tee = _Tee(sys.stdout)
        with contextlib.redirect_stdout(tee):
            answer = fn(coords_ang, *args, **kwargs)
        _count(self._qstats, "optimise", "computed")
        rec = getattr(self._inner, "last_optimise", None)
        try:
            if rec is not None:
                # Pairs keep the record's order (the header is written with
                # sorted keys); stored only when JSON gives it back as it is.
                pairs = json.loads(json.dumps([[k, v] for k, v in rec.items()]))
                if {k: v for k, v in pairs} != rec or [k for k, _ in pairs] != list(rec):
                    return answer
                rec = pairs
        except (AttributeError, TypeError, ValueError):
            return answer
        try:
            where = self._qcache.store(key, "optimise", sets, soft, coords_ang, state=self._state(),
                                       answer=answer, result={"record": rec, "printed": tee.text()})
        except OSError as exc:
            self._warn_unwritable(exc)
            return answer
        if where is not None:
            _count(self._qstats, "optimise", "stored")
        return answer

    def run_gradient(self, coords_ang):
        return self._call("gradient", coords_ang, lambda: self._inner.run_gradient(coords_ang))

    def run_hessian(self, coords_ang):
        return self._call("hessian", coords_ang, lambda: self._inner.run_hessian(coords_ang))


class CachedBatchBackend(CachedBackend):
    """CachedBackend for a backend that computes several Hessians at once."""

    def run_hessians(self, coords_list, workers: int = 2) -> list:
        """Read when every geometry is stored; otherwise compute the whole
        batch, as an uncached run does: the threads each worker gets depend
        on the batch's length (D-475), so its misses alone would run on
        other threads and change in the last bits. run_hessians leaves the
        backend's state as it was: nothing to restore."""
        coords_list = list(coords_list)
        env = environment(self._inner, batch_size=len(coords_list), workers=workers)
        found = [self._lookup("hessian_batch", c, env) for c in coords_list]
        if found and all(f[3] is not None for f in found):
            for _ in found:
                _count(self._qstats, "hessian_batch", "read")
            return [self._result("hessian_batch", f[3]) for f in found]
        done = list(self._inner.run_hessians(coords_list, workers=workers))
        for (key, sets, soft, _), c, res in zip(found, coords_list, done):
            _count(self._qstats, "hessian_batch", "computed")
            if key is not None:
                self._store(key, "hessian_batch", sets, soft, c, res, None)
        return done


def cached_backend(inner, root):
    """``inner`` wrapped in a disk cache under ``root``, or ``inner`` itself
    when it cannot be cached (it declares no state, a setting is not JSON) or
    is already wrapped."""
    if inner is None or isinstance(inner, CachedBackend) or settings(inner) is None:
        return inner
    cls = CachedBatchBackend if callable(getattr(type(inner), "run_hessians", None)) else CachedBackend
    return cls(inner, QuantumCallCache(Path(str(root)).expanduser()), software(inner))
