"""On-disk cache for the ``bond_targets: mp2`` reference minimum (B3(d), D-471).

WHY. With ``bond_targets: mp2`` every run optimises the molecule at
MP2(fc)/cc-pVTZ before the fit (bond_offset_tilt.reference_minimum: 4-7
gradients, up to about an hour on a ring), and ``quantize uncertainty`` on the
same config optimises it again. Nothing kept it, so a re-run paid for it every
time. Opt-in: only a config that sets ``output.cache_dir`` reads or writes
here; without it nothing changes.

WHAT MAKES A HIT. The search is deterministic given its inputs, so the key is
a sha256 over every one of them, EXACTLY (no rounding):

  * the reference level and backend settings (the tag make_reference_backend
    puts on the backend: backend name and class, method, basis, frozen core,
    SCF tolerance, charge, multiplicity);
  * the code that computes it: the source file of the search (its module,
    so the helpers it calls are covered too) and of the backend class's
    module, and the pyscf and numpy versions, so an edited search or helper,
    an edited backend or an upgraded library misses instead of returning the
    old code's answer;
  * the elements, the start coordinates, the start Hessian and the symmetry
    projector the search is restricted to (or none);
  * the search settings (gradient tolerance, iteration cap, step cap).

A hit therefore returns what the search returns from those inputs, bit for
bit. A start that differs in its last bit misses: the cost of a miss is one
search, while reusing an answer from a different start would make a run's
answer depend on what the cache happened to hold.

VERIFIED ON READ, NOT TRUSTED. The file carries its key, tag, elements and
settings and a sha256 of its result; a load checks them against the request,
the result against its digest, and the result's shape before returning
anything. A corrupt, truncated, edited or foreign file is a miss.

CONVERGED ONLY. A search that did not converge (or failed) is not stored: the
run falls back to the class offsets, and a later run searches again.

WRITES ARE ATOMIC: a temporary file in the same directory, then a rename, as
hessian_cache.py does.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import tempfile
from pathlib import Path

import numpy as np

SCHEMA = "quantize-reference-minimum-1"


def _module_digest(obj) -> str:
    """sha256 of the source file that defines ``obj`` (a function or a
    class): the whole module, so helpers it calls are covered; "unknown" when
    it cannot be read."""
    try:
        path = inspect.getsourcefile(obj)
        data = Path(path).read_bytes() if path else None
    except (OSError, TypeError):
        data = None
    return hashlib.sha256(data).hexdigest() if data is not None else "unknown"


def software(search_fn, backend) -> dict:
    """What computes the minimum: the search's module source, the backend
    class's module source, and the library versions."""
    from importlib import metadata

    out = {"search": _module_digest(search_fn), "backend_module": _module_digest(type(backend))}
    for pkg in ("pyscf", "numpy"):
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            out[pkg] = None
    return out


def _result_digest(result: dict) -> str:
    return hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()


def _array_bytes(a) -> bytes:
    a = np.ascontiguousarray(np.asarray(a, dtype="<f8"))
    return repr(a.shape).encode() + b"\x00" + a.tobytes()


def cache_key(tag: dict, software_info: dict, elements, x0_ang, hess0_bohr, sym_projection,
              settings: dict) -> str:
    """Hex digest of every input of one reference-minimum search, exactly."""
    h = hashlib.sha256()
    for part in (SCHEMA, json.dumps(tag, sort_keys=True), json.dumps(software_info, sort_keys=True),
                 "|".join(str(e).strip().capitalize() for e in elements),
                 json.dumps(settings, sort_keys=True)):
        h.update(str(part).encode())
        h.update(b"\x00")
    h.update(_array_bytes(x0_ang))
    h.update(_array_bytes(hess0_bohr))
    h.update(b"none" if sym_projection is None else _array_bytes(sym_projection))
    return h.hexdigest()


class ReferenceMinimumCache:
    """Disk store for reference minima under ``root/reference_minimum``."""

    def __init__(self, root):
        self.root = Path(root).expanduser()
        self.rejected = 0

    def path_for(self, key: str) -> Path:
        return self.root / "reference_minimum" / f"{key}.json"

    def load(self, key: str, tag: dict, elements, settings: dict):
        """The stored search result for ``key``, or None (a miss). Checks the
        file against the request before trusting it."""
        path = self.path_for(key)
        if not path.is_file():
            return None
        elems = [str(e).strip().capitalize() for e in elements]
        try:
            stored = json.loads(path.read_text(encoding="utf-8"))
            ok = (stored.get("schema") == SCHEMA and stored.get("key") == key
                  and stored.get("tag") == json.loads(json.dumps(tag))
                  and stored.get("elements") == elems
                  and stored.get("settings") == json.loads(json.dumps(settings)))
            res = stored["result"]
            ok = ok and stored.get("result_sha256") == _result_digest(res)
            coords = np.asarray(res["coords_ang"], dtype=float)
            ok = ok and coords.shape == (len(elems), 3) and bool(np.all(np.isfinite(coords)))
            ok = ok and res.get("converged") is True
            out = {"coords_ang": coords, "energy": float(res["energy"]),
                   "gradient_calls": int(res["gradient_calls"]), "iterations": int(res["iterations"]),
                   "max_gradient_ha_per_ang": float(res["max_gradient_ha_per_ang"]),
                   "converged": True, "seconds": float(res["seconds"])}
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            ok = False
        if not ok:
            self.rejected += 1
            return None
        return out

    def store(self, key: str, tag: dict, elements, settings: dict, result: dict) -> Path | None:
        """Write a converged result atomically; returns its path (None when
        the result did not converge, which is never stored)."""
        if not result.get("converged"):
            return None
        path = self.path_for(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        res = {"coords_ang": np.asarray(result["coords_ang"], dtype=float).tolist(),
               "energy": float(result["energy"]),
               "gradient_calls": int(result["gradient_calls"]),
               "iterations": int(result["iterations"]),
               "max_gradient_ha_per_ang": float(result["max_gradient_ha_per_ang"]),
               "converged": True, "seconds": float(result["seconds"])}
        payload = {
            "schema": SCHEMA, "key": key, "tag": tag,
            "elements": [str(e).strip().capitalize() for e in elements], "settings": settings,
            "result": res, "result_sha256": _result_digest(res),
        }
        fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".json.tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(payload, fh)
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
