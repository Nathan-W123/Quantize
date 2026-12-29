"""The opt-in disk cache for the bond_targets: mp2 reference minimum (B3(d), D-471).

With output.cache_dir set, the MP2(fc)/cc-pVTZ minimum bond_targets: mp2 needs
is read from the cache when every input of the search is bit-identical, and a
converged one is stored; without it nothing changes. The fit level here is the
detuned analytic water surface and the "reference" the analytic one, as in
test_bond_offset_tilt.py, with the level tag make_reference_backend sets.
"""
from __future__ import annotations

import contextlib
import copy
import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_ROOT / ".github"))
sys.path.insert(0, str(_ROOT))

import dev.analytic_water_backend  # noqa: F401,E402  (registers analytic_water)
from backend.quantum import ANG_TO_BOHR  # noqa: E402
from backend.registry import get_backend  # noqa: E402
from backend.spectral import bond_offset_tilt as T  # noqa: E402
from backend.spectral import reference_minimum_cache as RMC  # noqa: E402

WATER = np.array([[0.0, 0.0, 0.0], [0.0, 0.7572, 0.5865], [0.0, -0.7572, 0.5865]])
ELEMS = ["O", "H", "H"]
TAG = {"backend": "analytic_water", "class": "analytic", "method": "mp2", "basis": "cc-pvtz",
       "frozen_core": True, "scf_conv_tol": 1e-10, "charge": 0, "multiplicity": 1}


def _surface_min(name):
    from scipy.optimize import minimize

    be = get_backend(name)(elems=ELEMS)

    def f(flat):
        r = be.run_gradient(flat.reshape(-1, 3))
        return float(r.energy), np.ravel(r.gradient_bohr) * ANG_TO_BOHR

    x = minimize(f, WATER.ravel(), jac=True, method="BFGS", options={"gtol": 1e-11}).x.reshape(-1, 3)
    return be, x, np.asarray(be.run_hessian(x).hessian_bohr, dtype=float)


@pytest.fixture(scope="module")
def fit():
    return _surface_min("analytic_water_detuned")


def _reference(tag=TAG):
    ref = get_backend("analytic_water")(elems=ELEMS)
    if tag is not None:
        ref.reference_level_tag = dict(tag)
    return ref


@pytest.fixture
def searches(monkeypatch):
    """Counts the reference searches actually run."""
    calls = []
    real = T.reference_minimum

    def counted(*a, **k):
        calls.append(1)
        return real(*a, **k)

    monkeypatch.setattr(T, "reference_minimum", counted)
    return calls


def _tilt(fit, cache_dir=None, ref=None, x=None, H=None):
    be, x_fit, H_fit = fit
    with contextlib.redirect_stdout(io.StringIO()) as buf:
        tilt, info = T.setup_tilt(be, ELEMS, x_fit if x is None else x, H_fit if H is None else H,
                                  "nolevel", "nobasis", "auto", table={}, targets="mp2",
                                  reference_backend=_reference() if ref is None else ref,
                                  reference_cache_dir=cache_dir)
    return tilt, info, buf.getvalue()


def _files(root):
    return sorted((Path(root) / "reference_minimum").glob("*.json"))


def test_without_a_cache_dir_nothing_is_read_written_or_reported(fit, searches, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for _ in range(2):
        tilt, info, _ = _tilt(fit)
        assert info["applied"] and "cache" not in info["reference"]
    assert len(searches) == 2 and not list(tmp_path.rglob("*.json"))


def test_a_second_run_reads_the_minimum_and_gets_the_same_tilt(fit, searches, tmp_path):
    t1, i1, out1 = _tilt(fit, tmp_path)
    assert len(searches) == 1 and i1["reference"]["cache"]["status"] == "stored"
    (path,) = _files(tmp_path)
    assert i1["reference"]["cache"]["path"] == str(path)
    assert "optimising it from" in out1
    t2, i2, out2 = _tilt(fit, tmp_path)
    assert len(searches) == 1, "a hit runs no search"
    assert i2["reference"]["cache"] == {"status": "hit", "path": str(path)}
    assert "read from the cache" in out2 and "optimising it from" not in out2
    assert "(when computed; read from the cache)" in out2 and "when computed" not in out1
    # Bit for bit: the stored minimum, the targets and the tilt.
    assert i2["reference"]["coords_ang"] == i1["reference"]["coords_ang"]
    for k in ("energy", "gradient_calls", "max_gradient_ha_per_ang", "converged", "seconds"):
        assert i2["reference"][k] == i1["reference"][k]
    assert [r["target_ang"] for r in i2["bonds"]] == [r["target_ang"] for r in i1["bonds"]]
    assert np.array_equal(t2["tau_ha_per_bohr"], t1["tau_ha_per_bohr"])
    assert t2["pairs"] == t1["pairs"]


def test_any_changed_input_misses(fit, searches, tmp_path, monkeypatch):
    be, x_fit, H_fit = fit
    _tilt(fit, tmp_path)
    assert len(searches) == 1
    # One ulp in one start coordinate, or in one Hessian element: a new search.
    x = x_fit.copy()
    x[1, 2] = np.nextafter(x[1, 2], np.inf)
    _, info, _ = _tilt(fit, tmp_path, x=x)
    assert len(searches) == 2 and info["reference"]["cache"]["status"] == "stored"
    H = H_fit.copy()
    H[0, 0] = np.nextafter(H[0, 0], np.inf)
    _tilt(fit, tmp_path, H=H)
    assert len(searches) == 3
    # Another level setting.
    _tilt(fit, tmp_path, ref=_reference({**TAG, "scf_conv_tol": 1e-9}))
    assert len(searches) == 4
    # Other search settings.
    gtol = T.REFERENCE_GTOL_HA_PER_ANG
    monkeypatch.setattr(T, "REFERENCE_GTOL_HA_PER_ANG", 2 * gtol)
    _tilt(fit, tmp_path)
    assert len(searches) == 5
    assert len(_files(tmp_path)) == 5
    # And the first inputs still hit.
    monkeypatch.setattr(T, "REFERENCE_GTOL_HA_PER_ANG", gtol)
    _, info, _ = _tilt(fit, tmp_path)
    assert len(searches) == 5 and info["reference"]["cache"]["status"] == "hit"


def test_the_key_covers_elements_symmetry_settings_and_software(fit):
    _, x, H = fit
    sw = {"search": "a", "backend_module": "b", "pyscf": "2.0", "numpy": "1.0"}
    st = {"gtol_ha_per_ang": 1e-5, "max_iter": 40, "max_step_ang": 0.05}
    k = RMC.cache_key(TAG, sw, ELEMS, x, H, None, st)
    assert k == RMC.cache_key(dict(TAG), dict(sw), list(ELEMS), x.copy(), H.copy(), None, dict(st))
    P = np.eye(9)
    others = [
        RMC.cache_key(TAG, sw, ["O", "H", "D"], x, H, None, st),
        RMC.cache_key(TAG, sw, ELEMS, x, H, P, st),
        RMC.cache_key(TAG, {**sw, "pyscf": "2.1"}, ELEMS, x, H, None, st),
        RMC.cache_key(TAG, {**sw, "search": "c"}, ELEMS, x, H, None, st),
        RMC.cache_key(TAG, {**sw, "backend_module": "c"}, ELEMS, x, H, None, st),
        RMC.cache_key(TAG, sw, ELEMS, x, H, None, {**st, "max_iter": 41}),
        RMC.cache_key(TAG, sw, ELEMS, x, H, None, {**st, "max_step_ang": 0.04}),
        RMC.cache_key({**TAG, "charge": 1}, sw, ELEMS, x, H, None, st),
        RMC.cache_key(TAG, sw, ELEMS, x.ravel(), H, None, st),     # same numbers, other shape
    ]
    assert len(set(others + [k])) == len(others) + 1


def test_software_digest_is_the_search_and_backend_module_files():
    """Whole module files, so an edit to a helper the search calls
    (_rigid_free_basis) misses too (T-232 verifier)."""
    import hashlib
    import inspect

    ref = _reference()
    sw = RMC.software(T.reference_minimum, ref)
    sha = lambda obj: hashlib.sha256(Path(inspect.getsourcefile(obj)).read_bytes()).hexdigest()
    assert sw["search"] == sha(T) and sw["backend_module"] == sha(type(ref))
    assert sw["search"] != sw["backend_module"]
    assert sw["numpy"] == np.__version__
    assert RMC.software(T.reference_minimum, ref) == sw


def test_a_changed_module_digest_misses(fit, searches, tmp_path, monkeypatch):
    _tilt(fit, tmp_path)
    real = RMC.software
    monkeypatch.setattr(RMC, "software", lambda fn, be: {**real(fn, be), "search": "edited"})
    _, info, _ = _tilt(fit, tmp_path)
    assert len(searches) == 2 and info["reference"]["cache"]["status"] == "stored"


@pytest.mark.parametrize("name, value", [("REFERENCE_MAX_STEP_ANG", 0.04), ("REFERENCE_MAX_ITER", 39),
                                         ("REFERENCE_GTOL_HA_PER_ANG", 2e-5)])
def test_each_search_setting_is_keyed_and_passed_to_the_search(fit, tmp_path, monkeypatch, name, value):
    got = []
    real = T.reference_minimum

    def spy(*a, **k):
        got.append(k)
        return real(*a, **k)

    monkeypatch.setattr(T, "reference_minimum", spy)
    _tilt(fit, tmp_path)
    monkeypatch.setattr(T, name, value)
    _, info, _ = _tilt(fit, tmp_path)
    assert len(got) == 2 and info["reference"]["cache"]["status"] == "stored"
    kw = {"REFERENCE_MAX_STEP_ANG": "max_step_ang", "REFERENCE_MAX_ITER": "max_iter",
          "REFERENCE_GTOL_HA_PER_ANG": "gtol_ha_per_ang"}[name]
    assert got[1][kw] == value and got[0][kw] != value


@pytest.mark.parametrize("damage", ["truncate", "coords", "key", "unconverged", "elements", "energy",
                                    "moved"])
def test_a_damaged_file_is_a_miss_and_is_replaced(fit, searches, tmp_path, damage):
    t1, i1, _ = _tilt(fit, tmp_path)
    (path,) = _files(tmp_path)
    blob = json.loads(path.read_text())
    if damage == "truncate":
        path.write_text(path.read_text()[:40])
    else:
        if damage == "coords":
            blob["result"]["coords_ang"] = blob["result"]["coords_ang"][:2]
        elif damage == "key":
            blob["key"] = "0" * 64
        elif damage == "unconverged":
            blob["result"]["converged"] = False
        elif damage == "elements":
            blob["elements"] = ["O", "H", "D"]
        elif damage == "energy":
            blob["result"]["energy"] = "x"
        elif damage == "moved":                      # a plausible edit: H moved by 5e-4 A
            blob["result"]["coords_ang"][1][1] += 5e-4
        path.write_text(json.dumps(blob))
    t2, i2, _ = _tilt(fit, tmp_path)
    assert len(searches) == 2
    assert i2["reference"]["cache"]["status"] == "stored"
    assert i2["reference"]["cache"]["rejected_file"] == str(path)
    assert i2["reference"]["coords_ang"] == i1["reference"]["coords_ang"]
    _, i3, _ = _tilt(fit, tmp_path)
    assert len(searches) == 2 and i3["reference"]["cache"]["status"] == "hit"


def test_a_search_that_does_not_converge_is_not_stored(fit, tmp_path, monkeypatch):
    real = T.reference_minimum
    monkeypatch.setattr(T, "reference_minimum", lambda *a, **k: real(*a, **{**k, "max_iter": 0}))
    tilt, info, _ = _tilt(fit, tmp_path)
    assert not _files(tmp_path)
    assert info["fallback_from"]["reason"].find("did not converge") >= 0
    assert info["fallback_from"]["reference"]["cache"] == {"status": "not stored (did not converge)",
                                                           "path": None}


def test_a_cache_dir_that_cannot_be_written_keeps_the_search(fit, searches, tmp_path):
    """A file where the cache folder should be: the search is kept, the run
    goes on tilted, and it says why nothing was stored (T-232 verifier: it
    used to abort the run after the search)."""
    blocker = tmp_path / "afile"
    blocker.write_text("not a folder")
    tilt, info, out = _tilt(fit, blocker)
    assert tilt is not None and info["applied"] and len(searches) == 1
    status = info["reference"]["cache"]["status"]
    assert status.startswith("not stored (NotADirectoryError") and info["reference"]["cache"]["path"] is None
    assert "WARNING: the mp2(fc)/cc-pvtz minimum could not be stored in output.cache_dir" in out
    _, ok, _ = _tilt(fit, tmp_path / "ok")
    assert ok["reference"]["coords_ang"] == info["reference"]["coords_ang"]


def test_a_write_that_fails_midway_leaves_the_old_file_and_no_temporary(tmp_path, monkeypatch):
    store = RMC.ReferenceMinimumCache(tmp_path)
    res = {"coords_ang": WATER, "energy": -1.0, "gradient_calls": 3, "iterations": 2,
           "max_gradient_ha_per_ang": 1e-6, "converged": True, "seconds": 1.0}
    where = store.store("k" * 64, TAG, ELEMS, {}, res)
    before = where.read_bytes()

    def boom(fd):
        raise OSError("disk full")

    monkeypatch.setattr(RMC.os, "fsync", boom)
    with pytest.raises(OSError, match="disk full"):
        store.store("k" * 64, TAG, ELEMS, {}, {**res, "energy": -2.0})
    assert where.read_bytes() == before
    assert [p.name for p in where.parent.iterdir()] == [where.name]


def test_the_store_refuses_an_unconverged_result(tmp_path):
    store = RMC.ReferenceMinimumCache(tmp_path)
    res = {"coords_ang": WATER, "energy": -1.0, "gradient_calls": 3, "iterations": 2,
           "max_gradient_ha_per_ang": 1.0, "converged": False, "seconds": 1.0}
    assert store.store("k" * 64, TAG, ELEMS, {}, res) is None and not _files(tmp_path)
    where = store.store("k" * 64, TAG, ELEMS, {}, {**res, "converged": True})
    assert where == store.path_for("k" * 64) and where.is_file()
    assert not list(where.parent.glob("*.tmp"))
    got = store.load("k" * 64, TAG, ELEMS, {})
    assert np.array_equal(got["coords_ang"], WATER) and got["gradient_calls"] == 3
    assert store.load("k" * 64, {**TAG, "charge": 1}, ELEMS, {}) is None
    assert store.load("k" * 64, TAG, ELEMS, {"max_iter": 1}) is None
    assert store.load("j" * 64, TAG, ELEMS, {}) is None


def test_a_reference_without_a_level_tag_is_not_cached(fit, searches, tmp_path):
    _, info, _ = _tilt(fit, tmp_path, ref=_reference(tag=None))
    assert info["reference"]["cache"]["status"].startswith("off")
    _tilt(fit, tmp_path, ref=_reference(tag=None))
    assert len(searches) == 2 and not _files(tmp_path)


def test_make_reference_backend_tags_every_constructor_setting():
    import dev.pyscf_backend  # noqa: F401  registers pyscf_hf

    be = T.make_reference_backend({"quantum_backend": "PySCF_HF", "charge": 1, "multiplicity": 2}, ELEMS)
    tag = be.reference_level_tag
    assert tag == {"backend": "pyscf_hf", "class": f"{type(be).__module__}.{type(be).__qualname__}",
                   "method": be.method, "basis": be.basis, "frozen_core": be.frozen_core,
                   "scf_conv_tol": be.scf_conv_tol, "charge": 1, "multiplicity": 2}
    assert (tag["method"], tag["basis"], tag["frozen_core"]) == ("mp2", "cc-pvtz", True)


def test_the_shared_tilt_passes_the_cache_dir(fit, searches, tmp_path, monkeypatch):
    from backend import multistart as MS

    be, x_fit, H_fit = fit
    monkeypatch.setattr(T, "make_reference_backend", lambda kwargs, elems: _reference())
    capture = {"backend": be, "corr_at_fit_level": True, "min_coords": x_fit, "min_hessian_bohr": H_fit}
    kw = {"quantum_backend": "analytic_water_detuned", "orca_method": "x", "orca_basis": "y"}
    for _ in range(2):
        with contextlib.redirect_stdout(io.StringIO()):
            out, info = MS._shared_bond_offset_tilt(ELEMS, kw, "auto", capture, targets="mp2",
                                                    reference_cache_dir=tmp_path)
        assert info["applied"]
    assert len(searches) == 1 and info["reference"]["cache"]["status"] == "hit"


# ── output.cache_dir in the config ────────────────────────────────────────────

def _cfg():
    return copy.deepcopy(yaml.safe_load((_ROOT / "dev" / "configs" / "water_analytic_endtoend.yaml").read_text()))


@pytest.mark.parametrize("value", [2024, True, ["a"], {"a": 1}])
def test_a_cache_dir_that_is_not_text_is_refused(value):
    from runner.usability import ConfigError, validate_config

    cfg = _cfg()
    cfg["output"] = {"cache_dir": value}
    with pytest.raises(ConfigError, match="'output.cache_dir' must be a folder path written as text"):
        validate_config(cfg)


@pytest.mark.parametrize("key", ["cache_dir", "root", "run_dir"])
def test_a_home_directory_that_cannot_be_found_is_a_config_error(key):
    """Path.expanduser raises for an unknown ~user; the run used to stop on
    that traceback (T-232 verifier)."""
    from runner.usability import ConfigError, validate_config

    cfg = _cfg()
    cfg["output"] = {key: "~nosuchuser_q232/c"}
    with pytest.raises(ConfigError, match=f"'output.{key}' starts with ~, but that home directory"):
        validate_config(cfg)


def test_the_run_hands_the_cache_dir_to_the_multistart(monkeypatch, tmp_path):
    import runner.run_generic as RG

    class _Stop(Exception):
        pass

    seen = {}

    def spy(**kw):
        seen.update(kw)
        raise _Stop

    monkeypatch.setattr(RG, "run_multistart", spy)
    cfg = _cfg()
    cfg["output"] = {"cache_dir": str(tmp_path / "qc")}
    with pytest.raises(_Stop), contextlib.redirect_stdout(io.StringIO()):
        RG.main(cfg)
    assert seen["reference_cache_dir"] == tmp_path / "qc"


def test_a_blank_cache_dir_is_refused_and_null_is_none():
    from runner.run_generic import translate_config
    from runner.usability import ConfigError, validate_config

    cfg = _cfg()
    cfg["output"] = {"cache_dir": "  "}
    with pytest.raises(ConfigError, match="'output.cache_dir' cannot be blank"):
        validate_config(cfg)
    for out, want in (({"cache_dir": None}, None), ({}, None), (None, None),
                      ({"cache_dir": "~/qc"}, Path("~/qc").expanduser()),
                      ({"cache_dir": "rel/qc"}, Path("rel/qc"))):
        cfg = _cfg()
        cfg["output"] = out
        validate_config(cfg)
        with contextlib.redirect_stdout(io.StringIO()):
            assert translate_config(cfg)["reference_cache_dir"] == want


def test_the_report_says_when_the_minimum_was_read_from_the_cache(tmp_path):
    from runner.run_generic import _offsets_summary
    from runner.usability import write_markdown_report

    rows = [{"pair": [0, 1], "class": "H-O", "offset_ma": -2.5, "theory_ang": 0.9, "target_ang": 0.9025}]
    path = tmp_path / "report.md"
    for status, said in (("hit", True), ("stored", False), (None, False)):
        ref = {"level": "mp2(fc)/cc-pvtz", "gradient_calls": 5, "seconds": 20.0, "converged": True}
        if status is not None:
            ref["cache"] = {"status": status, "path": "x.json"}
        out = _offsets_summary({"setting": "auto", "applied": True, "targets": "mp2", "bonds": rows,
                                "reference": ref})
        write_markdown_report(path, {"name": "w", "elems": ["O"], "best": {"coords": [[0.0, 0.0, 0.0]]},
                                     "residual_rows": [], "bond_offsets": out})
        text = path.read_text(encoding="utf-8")
        if said:
            assert "minimum (5 gradients, 20 s when computed; read from the cache)" in text
        else:
            assert "minimum (5 gradients, 20 s)" in text and "read from the cache" not in text
