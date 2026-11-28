"""quantize run uses the cubic scheme the engine and the benchmarks use (D-191).

fcc2067 (2026-11-09) moved build_correction_table_from_hessian and
MolecularOptimizer to cubic_scheme="normal_mode", every benchmark already
passing it; runner/run_generic.py kept "cartesian", with a comment claiming
the defaults matched. So quantize run never ran what the README reports.
Measured through quantize run (T-93), cartesian -> normal_mode, bond / angle
RMS against the reference: formaldehyde HF/6-31G 6.04 mA / 0.53 deg -> 0.55 /
0.06; SO2 0.70 / 0.12 -> 0.40 / 0.11; the worked water example on a
B3LYP/6-31G(d) stand-in 5.99 / 0.02 -> 0.22 / 0.11; 35-45% faster.
"""
from __future__ import annotations

import contextlib
import copy
import inspect
import io
import sys
from pathlib import Path

import numpy as np
import yaml

_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_ROOT / ".github"))
sys.path.insert(0, str(_ROOT))

import dev.analytic_water_backend  # noqa: F401,E402  (registers analytic_water)
from backend.quantize import MolecularOptimizer  # noqa: E402
from backend.spectral.harmonic_alpha import build_correction_table_from_hessian  # noqa: E402
from runner.run_generic import build_run_inputs, main as run_generic_main  # noqa: E402
from runner.usability import prepare_run_directory, validate_config  # noqa: E402

CONFIG = _ROOT / "dev" / "configs" / "water_analytic_endtoend.yaml"
R_E = 0.95784


def _cfg(tmp_path, **rc):
    cfg = copy.deepcopy(yaml.safe_load(CONFIG.read_text(encoding="utf-8")))
    cfg["rovibrational_corrections"].pop("cubic_scheme", None)
    cfg["rovibrational_corrections"].update(rc)
    cfg["output"] = {"root": str(tmp_path / "runs"), "artifacts": False}
    return cfg


def _default(fn, name):
    return inspect.signature(fn).parameters[name].default


def test_the_three_defaults_agree(tmp_path):
    """The drift that hid for three weeks: one default per layer, the
    runner's included (it was the one that drifted)."""
    assert _default(build_correction_table_from_hessian, "cubic_scheme") == "normal_mode"
    assert _default(MolecularOptimizer.__init__, "cubic_scheme") == "normal_mode"
    with contextlib.redirect_stdout(io.StringIO()):
        kw = build_run_inputs(_cfg(tmp_path), verbose=False)["optimizer_kwargs"]
    assert kw["cubic_scheme"] == _default(MolecularOptimizer.__init__, "cubic_scheme")


def test_the_key_is_validated_and_null_means_the_default(tmp_path):
    """"normal-mode", "nm" and null used to validate and run the Cartesian
    route silently, while an absent key ran normal_mode."""
    import pytest
    from runner.usability import ConfigError
    for bad in ("normal-mode", "nm", "cart", 3):
        cfg = _cfg(tmp_path, cubic_scheme=bad)
        with pytest.raises(ConfigError, match="cubic_scheme"):
            validate_config(cfg)
    for ok, want in ((None, "normal_mode"), ("NORMAL_MODE", "normal_mode"),
                     (" cartesian ", "cartesian")):
        cfg = _cfg(tmp_path, cubic_scheme=ok)
        validate_config(cfg)
        with contextlib.redirect_stdout(io.StringIO()):
            kw = build_run_inputs(cfg, verbose=False)["optimizer_kwargs"]
        assert kw["cubic_scheme"] == want, ok


def test_a_config_without_the_key_gets_normal_mode(tmp_path):
    with contextlib.redirect_stdout(io.StringIO()):
        kw = build_run_inputs(_cfg(tmp_path), verbose=False)["optimizer_kwargs"]
    assert kw["cubic_scheme"] == "normal_mode"
    with contextlib.redirect_stdout(io.StringIO()):
        kw = build_run_inputs(_cfg(tmp_path, cubic_scheme="cartesian"), verbose=False)["optimizer_kwargs"]
    assert kw["cubic_scheme"] == "cartesian"


def test_the_default_run_builds_normal_mode_corrections(tmp_path):
    """The end-to-end fixture under the default scheme: the corrections are
    the normal-mode ones, with narrower widths than cartesian's (B 2792
    against 7964 MHz on this surface), and the bond still moves toward r_e
    (1.16 mA against 2.99 raw). This surface's own alpha_B has the wrong
    sign, so the angle is not asserted (see the fixture's comment)."""
    cfg = _cfg(tmp_path)
    validate_config(cfg)
    prepare_run_directory(cfg, CONFIG)
    with contextlib.redirect_stdout(io.StringIO()) as out:
        res = run_generic_main(cfg, refresh_hessian=False)
    # cubic_nm is the route's success; it was printed as a warning.
    assert "WARNING: cubic_nm" not in out.getvalue()
    assert "normal modes" in out.getvalue() or "corrections at the correction level" in out.getvalue()
    best = res["best"]
    snap = best["spectral_isotopologues_snapshot"][0]
    sig = np.asarray(snap["sigma_constants"], dtype=float)
    assert sig[1] < 4000.0, f"B's sigma {sig[1]:.0f}: cartesian's is about 7964"
    x = np.asarray(best["coords"], dtype=float)
    r = 0.5 * (np.linalg.norm(x[1] - x[0]) + np.linalg.norm(x[2] - x[0]))
    assert abs(r - R_E) < 0.6 * 0.00299
