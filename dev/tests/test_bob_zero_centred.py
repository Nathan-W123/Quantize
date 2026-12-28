"""rovibrational_corrections.use_builtin_bob: zero_centred (T-230).

The built-in Born-Oppenheimer-breakdown u-values are order-of-magnitude
placeholders (H 0.015 on every axis, sigma_u = u). On by default they shift
every H-bearing constant by a fixed sign. D-391 measured three arms on the 19
benchmark molecules: A (placeholder on, the default), B (off) and C (its shift
set to 0, its width kept): held-out ten bond rms 0.6879 / 0.6253 / 0.6237 mA,
pooled bond z rms 1.043 / 1.168 / 0.919. C was a harness patch; this opt-in
is arm C in the engine. The default is unchanged.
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

import backend.spectral.correction_models as CM  # noqa: E402
from backend.spectral.correction_models import bob_delta_b, get_builtin_bob_params  # noqa: E402
from backend.spectral.rovib_corrections import resolve_corrections  # noqa: E402
from runner.run_generic import bob_zero_centred_setting  # noqa: E402

WATER = ["O", "H", "H"]
_ISOS = [
    {"name": "H2-16O", "masses": [15.9949, 1.00783, 1.00783],
     "obs_constants": [835840.3, 435351.7, 278138.7], "component_indices": [0, 1, 2],
     "sigma_constants": [0.2, 0.2, 0.2], "alpha_constants": [-43390.0, 10560.0, 6240.0]},
    {"name": "D2-16O", "masses": [15.9949, 2.01410, 2.01410],
     "obs_constants": [462291.7, 217982.3, 145301.1], "component_indices": [0, 1, 2],
     "sigma_constants": [0.3, 0.2, 0.2], "alpha_constants": [-15320.0, 3740.0, 2210.0]},
]


def _params(elems, user=None, **kw):
    with contextlib.redirect_stdout(io.StringIO()) as out:
        got = get_builtin_bob_params(elems, user, **kw)
    return got, out.getvalue()


@pytest.mark.parametrize("value", ["zero_centred", "Zero_Centred", " zero-centred ",
                                   "zero_centered", "ZERO-CENTERED"])
def test_the_word_zero_centred_asks_for_it(value):
    assert bob_zero_centred_setting(value) is True


@pytest.mark.parametrize("value", [True, False, None, 1, 0, "yes", "false", "zero", "centred", ""])
def test_anything_else_keeps_its_truth_value(value):
    assert bob_zero_centred_setting(value) is False


def test_only_the_built_in_entries_are_marked():
    user = {"H": {"B": 0.02}}
    got, printed = _params(["O", "C", "H"], user, zero_centred=True)
    assert got["H"] is user["H"]                           # measured values keep their shift
    assert got["C"] == {**CM._BOB_BUILTIN["C"], CM._ZERO_CENTRED: True}
    assert got["O"][CM._ZERO_CENTRED] is True
    assert CM._ZERO_CENTRED not in CM._BOB_BUILTIN["C"]    # the table itself is not changed
    assert "Zero-centred: they shift no constant; only their width is carried." in printed


def test_the_default_marks_nothing():
    got, printed = _params(["O", "C", "H"])
    assert all(CM._ZERO_CENTRED not in v for v in got.values())
    assert got["H"] is CM._BOB_BUILTIN["H"]
    assert "Zero-centred" not in printed


@pytest.mark.parametrize("comp", ["A", "B", "C"])
@pytest.mark.parametrize("elems, masses", [
    (WATER, [15.9949, 1.00783, 1.00783]),
    (["O", "C", "H", "H"], [15.9949, 12.0, 1.00783, 2.01410]),     # C and O: no A-axis u
])
def test_a_zero_centred_entry_adds_its_sigma_and_no_value(comp, elems, masses):
    shifted, _ = _params(elems)
    centred, _ = _params(elems, zero_centred=True)
    d_on, s_on = bob_delta_b(elems, masses, comp, shifted, 300000.0)
    d_c, s_c = bob_delta_b(elems, masses, comp, centred, 300000.0)
    assert d_on < 0.0 and d_c == 0.0
    assert s_c == s_on                                    # unknown-axis bound included


def test_user_values_keep_their_shift_beside_centred_built_ins():
    user = {"H": {"B": {"u": 0.02, "sigma_u": 0.002}}}
    centred, _ = _params(["O", "H", "H"], user, zero_centred=True)
    d, _ = bob_delta_b(["O", "H", "H"], [15.9949, 1.00783, 1.00783], "B", centred, 435000.0)
    expected = -435000.0 * 2 * (CM.M_ELECTRON_AMU / 1.00783) * 0.02
    assert d == pytest.approx(expected, rel=1e-12)


def _targets(params):
    ts = resolve_corrections(copy.deepcopy(_ISOS), correction_table=None, elems=WATER,
                             correction_bob_params=params)
    return {(t.isotopologue_label, t.component): (t.value_mhz, t.sigma_mhz) for t in ts}


def test_targets_are_bob_offs_and_widths_bob_ons():
    """D-390's check on water: arm C's corrected constants equal arm B's (no
    BOB) and its sigmas equal arm A's (the placeholder on)."""
    on = _targets(_params(WATER)[0])
    off = _targets(None)
    centred = _targets(_params(WATER, zero_centred=True)[0])
    assert set(on) == set(off) == set(centred) and len(on) == 6
    for k in on:
        assert centred[k][0] == off[k][0]
        assert centred[k][1] == on[k][1]
        assert on[k][0] != off[k][0] and on[k][1] > off[k][1]


# --- the config reaches the fit ---------------------------------------------

CONFIG = _ROOT / "dev" / "configs" / "water_analytic_endtoend.yaml"


def _bob_kwargs(setting):
    import dev.analytic_water_backend  # noqa: F401  (registers analytic_water)
    from runner.run_generic import build_run_inputs
    cfg = yaml.safe_load(CONFIG.read_text())
    rc = cfg.setdefault("rovibrational_corrections", {})
    if setting is not ...:
        rc["use_builtin_bob"] = setting
    with contextlib.redirect_stdout(io.StringIO()):
        inputs = build_run_inputs(cfg, verbose=False)
    return inputs["optimizer_kwargs"]["correction_bob_params"]


@pytest.mark.parametrize("setting", ["zero_centred", "zero-centered"])
def test_the_config_asks_for_zero_centred_built_ins(setting):
    got = _bob_kwargs(setting)
    assert set(got) == {"O", "H"} and all(v[CM._ZERO_CENTRED] for v in got.values())


@pytest.mark.parametrize("setting", [..., True])
def test_the_default_is_unchanged(setting):
    got = _bob_kwargs(setting)
    assert got == {"O": CM._BOB_BUILTIN["O"], "H": CM._BOB_BUILTIN["H"]}


def test_false_still_turns_them_off():
    assert _bob_kwargs(False) is None
