"""quantize validate refuses what quantize run refuses about the bond-offset
tilt (B3(c), D-471).

validate_config and translate_config read the tilt's preconditions through one
function (runner.usability.bond_offsets_check). Before, `bond_offsets: true` at
a level without an offsets table, on a spectral-only fit, or without the held
corrections' theory minimum, and `bond_targets: mp2` without that minimum,
passed validate and stopped the run after its run directory was made (441 of
2520 combinations in the T-232 matrix; t149's verify matrix first).
"""
from __future__ import annotations

import contextlib
import copy
import io
import sys
from pathlib import Path

import pytest
import yaml

_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_ROOT / ".github"))
sys.path.insert(0, str(_ROOT))

import dev.analytic_water_backend  # noqa: F401,E402  (registers analytic_water)
import dev.pyscf_backend  # noqa: F401,E402  (registers pyscf_hf)
from runner.run_generic import translate_config  # noqa: E402
from runner.usability import ConfigError, bond_offsets_check, validate_config  # noqa: E402


def _base():
    return copy.deepcopy(yaml.safe_load((_ROOT / "dev" / "configs" / "water_analytic_endtoend.yaml").read_text()))


def _with(quantum=None, rc=None, drop_rc=False, **top):
    cfg = _base()
    if quantum is not None:
        cfg["quantum"] = quantum
    if drop_rc:
        cfg.pop("rovibrational_corrections")
    elif rc:
        cfg["rovibrational_corrections"].update(rc)
    cfg.update(top)
    return cfg


def _outcome(fn, cfg):
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            fn(copy.deepcopy(cfg))
    except (ConfigError, ValueError) as exc:
        return str(exc)
    return None


LEVELS = {
    "analytic": None,
    "hf/6-31g (table)": {"backend": "pyscf_hf", "method": "hf", "basis": "6-31g"},
    "b3lyp/6-31g(d) (table)": {"backend": "pyscf_hf", "method": "B3LYP", "basis": "6-31G(d)"},
    "b3lyp/cc-pvdz": {"backend": "pyscf_hf", "method": "b3lyp", "basis": "cc-pvdz"},
    "orca hf/6-31g": {"backend": "orca", "method": "hf", "basis": "6-31g"},
    "psi4 hf/6-31g": {"backend": "psi4", "method": "hf", "basis": "6-31g"},
    "spectral only": {"backend": "none"},
    "default backend": {"method": "hf", "basis": "6-31g"},
}
# Each keeps the config otherwise valid (anharmonic needs harmonic).
PRECONDITIONS = {
    "-": {},
    "harmonic off": {"rc": {"harmonic_from_hessian": False, "anharmonic_from_hessian": False}},
    "harmonic absent": {"drop_rc": True},
    "separate level": {"rc": {"correction_method": "mp2"}},
    "not at minimum": {"rc": {"corrections_at_theory_minimum": False}},
}
SETTINGS = [(None, None), (True, None), ("on", None), (1, None), ("auto", None), (False, None),
            (None, "mp2"), (True, "mp2"), (None, " Mp2 ")]


def _matrix():
    for lname, q in LEVELS.items():
        for pname, pre in PRECONDITIONS.items():
            for off, tgt in SETTINGS:
                top = {}
                if off is not None:
                    top["bond_offsets"] = off
                if tgt is not None:
                    top["bond_targets"] = tgt
                yield f"{lname} | {pname} | offsets={off!r} targets={tgt!r}", _with(quantum=q, **pre, **top)


def test_a_config_validate_accepts_is_not_refused_by_the_translation():
    """Over levels x tilt preconditions x settings: never validate ok and the
    run's translation refusing (441 such configs before, in the full matrix)."""
    passed = refused_by_both = 0
    for label, cfg in _matrix():
        v, t = _outcome(validate_config, cfg), _outcome(translate_config, cfg)
        assert not (v is None and t is not None), f"{label}: validate ok, run refuses: {t}"
        passed += v is None
        refused_by_both += v is not None and t is not None
    assert passed > 50 and refused_by_both > 50     # the matrix exercises both sides


@pytest.mark.parametrize("cfg, message", [
    (_with(bond_offsets=True),
     "bond_offsets: true, but they cannot apply: no bond-class offsets for "),
    (_with(quantum={"backend": "none"}, bond_offsets=True),
     "bond_offsets: true, but they cannot apply: spectral-only fit"),
    (_with(quantum={"backend": "pyscf_hf", "method": "hf", "basis": "6-31g"},
           rc={"harmonic_from_hessian": False, "anharmonic_from_hessian": False}, bond_offsets="on"),
     "bond_offsets: true, but they cannot apply: they start from the held corrections' theory minimum"),
    (_with(quantum={"backend": "pyscf_hf", "method": "hf", "basis": "6-31g"},
           rc={"corrections_at_theory_minimum": False}, bond_offsets=1),
     "corrections_at_theory_minimum is false"),
    (_with(quantum={"backend": "pyscf_hf", "method": "hf", "basis": "6-31g"},
           rc={"corrections_at_theory_minimum": False}, bond_targets="mp2"),
     "bond_targets: mp2, but the tilt cannot apply: rovibrational_corrections.corrections_at_theory_minimum"),
    (_with(quantum={"backend": "pyscf_hf", "method": "b3lyp", "basis": "cc-pvdz"}, drop_rc=True,
           bond_targets="mp2"),
     "bond_targets: mp2, but the tilt cannot apply: they start from the held corrections' theory minimum"),
    # A psi4 fit looks the tilt up at ('', ''), as the run does: no table.
    (_with(quantum={"backend": "psi4", "method": "hf", "basis": "6-31g"}, bond_offsets=True),
     "bond_offsets: true, but they cannot apply: no bond-class offsets for /"),
    # correction_basis alone is a separate level too.
    (_with(quantum={"backend": "pyscf_hf", "method": "hf", "basis": "6-31g"},
           rc={"correction_basis": "cc-pvtz"}, bond_offsets=True),
     "bond_offsets: true, but they cannot apply: the corrections are at a separate level"),
    # bond_offsets: true is named first when the tilt cannot apply, as before.
    (_with(quantum={"backend": "pyscf_hf", "method": "hf", "basis": "6-31g"},
           rc={"harmonic_from_hessian": False, "anharmonic_from_hessian": False},
           bond_offsets=True, bond_targets="mp2"),
     "bond_offsets: true, but they cannot apply: they start from the held corrections' theory minimum"),
])
def test_validate_names_the_runs_reason(cfg, message):
    run = _outcome(translate_config, cfg)
    assert run is not None and message in run
    with pytest.raises(ConfigError) as exc:
        validate_config(cfg)
    assert str(exc.value) == f"{run}."


@pytest.mark.parametrize("cfg", [
    _with(),                                          # auto at a level without a table: not applied
    _with(bond_offsets="auto"),
    _with(bond_offsets=False),
    _with(quantum={"backend": "none"}),               # auto, spectral-only
    _with(quantum={"backend": "pyscf_hf", "method": "hf", "basis": "6-31g"}, bond_offsets=True),
    _with(quantum={"backend": "pyscf_hf", "method": "b3lyp", "basis": "cc-pvdz"}, bond_targets="mp2"),
    _with(quantum={"backend": "pyscf_hf", "method": "hf", "basis": "6-31g"},
          rc={"corrections_at_theory_minimum": False}),
])
def test_configs_the_run_accepts_still_validate(cfg):
    assert _outcome(translate_config, cfg) is None
    validate_config(cfg)


def test_the_check_reads_the_level_and_reason_the_run_prints():
    cfg = _with(quantum={"backend": "pyscf_hf", "method": "B3LYP", "basis": "6-31G(d)"})
    got = bond_offsets_check(cfg)
    assert got == {"setting": "auto", "targets": "offsets", "level": ("b3lyp", "6-31g(d)"),
                   "why_not": None, "refusal": None}
    got = bond_offsets_check(_with())
    assert got["level"] == ("wb97x-d4", "def2-tzvpp")
    assert got["why_not"] == f"no bond-class offsets for {got['level'][0]}/{got['level'][1]}"
    assert got["refusal"] is None
    with contextlib.redirect_stdout(io.StringIO()) as buf:
        translate_config(_with())
    assert f"bond offsets : auto, not applied: {got['why_not']}" in buf.getvalue()
    # mp2 targets through ORCA: the reference backend is the reason.
    got = bond_offsets_check(_with(quantum={"backend": "orca", "method": "hf", "basis": "6-31g"},
                                   bond_targets="mp2"))
    assert got["why_not"] is None and "not wired" in got["refusal"]
