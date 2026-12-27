"""The modes the vibrational corrections leave out reach the uncertainty summary (T-205).

Off a stationary point the gradient leaks into the rotations, and where that
alone decides whether an isotopologue keeps a soft mode, the correction table
leaves the mode out of every isotopologue of that Hessian (D-421). The run log
printed each mode left out; the uncertainty summary did not record them, so a
reader of the summary could not tell that its targets' corrections, and the
widths built on them, omit those modes. The fit now keeps them with the table
in force, and `quantize uncertainty` writes them, with a warning when any is.

The tables come from the analytic H-O-O-H surface of test_alpha_mode_set and
the end-to-end runs from the analytic water fixture: no electronic structure.
"""

import contextlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_ROOT / ".github"))
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from backend import quantize as Q  # noqa: E402
from backend.spectral import harmonic_alpha as HA  # noqa: E402
from test_alpha_mode_set import (ISOS, _geometry, _hessian, _run_report,  # noqa: E402,F401
                                 at_inflection)


def _fit_after(H, x, monkeypatch, opt=None):
    opt = opt if opt is not None else Q.MolecularOptimizer.__new__(Q.MolecularOptimizer)
    with contextlib.redirect_stdout(io.StringIO()):
        _run_report(opt, H, x, monkeypatch)
    return opt


def test_the_fit_keeps_the_modes_its_table_leaves_out(at_inflection, monkeypatch):
    x, H = at_inflection
    _, info = HA.build_correction_table_from_hessian(H, x, ISOS)
    assert sorted(info["mode_set_drops"]) == ["DOOD", "HOOD", "HOOH"]     # premise
    opt = _fit_after(H, x, monkeypatch)
    got = opt.correction_modes_left_out()
    assert got == {k: [float(w) for w in v] for k, v in info["mode_set_drops"].items()}
    assert all(type(w) is float for v in got.values() for w in v)
    json.dumps(got)                                                       # writable as is


def test_the_record_holds_plain_numbers_whatever_the_builder_hands_back(at_inflection,
                                                                       monkeypatch):
    # The builder gives Python floats today; numpy ones (float32 is not
    # JSON-writable) are converted, so the summary can always be written.
    x, H = at_inflection
    real = HA.build_correction_table_from_hessian

    def as_numpy(*a, **k):
        table, info = real(*a, **k)
        return table, dict(info, mode_set_drops={
            n: np.asarray(v, dtype=np.float32) for n, v in info["mode_set_drops"].items()})

    monkeypatch.setattr(HA, "build_correction_table_from_hessian", as_numpy)
    got = _fit_after(H, x, monkeypatch).correction_modes_left_out()
    assert got and all(type(w) is float for v in got.values() for w in v)
    json.dumps(got)


def test_a_table_that_leaves_nothing_out_replaces_the_record(at_inflection, monkeypatch):
    x, H = at_inflection
    opt = _fit_after(H, x, monkeypatch)
    assert opt.correction_modes_left_out()
    x0 = _geometry(90.0, dr=0.0)                        # a stationary point: no leak
    opt = _fit_after(_hessian(x0, v=0.0005), x0, monkeypatch, opt=opt)
    assert opt.correction_modes_left_out() == {}


def test_a_build_that_gives_no_table_keeps_the_table_in_force_and_its_record(at_inflection,
                                                                             monkeypatch):
    # No table computed: the targets keep the previous corrections, so the
    # record of what those leave out stays too.
    x, H = at_inflection
    opt = _fit_after(H, x, monkeypatch)
    before = opt.correction_modes_left_out()
    monkeypatch.setattr(HA, "build_correction_table_from_hessian",
                        lambda *a, **k: ({}, {"mode_set_drops": {"HOOH": [1.0]}}))
    opt = _fit_after(H, x, monkeypatch, opt=opt)
    assert opt.correction_modes_left_out() == before


def test_the_record_handed_out_is_a_copy(at_inflection, monkeypatch):
    x, H = at_inflection
    opt = _fit_after(H, x, monkeypatch)
    got = opt.correction_modes_left_out()
    got.clear()
    assert opt.correction_modes_left_out()
    got = opt.correction_modes_left_out()
    next(iter(got.values())).append(0.0)
    assert opt.correction_modes_left_out() != got


def test_a_fit_that_never_built_a_table_left_nothing_out():
    assert Q.MolecularOptimizer.__new__(Q.MolecularOptimizer).correction_modes_left_out() == {}


# ── Through `quantize uncertainty` ──────────────────────────────────────────

import dev.analytic_water_backend  # noqa: E402,F401  (registers analytic_water)
import cli  # noqa: E402

CONFIG = _ROOT / "dev" / "configs" / "water_analytic_endtoend.yaml"
_QUIET = ["--workers", "1", "--seed", "3", "--no-bootstrap-persist", "--no-laplace-persist"]


def _uncertainty(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = cli.main(["uncertainty", str(CONFIG), "--mode", "bootstrap", "--samples", "2"]
                        + _QUIET)
    hits = list(tmp_path.rglob("uncertainty_run_summary.json"))
    assert code == 0 and len(hits) == 1, err.getvalue()[-2000:]
    return json.loads(hits[0].read_text(encoding="utf-8")), err.getvalue()


def test_the_summary_says_no_mode_was_left_out(tmp_path, monkeypatch):
    b, err = _uncertainty(tmp_path, monkeypatch)
    assert b["correction_modes_left_out"] == {}
    assert not any("leave out" in w for w in b["warnings"]) and "leave out" not in err


def test_the_summary_names_each_mode_the_corrections_leave_out(tmp_path, monkeypatch):
    # Every table built in the run leaves out a 12.3 cm-1 mode of water's:
    # what the final fit's table leaves out is what the summary carries.
    real = HA.build_correction_table_from_hessian
    built = []

    def leaky(*a, **k):
        table, info = real(*a, **k)
        built.append(1)
        return table, dict(info, mode_set_drops={"H2-16O": [12.3456]})

    monkeypatch.setattr(HA, "build_correction_table_from_hessian", leaky)
    b, err = _uncertainty(tmp_path, monkeypatch)
    assert built
    assert b["correction_modes_left_out"] == {"H2-16O": [12.3456]}
    (w,) = [w for w in b["warnings"] if "leave out" in w]
    assert "H2-16O's 12.3 cm-1 mode(s)" in w and "widths do not cover" in w
    assert w in err
