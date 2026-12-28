"""The legacy water runner says when its answer is outside its point group.

molecule_runners/run_water.py fits under a C2v PointGroupSymmetry and
run_multistart records, per start, whether the answer sits outside the group
its fit was held to (outside_group_record, T-222). quantize run prints that
for its selected answer; this runner recorded it and printed nothing (B10).
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import sys
from pathlib import Path

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_ROOT / ".github"))
sys.path.insert(0, str(_ROOT))

from backend.multistart import outside_group_note  # noqa: E402

_WATER = np.array([[0.0, 0.0, 0.0], [0.958, 0.0, 0.0], [-0.24, 0.927, 0.0]])
_OFF = {"point_group": "C2v", "max_atom_off_ang": 0.0412, "n_accepted": 0, "n_iterations": 7}


def _runner():
    spec = importlib.util.spec_from_file_location("run_water_under_test",
                                                  _ROOT / "molecule_runners" / "run_water.py")
    module = importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(module)
    return module


def _main(monkeypatch, records):
    """main() with the fits replaced by results carrying ``records`` (one per
    start); the first result is selected."""
    rw = _runner()
    results = [{"idx": k + 1, "coords": _WATER.copy(), "freq_rms": 1.0, "energy": -76.0,
                "outside_group": rec} for k, rec in enumerate(records)]
    monkeypatch.setattr(rw, "run_multistart", lambda **kw: results)
    monkeypatch.setattr(rw, "select_best_result", lambda res, **kw: res[0])
    monkeypatch.setattr(rw, "underconstrained_success_score", lambda *a, **k: {
        "metric_std": [], "score": 50.0, "constrained_rank": 3, "internal_dof": 3,
        "rank_fraction": 1.0, "sigma_ratio": 1.0, "sigma_scale": 0.2})
    monkeypatch.setattr(rw, "_print_input_diagnostics", lambda: None)
    with contextlib.redirect_stdout(io.StringIO()) as out:
        rw.main()
    return out.getvalue()


def test_an_answer_outside_its_group_is_warned_with_quantize_runs_sentence(monkeypatch):
    printed = _main(monkeypatch, [_OFF, None])
    line = f"[water] warning: {outside_group_note(_OFF)}"
    assert printed.count(line) == 1
    assert "accepted none of its 7 steps, so it is the start as given, not a fit" in line
    assert printed.index(line) < printed.index("Inferred geometry from isotopologue data")


@pytest.mark.parametrize("records", [[None, None], [None, _OFF]])
def test_only_the_selected_answer_is_warned_about(records, monkeypatch):
    """A start not selected is not the answer (quantize run warns about the
    selected one only)."""
    printed = _main(monkeypatch, records)
    assert "warning" not in printed and "outside the point group" not in printed
