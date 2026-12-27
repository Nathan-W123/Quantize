"""The run log prints each correction number with its own sigma (T-207, B10).

The table's sigma_mhz is the uncertainty on the correction itself, delta =
alpha_sum / 2 (vpt2_delta_b; build_correction_table_from_hessian halves the
alpha sum's sigma to match). The log printed it beside the alpha sum
("Σα = A=+776.0±98.0"), which read as alpha's own sigma, half its size. It now
prints the sum and, beside it, the correction with its sigma. Log text only.
"""

import contextlib
import io
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from backend import quantize as Q  # noqa: E402
from backend.spectral import harmonic_alpha as HA  # noqa: E402
from test_alpha_mode_set import ISOS, _geometry, _hessian, _run_report  # noqa: E402


def _lines(text):
    return {m.group(1): m.group(2) for m in re.finditer(
        r"\[harmonic-alpha\]   (\S+): Σα \(correction δ = Σα/2 ± its sigma\) = (.*) MHz", text)}


@pytest.fixture
def stationary():
    x = _geometry(90.0, dr=0.0)
    return x, _hessian(x, v=0.0005)


def test_each_sigma_stands_beside_the_correction_it_belongs_to(stationary, monkeypatch):
    x, H = stationary
    table, _ = HA.build_correction_table_from_hessian(H, x, ISOS)
    opt = Q.MolecularOptimizer.__new__(Q.MolecularOptimizer)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        _run_report(opt, H, x, monkeypatch)
    lines = _lines(out.getvalue())
    assert sorted(lines) == sorted(i["name"] for i in ISOS)
    for name, comps in table.items():
        parts = lines[name].split("; ")
        assert len(parts) == len(comps)
        for part, comp in zip(parts, ("A", "B", "C")):
            v, s = comps[comp]["alpha_sum_mhz"], comps[comp]["sigma_mhz"]
            assert part == f"{comp}={v:+.1f} (δ={0.5 * v:+.1f}±{s:.1f})"


def test_a_rebuilt_table_prints_how_far_the_sum_moved(stationary, monkeypatch):
    x, H = stationary
    opt = Q.MolecularOptimizer.__new__(Q.MolecularOptimizer)
    with contextlib.redirect_stdout(io.StringIO()):
        _run_report(opt, H, x, monkeypatch)
    opt._prev_harmonic_alpha_sum = {k: v - 0.25 for k, v in opt._prev_harmonic_alpha_sum.items()}
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.suppress(Exception):
        opt._apply_harmonic_alpha_corrections()
    text = out.getvalue()
    for line in _lines(text).values():
        for part in line.split("; "):
            assert re.fullmatch(r"[ABC]=[+-]\d+\.\d \(δ=[+-]\d+\.\d±\d+\.\d, Δ=\+0\.25\)", part), part
    assert "Max alpha drift since last Hessian: 0.25 MHz" in text
