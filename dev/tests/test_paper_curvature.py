"""S4's comparison of the exact and the Gauss-Newton curvature (scripts/paper_curvature.py)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [p for p in (str(_ROOT / ".github"), str(_ROOT), str(_ROOT / "scripts"), str(Path(__file__).resolve().parent)) if p not in sys.path]

import paper_curvature as cu  # noqa: E402
from test_paper_controls import _inputs, saved  # noqa: E402, F401


class _Toy:
    """Two unknowns; the first datum is quadratic in the first: r = a - x - c x^2, so the exact curvature is 1 - 2 a c."""
    def __init__(self, a, c, prior=(0.5, 4.0), away=0.0):
        self.a, self.c, self.alpha, self.H = a, c, 2.0, np.diag(prior) / 2.0
        self.u0 = np.array([-(a + away) / prior[0], 0.0])          # the slope at the answer is ``away`` along the first unknown
        self.bonds = [((0, 1), np.array([1.0, 0.0])), ((0, 2), np.array([0.0, 1.0]))]

    def data(self):
        return lambda u: np.array([self.a - u[0] - self.c * u[0] ** 2, 0.1 * u[1]])

    def information(self):
        return np.diag([1.0, 0.01])


@pytest.mark.parametrize("a, c, used", [(0.1, -2.0, False), (1.0, -2.0, True), (0.3, 2.0, True), (1.0, 2.0, False)])
def test_the_term_gauss_newton_leaves_out(a, c, used):
    got = cu.curvatures(_Toy(a, c))
    want = -2 * a * c / 1.5                      # softest first: 1 + 0.5 along the first unknown, 4.01 along the second
    assert got["relative"] == pytest.approx([want, 0.0], abs=1e-5)
    change = abs(1 / np.sqrt(1 + want) - 1) if used else 0.0       # (1, 2): a negative curvature is not used
    assert got["sd_change"] == pytest.approx(change, abs=1e-5) and got["used"].tolist() == [used, False]


def test_the_limit_is_half_of_the_whole_curvature():
    for want, used in ((0.6, True), (0.4, False), (-0.6, True), (-0.4, False)):
        assert cu.curvatures(_Toy(1.0, -want * 1.5 / 2))["used"].tolist() == [used, False]


def test_far_from_the_optimum_or_unsteady_the_exact_one_is_not_used(monkeypatch):
    exact = 1.5 + 4.0                                               # c = -2: the exact curvature along the first unknown
    near, far = (cu.curvatures(_Toy(1.0, -2.0, away=k * np.sqrt(exact))) for k in (1.9, 2.1))
    assert near["used"].tolist() == [True, False] and near["sd_change"] > 0.4
    assert not far["used"].any() and far["sd_change"] == 0.0 and far["relative"][0] == pytest.approx(4 / 1.5, abs=1e-4)
    toy = _Toy(1.0, -2.0)
    smooth = toy.data()
    monkeypatch.setattr(toy, "data", lambda: lambda u: smooth(u) + np.array([5e-6 * np.sin(4e4 * abs(u[0])), 0.0]))      # noise the step cannot see past
    assert abs(cu.curvatures(toy)["relative"][0]) > cu.PART and not cu.curvatures(toy)["used"].any()


def test_only_the_softest_directions_are_replaced(monkeypatch):
    assert cu.SOFTEST == 3                       # quantize.py: gauss_newton_discrepancy(n_directions=3)
    monkeypatch.setattr(cu, "SOFTEST", 1)
    toy = _Toy(1.0, -2.0, prior=(9.0, 0.5))      # now the curved direction is the stiffer one
    got = cu.curvatures(toy)
    assert abs(got["relative"][1]) == pytest.approx(4 / 10, abs=1e-5) and got["sd_change"] == 0.0


def test_the_table_reads_the_saved_fits(saved, tmp_path):  # noqa: F811
    saved.rename(tmp_path / "hf_formaldehyde_hybrid_inputs.npz")
    (tmp_path / "hf_formaldehyde_hybrid.json").write_text(json.dumps({"key": "formaldehyde", "level": "hf", "arm": "hybrid"}))
    line = cu.table(tmp_path).splitlines()[-1]
    assert line.startswith("| hf | formaldehyde | full | class offsets | ") and "| no | 0% |" in line


def test_the_columns_of_the_table(saved, tmp_path, monkeypatch):  # noqa: F811
    saved.rename(tmp_path / "b3lyp_formaldehyde_hybrid_mp2_inputs.npz")
    (tmp_path / "b3lyp_formaldehyde_hybrid_mp2.json").write_text(json.dumps({"key": "formaldehyde", "level": "b3lyp", "arm": "hybrid_mp2", "data": "natural"}))
    show = lambda rel, used: monkeypatch.setattr(cu, "curvatures", lambda inp: {"relative": np.array(rel), "used": np.array(used), "sd_change": 0.07}) or cu.table(tmp_path).splitlines()[-1]  # noqa: E731
    assert show([0.1, -0.6, 0.2, 0.3, -0.9], [False, True, False, False, False]) == "| b3lyp | formaldehyde | natural | MP2 | -60% | -90% | yes | 7% |"
    assert show([0.1, -2.6, 0.2], [False] * 3) == "| b3lyp | formaldehyde | natural | MP2 | -260% | - | no | 7% |"
