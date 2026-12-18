"""A held vibrational correction goes to the constant its axis has at the current
geometry (N85, D-290, T-152).

The held table is built at the correction level's minimum and labelled A, B, C
by moment there. Where a near-symmetric top's two close axes are ordered the
other way round at the geometry being fitted, applying the table by label put
each correction on the other constant: pyrimidine's [2-13C] and [5-13C] at
HF/6-31G (T-151).
"""
from __future__ import annotations

import contextlib
import copy
import io
import sys
from pathlib import Path

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_ROOT / ".github"))
sys.path.insert(0, str(_ROOT))

import dev.analytic_water_backend  # noqa: F401,E402  (registers analytic_water)
from backend.spectral.centrifugal_distortion import rotational_constants_mhz  # noqa: E402
from backend.spectral.harmonic_alpha import assign_table_to_geometry  # noqa: E402
from runner.run_from_config import build_optimizer_from_config  # noqa: E402
from runner.usability import load_config  # noqa: E402


def _entry(delta_mhz, sigma=1.0):
    """A table entry whose correction (alpha_sum / 2) is delta_mhz."""
    return {"alpha_sum_mhz": 2.0 * delta_mhz, "sigma_mhz": sigma, "notes": "test"}


def _rhombus(stretch):
    """A planar four-atom molecule: in-plane moments 24 s^2 (about y) and 28
    (about x) amu A^2, which cross at s = sqrt(14/12) ~ 1.080."""
    return np.array([[1.0 * stretch, 0.0, 0.0], [-1.0 * stretch, 0.0, 0.0],
                     [0.0, 1.0, 0.0], [0.0, -1.0, 0.0]])


_MASSES = [12.0, 12.0, 14.0, 14.0]
_ISO = [{"name": "x", "masses": _MASSES}]


def _table(da=5.0, db=2.0, dc=1.0):
    return {"x": {"A": _entry(da), "B": _entry(db), "C": _entry(dc)}}


def _random_rotation(seed):
    q, r = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    q = q @ np.diag(np.sign(np.diag(r)))
    return q if np.linalg.det(q) > 0 else -q


def test_the_labels_follow_the_axes_when_two_moments_cross():
    x_table, x_now = _rhombus(1.05), _rhombus(1.11)
    b_table = rotational_constants_mhz(x_table, _MASSES)
    b_now = rotational_constants_mhz(x_now, _MASSES)
    assert b_table[0] - b_table[1] > 10.0 and b_now[0] - b_now[1] > 10.0
    table = _table()
    out, moved = assign_table_to_geometry(table, x_table, x_now, _ISO)
    assert moved == {"x": {"A": "B", "B": "A"}}
    assert out["x"]["A"] is table["x"]["B"] and out["x"]["B"] is table["x"]["A"]
    assert out["x"]["C"] is table["x"]["C"]
    # The input is not changed.
    assert table["x"]["A"]["alpha_sum_mhz"] == 10.0


def test_nothing_moves_where_the_order_is_the_table_s():
    x = _rhombus(1.05)
    table = _table()
    out, moved = assign_table_to_geometry(table, x, _rhombus(1.06), _ISO)
    assert moved == {}
    assert out["x"] is table["x"]


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_a_rotated_or_translated_geometry_reads_the_same(seed):
    x_table, x_now = _rhombus(1.05), _rhombus(1.11)
    R = _random_rotation(seed)
    for now, expect in ((_rhombus(1.06), {}), (x_now, {"x": {"A": "B", "B": "A"}})):
        _out, moved = assign_table_to_geometry(_table(), x_table, now @ R.T + [3.0, -1.0, 2.0], _ISO)
        assert moved == expect


def test_the_ground_state_constants_decide_not_the_rigid_ones():
    """Labels go out by B_e - delta, as the observed B_0 were labelled: two
    axes 3 MHz apart rigidly, with corrections 5 MHz apart, keep the table's
    order only if the corrections do not reverse them."""
    x_table = _rhombus(1.05)
    k = float(rotational_constants_mhz(_rhombus(1.0), _MASSES)[0]) * 24.0   # MHz amu A^2
    # The stretch at which the rigid constants about y and x are 1.5 MHz apart.
    x_now = _rhombus(np.sqrt(1.0 / (24.0 * (1.5 / k + 1.0 / 28.0))))
    gap = float(np.subtract(*rotational_constants_mhz(x_now, _MASSES)[:2]))
    assert 1.0 < gap < 2.0
    # A small A correction keeps the order; one larger than the gap reverses it.
    _o, moved = assign_table_to_geometry(_table(da=1.0, db=1.0), x_table, x_now, _ISO)
    assert moved == {}
    _o, moved = assign_table_to_geometry(_table(da=1.0 + gap + 1.0, db=1.0), x_table, x_now, _ISO)
    assert moved == {"x": {"A": "B", "B": "A"}}


def test_a_symmetric_top_and_a_partial_table_are_left_alone():
    tri = np.array([[1.0, 0.0, 0.0], [-0.5, np.sqrt(3) / 2, 0.0], [-0.5, -np.sqrt(3) / 2, 0.0]])
    iso = [{"name": "t", "masses": [12.0, 12.0, 12.0]}]
    table = {"t": {"A": _entry(5.0), "B": _entry(2.0), "C": _entry(1.0)}}
    _o, moved = assign_table_to_geometry(table, tri, tri * [1.01, 1.0, 1.0], iso)
    assert moved == {}
    partial = {"x": {"B": _entry(2.0), "C": _entry(1.0)}}
    out, moved = assign_table_to_geometry(partial, _rhombus(1.05), _rhombus(1.11), _ISO)
    assert moved == {} and out["x"] is partial["x"]


# The HF/6-31G minimum of pyrimidine (the benchmark's theory cache,
# output/theory_geometries_hf_6-31g.json), atoms in dev/validation_molecules'
# order; enough to show the two species whose axes cross against r_e^SE.
_PYRIMIDINE_HF = np.array([
    [1.168470, 0.004766, 0.604636], [-0.005471, 0.016993, -0.020143],
    [-1.188031, 0.020419, 0.588280], [-1.199863, 0.011012, 1.921791],
    [-0.024138, -0.001969, 2.654610], [1.161701, -0.004707, 1.938174],
    [0.002022, 0.024584, -1.086883], [-2.160489, 0.014013, 2.393285],
    [-0.031583, -0.009565, 3.724567], [2.115655, -0.014516, 2.422944]])


def test_pyrimidine_s_two_crossing_species_are_found_and_no_other():
    from dev.validation_references import VALIDATION_SET
    from scripts.monofluoro_benchmark import build_isotopologues
    mol = next(m for m in VALIDATION_SET if m.key == "pyrimidine")
    isos = build_isotopologues(mol)
    # Corrections of the size HF gives there (alpha_sum / 2 ~ 45 / 41 / 22 MHz).
    table = {it["name"]: {"A": _entry(44.0), "B": _entry(38.0), "C": _entry(21.0)} for it in isos}
    _o, moved = assign_table_to_geometry(table, _PYRIMIDINE_HF, np.asarray(mol.geometry, float), isos)
    assert moved == {"[2-13C]": {"A": "B", "B": "A"}, "[5-13C]": {"A": "B", "B": "A"}}
    # And from the HF minimum to itself nothing moves.
    _o, moved = assign_table_to_geometry(table, _PYRIMIDINE_HF, _PYRIMIDINE_HF, isos)
    assert moved == {}


CONFIG = _ROOT / "dev" / "configs" / "water_analytic_endtoend.yaml"


def _bent(x, angle_deg):
    """Water (O first) with its H-O-H angle set, bonds kept, in the molecular plane."""
    x = np.asarray(x, dtype=float)
    o, h1, h2 = x
    u1, u2 = (h1 - o) / np.linalg.norm(h1 - o), (h2 - o) / np.linalg.norm(h2 - o)
    bis = (u1 + u2) / np.linalg.norm(u1 + u2)
    perp = (u1 - u2) / np.linalg.norm(u1 - u2)
    t = np.radians(angle_deg) / 2.0
    return np.array([o,
                     o + np.linalg.norm(h1 - o) * (np.cos(t) * bis + np.sin(t) * perp),
                     o + np.linalg.norm(h2 - o) * (np.cos(t) * bis - np.sin(t) * perp)])


def test_the_optimizer_applies_a_held_table_by_axis():
    """Water's two in-plane moments cross near a 90 degree H-O-H angle (O
    sits nearer the centre of mass along the C2 axis): a table held at 70
    degrees, applied at the fit's answer, gives A the table's B correction."""
    cfg = load_config(CONFIG)
    with contextlib.redirect_stdout(io.StringIO()):
        opt = build_optimizer_from_config(cfg, verbose=False, multistart=False)
        opt.run()
    assert opt._corr_table is not None
    geom, raw, info = opt._corr_table
    names = [str(i["name"]) for i in opt._raw_isotopologues]
    elems = [str(e) for e in opt.elems]
    assert elems[0] == "O"
    x70 = _bent(geom, 70.0)
    for it in opt._raw_isotopologues:
        b70 = rotational_constants_mhz(x70, it["masses"])
        bnow = rotational_constants_mhz(opt.coords, it["masses"])
        assert b70[0] - b70[1] > 1e3 and bnow[0] - bnow[1] > 1e3
    table = {n: {"A": _entry(100.0), "B": _entry(40.0), "C": _entry(20.0)} for n in names}
    opt._corr_table = (x70, table, info)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        opt._apply_harmonic_alpha_corrections()
    log = buf.getvalue()
    for n in names:
        assert f"{n}: its principal axes are ordered differently" in log
    swapped = {str(i["name"]): np.asarray(i["obs_constants"], float).copy()
               for i in opt.spectral.isotopologues}
    # The same table held where it was built: nothing moves.
    opt._corr_table = (copy.deepcopy(opt.coords), table, info)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        opt._apply_harmonic_alpha_corrections()
    assert "ordered differently" not in buf.getvalue()
    # A takes B's correction and B takes A's (100 and 40 MHz); C is untouched.
    want = {0: 40.0 - 100.0, 1: 100.0 - 40.0, 2: 0.0}
    for iso in opt.spectral.isotopologues:
        diff = swapped[str(iso["name"])] - np.asarray(iso["obs_constants"], float)
        for k, c in enumerate(iso["component_indices"]):
            assert abs(diff[k] - want[int(c)]) < 1e-6, (iso["name"], c, diff[k])
