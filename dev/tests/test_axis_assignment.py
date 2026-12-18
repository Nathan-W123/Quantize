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
from backend.spectral.harmonic_alpha import assign_table_to_geometry, describe_moved  # noqa: E402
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


@pytest.mark.parametrize("ratio, moves", [(1.5, False), (2.5, True)])
def test_the_correction_is_half_the_alpha_sum(ratio, moves):
    """delta = alpha_sum / 2 (vpt2_delta_b): an alpha_sum difference of 1.5
    gaps is a correction difference of 0.75 of one, which keeps the order;
    2.5 gaps (1.25) reverses it."""
    x_table = _rhombus(1.05)
    k = float(rotational_constants_mhz(_rhombus(1.0), _MASSES)[0]) * 24.0
    x_now = _rhombus(np.sqrt(1.0 / (24.0 * (1.5 / k + 1.0 / 28.0))))
    gap = float(np.subtract(*rotational_constants_mhz(x_now, _MASSES)[:2]))
    table = {"x": {"A": {"alpha_sum_mhz": 2.0 + ratio * gap}, "B": {"alpha_sum_mhz": 2.0},
                   "C": {"alpha_sum_mhz": 1.0}}}
    _o, moved = assign_table_to_geometry(table, x_table, x_now, _ISO)
    assert moved == ({"x": {"A": "B", "B": "A"}} if moves else {})
    # A delta_mhz entry is read as the targets read it: before alpha_sum_mhz.
    table["x"]["A"] = {"delta_mhz": 1.0 + 1.25 * gap, "alpha_sum_mhz": 0.0}
    table["x"]["B"] = {"delta_mhz": 1.0}
    _o, moved = assign_table_to_geometry(table, x_table, x_now, _ISO)
    assert moved == {"x": {"A": "B", "B": "A"}}


def _octahedron(a, b, c):
    """Six equal masses at +-a, +-b, +-c on x, y, z: moments 2m(b^2 + c^2),
    2m(a^2 + c^2), 2m(a^2 + b^2) about x, y, z, set independently."""
    return np.array([[a, 0, 0], [-a, 0, 0], [0, b, 0], [0, -b, 0], [0, 0, c], [0, 0, -c]], float)


def test_three_labels_that_turn_over_each_go_to_their_own_axis():
    """The table's a, b, c axes on x, y, z; here x has the largest moment, y
    the smallest: A takes B's entry, B takes C's, C takes A's (a three-cycle,
    which a swap cannot tell from its inverse)."""
    iso = [{"name": "o", "masses": [12.0] * 6}]
    table = {"o": {"A": _entry(5.0), "B": _entry(2.0), "C": _entry(1.0)}}
    out, moved = assign_table_to_geometry(table, _octahedron(1.3, 1.2, 1.1),
                                          _octahedron(1.1, 1.3, 1.2), iso)
    assert moved == {"o": {"A": "B", "B": "C", "C": "A"}}
    assert out["o"]["A"] is table["o"]["B"] and out["o"]["B"] is table["o"]["C"]
    assert out["o"]["C"] is table["o"]["A"]
    lines = describe_moved({"o": moved["o"], "p": {"A": "B", "B": "A"}})
    assert lines == [
        "o: its principal axes are ordered differently here than at the correction level's "
        "minimum; A takes the B correction, B takes the C correction, C takes the A correction.",
        "p: its principal axes are ordered differently here than at the correction level's "
        "minimum; A takes the B correction, B takes the A correction."]


@pytest.mark.parametrize("noise", [1e-6, 1e-5, 1e-4])
def test_a_symmetric_top_from_an_optimiser_is_left_alone(noise):
    """A theory minimum is a symmetric top only to its convergence: methyl
    chloride with noise on both geometries, and B and C corrections 0.01 MHz
    apart either way, keeps its labels (at a 1e-9 threshold it swapped them
    whenever the difference had one sign)."""
    from dev.monofluoro_references import METHYL_CHLORIDE as mol
    x0 = np.asarray(mol.geometry, float)
    iso = [{"name": "ch3cl", "masses": list(mol.masses)}]
    rng = np.random.default_rng(7)
    for _ in range(20):
        for d_bc in (0.01, -0.01):
            table = {"ch3cl": {"A": _entry(80.0), "B": _entry(20.0 + d_bc), "C": _entry(20.0)}}
            _o, moved = assign_table_to_geometry(
                table, x0 + rng.normal(0.0, noise, x0.shape),
                x0 + rng.normal(0.0, noise, x0.shape), iso)
            assert moved == {}


def test_a_symmetric_top_and_a_partial_table_are_left_alone():
    tri = np.array([[1.0, 0.0, 0.0], [-0.5, np.sqrt(3) / 2, 0.0], [-0.5, -np.sqrt(3) / 2, 0.0]])
    iso = [{"name": "t", "masses": [12.0, 12.0, 12.0]}]
    table = {"t": {"A": _entry(5.0), "B": _entry(2.0), "C": _entry(1.0)}}
    _o, moved = assign_table_to_geometry(table, tri, tri * [1.01, 1.0, 1.0], iso)
    assert moved == {}
    partial = {"x": {"B": _entry(2.0), "C": _entry(1.0)}}
    notes = []
    out, moved = assign_table_to_geometry(partial, _rhombus(1.05), _rhombus(1.11), _ISO, notes=notes)
    assert moved == {} and out["x"] is partial["x"]
    # ... but named, where its axes did cross; not where they did not.
    assert notes == ["x"]
    notes = []
    assign_table_to_geometry(partial, _rhombus(1.05), _rhombus(1.06), _ISO, notes=notes)
    assert notes == []
    # A geometry that is not finite changes nothing.
    out, moved = assign_table_to_geometry(_table(), _rhombus(1.05), _rhombus(1.11) * np.nan, _ISO)
    assert moved == {}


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


def _water_fit():
    cfg = load_config(CONFIG)
    with contextlib.redirect_stdout(io.StringIO()):
        opt = build_optimizer_from_config(cfg, verbose=False, multistart=False)
        opt.run()
    return opt


def test_the_optimizer_applies_a_held_table_by_axis(monkeypatch):
    """Water's two in-plane moments cross near a 90 degree H-O-H angle (O
    sits nearer the centre of mass along the C2 axis): a table held at 70
    degrees, applied at the fit's answer, gives A the table's B correction."""
    import backend.spectral.harmonic_alpha as ha
    opt = _water_fit()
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
    calls = []
    real = ha.assign_table_to_geometry
    monkeypatch.setattr(ha, "assign_table_to_geometry",
                        lambda *a, **k: calls.append(a) or real(*a, **k))
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        opt._apply_harmonic_alpha_corrections()
    monkeypatch.setattr(ha, "assign_table_to_geometry", real)
    log = buf.getvalue()
    for n in names:
        assert f"{n}: its principal axes are ordered differently" in log
    # From where the table was built, to where the fit is.
    (_tbl, x_from, x_to, _isos), = calls
    assert x_from is x70 and np.array_equal(x_to, opt.coords)
    # The assignment in force, and whether the answer still has it.
    assert opt._held_moved == {n: {"A": "B", "B": "A"} for n in names}
    assert opt.held_assignment_stale() is False
    assert opt.held_assignment_stale(coords=x70) is True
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
    # Back at 70 degrees, the answer would have crossed after its last
    # assignment: the report says so.
    opt.coords = x70.copy()
    note = opt.held_corrections_note()
    assert note is not None and "ordered differently at this answer" in note


def test_the_refresh_does_not_call_a_crossed_assignment_settled():
    """refresh_hessian_at_answer runs another pass while the held table's
    assignment at the answer differs from the one in force, and reports
    settled only when it does not."""
    opt = _water_fit()
    with contextlib.redirect_stdout(io.StringIO()):
        first = opt.refresh_hessian_at_answer(max_passes=3)
    assert first["settled"] is True and first["passes"] == 1
    opt.held_assignment_stale = lambda coords=None: True
    with contextlib.redirect_stdout(io.StringIO()):
        again = opt.refresh_hessian_at_answer(max_passes=2)
    assert again["passes"] == 2 and again["settled"] is False


def _start_kwargs():
    from runner.run_generic import build_run_inputs
    with contextlib.redirect_stdout(io.StringIO()):
        inputs = build_run_inputs(load_config(CONFIG), verbose=False)
    return inputs


def test_a_nudged_start_takes_its_first_assignment_where_it_is_told(monkeypatch):
    """quantize run nudges its later starts by N(0, 0.03 A) per coordinate,
    and close axes cross under the nudge: aziridine's ND (A - B 0.5%) and 15N
    (4%) were fitted for a whole pass with their A and B corrections swapped
    at HF/6-31G, which moved where the refresh's Hessian landed and the answer
    by 0.27 mA (T-153). The first assignment is made at
    held_assignment_coords; the next ones (each refresh) at the fit's own
    geometry."""
    import backend.spectral.harmonic_alpha as ha
    from backend.quantize import MolecularOptimizer
    fit = _water_fit()
    geom, _raw, info = fit._corr_table
    names = [str(i["name"]) for i in fit._raw_isotopologues]
    x70 = _bent(geom, 70.0)
    table = {n: {"A": _entry(100.0), "B": _entry(40.0), "C": _entry(20.0)} for n in names}
    inputs = _start_kwargs()
    kw = {k: v for k, v in inputs["optimizer_kwargs"].items() if k not in ("base_workdir", "job_name")}
    kw.update(held_correction_table=(x70, table, info), held_assignment_coords=x70)
    with contextlib.redirect_stdout(io.StringIO()):
        opt = MolecularOptimizer(coords=fit.coords.copy(), elems=inputs["elems"],
                                 isotopologues=inputs["isotopologues"], **kw)
    assert opt._corr_table is not None and opt._corr_table[0] is x70
    calls = []
    real = ha.assign_table_to_geometry
    monkeypatch.setattr(ha, "assign_table_to_geometry",
                        lambda *a, **k: calls.append(np.array(a[2], dtype=float)) or real(*a, **k))
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        opt.run()
    # First: at the given geometry, where the table's order holds, so the
    # fit's first Hessian keeps every correction on its label.
    assert np.array_equal(calls[0], x70)
    assert "ordered differently" not in buf.getvalue().split("[harmonic-alpha]")[0]
    # The fit's own geometry orders them the other way: the next assignment
    # (as at a refresh) is made there, and only that once.
    n = len(calls)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        opt._apply_harmonic_alpha_corrections()
    applied = calls[n]
    assert np.array_equal(applied, opt.coords) and not np.array_equal(applied, x70)
    assert opt._held_moved == {n_: {"A": "B", "B": "A"} for n_ in names}
    assert "ordered differently" in buf.getvalue()
    assert opt.held_assignment_stale() is False


def test_quantize_run_gives_every_start_its_first_start_to_assign_at(monkeypatch, tmp_path):
    """run_multistart hands each start the first start's geometry for the held
    table's first assignment, not its own nudge."""
    import backend.multistart as MS
    inputs = _start_kwargs()
    assert len(inputs["starts"]) >= 2
    seen = []
    monkeypatch.setattr(MS, "_run_one_start", lambda p: seen.append(p) or None)
    kw = {**inputs["optimizer_kwargs"], "base_workdir": str(tmp_path)}
    with contextlib.redirect_stdout(io.StringIO()):
        try:
            MS.run_multistart(inputs["starts"], inputs["elems"], inputs["isotopologues"], kw,
                              max_workers=1)
        except Exception:  # pylint: disable=broad-except
            pass  # the patched worker returns no result; only its inputs matter here
    assert len(seen) == len(inputs["starts"])
    first = np.asarray(seen[0]["coords"], dtype=float)
    assert not np.allclose(np.asarray(seen[1]["coords"], dtype=float), first)
    for p in seen:
        okw = p["optimizer_kwargs"]
        assert okw.get("held_correction_table") is not None
        assert np.array_equal(np.asarray(okw["held_assignment_coords"], dtype=float), first)
