"""Bond-class offsets in the engine: the tilted surface (page item 20, D-273).

backend.spectral.bond_offset_tilt tilts the quantum surface, E' = E - sum tau r,
so its minimum carries the offset-corrected bond lengths, and quantize run fits
on it by default where a level has a shipped offsets table. These tests pin:
the tilt's analytic derivatives, that the refined tau put the tilted minimum on
its targets, that only the fit's backend is tilted (the corrections stay on the
real surface), the shipped table's provenance (never a held-out molecule; equal
to a fresh computation when the theory cache exists), and the config switch.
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

WATER = np.array([[0.0, 0.0, 0.0], [0.0, 0.7572, 0.5865], [0.0, -0.7572, 0.5865]])
ELEMS = ["O", "H", "H"]


def _water_min():
    """The analytic surface's minimum (scipy; the backend has no optimiser)."""
    from scipy.optimize import minimize

    be = get_backend("analytic_water")(elems=ELEMS)

    def f(flat):
        r = be.run_gradient(flat.reshape(-1, 3))
        return float(r.energy), np.ravel(r.gradient_bohr) * ANG_TO_BOHR

    x = minimize(f, WATER.ravel(), jac=True, method="BFGS", options={"gtol": 1e-11}).x.reshape(-1, 3)
    return be, x, np.asarray(be.run_hessian(x).hessian_bohr, dtype=float)


def _oh(x):
    x = np.asarray(x, dtype=float)
    return np.linalg.norm(x[1] - x[0]), np.linalg.norm(x[2] - x[0])


def test_tilt_terms_match_finite_differences():
    rng = np.random.default_rng(3)
    x = WATER + rng.normal(0.0, 0.02, WATER.shape)
    pairs = [(0, 1), (0, 2), (1, 2)]
    tau = np.array([0.013, -0.021, 0.004])
    e0, g, H = T.tilt_terms(x, pairs, tau)
    h = 1e-5
    fd_g = np.zeros(x.size)
    fd_H = np.zeros((x.size, x.size))
    for k in range(x.size):
        dx = np.zeros(x.size)
        dx[k] = h
        ep, gp, _ = T.tilt_terms(x + dx.reshape(x.shape), pairs, tau)
        em, gm, _ = T.tilt_terms(x - dx.reshape(x.shape), pairs, tau)
        fd_g[k] = (ep - em) / (2 * h * ANG_TO_BOHR)
        fd_H[:, k] = (gp - gm) / (2 * h * ANG_TO_BOHR)
    assert np.allclose(g, fd_g, atol=1e-9)
    assert np.allclose(H, fd_H, atol=1e-7)
    # E_t = -sum tau r with r in bohr
    r, _ = T.bond_rows(x, pairs)
    assert e0 == pytest.approx(-float(tau @ r), abs=1e-14)


def test_tilted_backend_adds_the_tilt_and_has_no_optimiser():
    be = get_backend("analytic_water")(elems=ELEMS)
    pairs, tau = [(0, 1), (0, 2)], [0.01, 0.01]
    tb = T.TiltedBackend(be, pairs, tau)
    x = WATER + 0.01
    real, tilted = be.run_hessian(x), tb.run_hessian(x)
    e, g, H = T.tilt_terms(x, pairs, tau)
    assert tilted.energy == pytest.approx(real.energy + e)
    assert np.allclose(tilted.gradient_bohr, np.ravel(real.gradient_bohr) + g)
    assert np.allclose(tilted.hessian_bohr, real.hessian_bohr + H)
    rg = tb.run_gradient(x)
    assert np.allclose(rg.gradient_bohr, np.ravel(be.run_gradient(x).gradient_bohr) + g)
    assert not callable(getattr(tb, "optimise", None))
    assert tb.name == be.name


def test_fit_tilt_puts_the_tilted_minimum_on_its_targets():
    """The refined tau make the tilted surface's minimum carry the targets --
    checked by minimising the tilted energy independently (scipy), symmetry free."""
    from scipy.optimize import minimize

    be, x0, H0 = _water_min()
    r0 = _oh(x0)[0]
    targets = np.array([r0 - 0.010, r0 - 0.010])
    fit = T.fit_tilt(be, x0, H0, [(0, 1), (0, 2)], targets)
    assert fit["converged"] and fit["max_miss_ang"] < 2e-5
    tb = T.TiltedBackend(be, [(0, 1), (0, 2)], fit["tau_ha_per_bohr"])

    def f(flat):
        r = tb.run_gradient(flat.reshape(-1, 3))
        return float(r.energy), np.ravel(r.gradient_bohr) * ANG_TO_BOHR

    sol = minimize(f, x0.ravel(), jac=True, method="BFGS", options={"gtol": 1e-10})
    a, b = _oh(sol.x.reshape(-1, 3))
    assert a == pytest.approx(targets[0], abs=3e-5)
    assert b == pytest.approx(targets[1], abs=3e-5)


def test_setup_tilt_reports_and_respects_the_setting():
    be, x0, H0 = _water_min()
    table = {"testm/testb": {"classes": {"H-O": {"offset_ang": 0.008, "n": 1, "members": ["x"]}},
                             "pool": ["x"]}}
    with contextlib.redirect_stdout(io.StringIO()):
        tilt, info = T.setup_tilt(be, ELEMS, x0, H0, "TESTM", "TESTB", "auto", table=table)
    assert info["applied"] and tilt["level"] == "testm/testb"
    assert [r["class"] for r in info["bonds"]] == ["H-O", "H-O"]
    for row in info["bonds"]:
        assert row["target_ang"] == pytest.approx(row["theory_ang"] - 0.008, abs=2e-4)
    none, info = T.setup_tilt(be, ELEMS, x0, H0, "testm", "testb", "off", table=table)
    assert none is None and info["reason"] == "bond_offsets: false"
    none, info = T.setup_tilt(be, ELEMS, x0, H0, "other", "level", "auto", table=table)
    assert none is None and "no bond-class offsets" in info["reason"]
    with pytest.raises(ValueError, match="no bond-class offsets"):
        T.setup_tilt(be, ELEMS, x0, H0, "other", "level", "on", table=table)
    uncovered = {"testm/testb": {"classes": {"C-H": {"offset_ang": 0.01, "n": 1, "members": ["x"]}}}}
    none, info = T.setup_tilt(be, ELEMS, x0, H0, "testm", "testb", "auto", table=uncovered)
    assert none is None and "no covalent bond" in info["reason"]


def test_only_the_fit_backend_is_tilted():
    """Corrections stay on the real surface: _corr_backend is the real backend."""
    from backend.quantize import MolecularOptimizer

    iso = {"name": "H2-16O", "masses": [15.99491461956, 1.00782503207, 1.00782503207],
           "obs_constants": [835840.3, 435351.7, 278138.7], "sigma_constants": [0.2, 0.2, 0.2],
           "alpha_constants": [0.0, 0.0, 0.0], "component_indices": [0, 1, 2]}
    tilt = {"pairs": [[0, 1], [0, 2]], "tau_ha_per_bohr": [0.01, 0.01], "level": "x/y"}
    with contextlib.redirect_stdout(io.StringIO()):
        opt = MolecularOptimizer(elems=ELEMS, coords=WATER, isotopologues=[iso], quantum_backend="analytic_water",
                                 harmonic_from_hessian=True, coordinate_mode="cartesian", quantum_tilt=tilt)
    assert isinstance(opt._backend, T.TiltedBackend)
    assert opt._corr_backend is not None and not isinstance(opt._corr_backend, T.TiltedBackend)
    assert opt.quantum_tilt["level"] == "x/y"
    with pytest.raises(ValueError, match="atom"):
        with contextlib.redirect_stdout(io.StringIO()):
            MolecularOptimizer(elems=ELEMS, coords=WATER, isotopologues=[iso], quantum_backend="analytic_water",
                               quantum_tilt={"pairs": [[0, 7]], "tau_ha_per_bohr": [0.0]})


def test_shipped_table_never_pools_a_held_out_molecule():
    from dev.validation_references import VALIDATION_SET

    levels = T.load_table()
    assert levels, "the shipped offsets table is missing"
    held = {m.key for m in VALIDATION_SET}
    for key, entry in levels.items():
        assert not set(entry["pool"]) & held, key
        for cls, c in entry["classes"].items():
            assert set(c["members"]) <= set(entry["pool"]), (key, cls)
            assert c["n"] >= 1


@pytest.mark.parametrize("method,basis", [("hf", "6-31g"), ("b3lyp", "6-31g(d)")])
def test_shipped_table_equals_the_rebuilt_one(method, basis):
    """Recomputed from the pool's r_e structures and the theory cache, when the
    cache exists (scripts/build_bond_offset_table.py writes both)."""
    tag = f"{method}_{basis}".replace("(", "").replace(")", "")
    cache = _ROOT / "output" / f"theory_geometries_{tag}.json"
    entry = T.load_table().get(f"{method}/{basis}")
    if entry is None or not cache.exists():
        pytest.skip(f"no table or no theory cache for {method}/{basis}")
    theory = json.loads(cache.read_text())
    if not all(k in theory for k in entry["pool"]):
        pytest.skip("theory cache does not hold the whole pool")
    import scripts.build_bond_offset_table as BUILD
    scored, references = BUILD.pool_molecules()
    pool = [m for m in [*scored, *references] if m.key in entry["pool"]]
    classes, keys = BUILD.table_from(theory, pool, [])
    assert keys == entry["pool"] and set(classes) == set(entry["classes"])
    for cls, c in classes.items():
        assert entry["classes"][cls]["offset_ang"] == pytest.approx(c["offset_ang"], abs=1e-9), cls
        assert entry["classes"][cls]["n"] == c["n"], cls


def test_shipped_offsets_are_the_means_of_their_recorded_errors():
    """Needs no theory cache: each class's offset is the mean over its bonds of the
    errors the table lists by molecule."""
    for key, entry in T.load_table().items():
        for cls, c in entry["classes"].items():
            errs = [e for v in c["errors_ang"].values() for e in v]
            assert set(c["errors_ang"]) == set(c["members"]) and len(errs) == c["n"], (key, cls)
            assert c["offset_ang"] == pytest.approx(np.mean(errs), abs=1e-12), (key, cls)


#: The refitted table (D-497), mA and bonds. A change here changes every default fit.
OFFSETS = {
    "hf/6-31g": {"C-C": (-3.07, 17), "C-Cl": (74.08, 4), "C-F": (30.09, 5), "C-H": (-10.51, 41), "C-N": (-2.90, 3),
                 "C-O": (13.16, 9), "C-S": (79.19, 5), "H-N": (-14.35, 5), "H-O": (-7.39, 3), "O-O": (-0.92, 2)},
    "b3lyp/6-31g(d)": {"C-C": (4.64, 17), "C-Cl": (28.25, 4), "C-F": (4.17, 5), "C-H": (6.29, 41), "C-N": (6.05, 3),
                       "C-O": (4.78, 9), "C-S": (21.37, 6), "H-N": (7.20, 5), "H-O": (12.92, 4), "O-O": (-4.20, 3)}}


def test_shipped_offsets_are_the_recorded_ones():
    levels = T.load_table()
    assert set(levels) == set(OFFSETS)
    for key, want in OFFSETS.items():
        got = {c: (1e3 * v["offset_ang"], v["n"]) for c, v in levels[key]["classes"].items()}
        assert set(got) == set(want), key
        for c, (ma, n) in want.items():
            assert got[c][0] == pytest.approx(ma, abs=0.006) and got[c][1] == n, (key, c)


def test_every_pool_molecule_gives_each_class_its_pooled_bonds():
    """Needs no theory cache: the errors listed for a molecule are one per named bond
    of that class, in every molecule of the pool, and none are filed elsewhere."""
    import scripts.build_bond_offset_table as BUILD
    from backend.spectral.bond_offsets import bond_classes_of
    scored, references = BUILD.pool_molecules()
    by_key = {m.key: m for m in [*scored, *references]}
    for key, entry in T.load_table().items():
        want = {}
        for k in entry["pool"]:
            for cls in bond_classes_of(by_key[k]).values():
                want.setdefault(cls, {}).setdefault(k, 0)
                want[cls][k] += 1
        got = {cls: {k: len(v) for k, v in c["errors_ang"].items()} for cls, c in entry["classes"].items()}
        assert got == want, key


def test_config_setting_is_validated_and_refused_where_no_table():
    from runner.run_generic import translate_config
    from runner.usability import ConfigError, validate_config

    cfg = copy.deepcopy(yaml.safe_load((_ROOT / "dev" / "configs" / "water_analytic_endtoend.yaml").read_text()))
    cfg["bond_offsets"] = "sometimes"
    with pytest.raises(ConfigError, match="bond_offsets"):
        validate_config(cfg)
    cfg["bond_offsets"] = True        # analytic water runs at no level with a table
    with pytest.raises(ConfigError, match="no bond-class offsets"):
        with contextlib.redirect_stdout(io.StringIO()):
            translate_config(cfg)
    cfg["bond_offsets"] = "auto"
    with contextlib.redirect_stdout(io.StringIO()):
        assert translate_config(cfg)["bond_offsets"] == "auto"
    cfg.pop("bond_offsets")
    with contextlib.redirect_stdout(io.StringIO()):
        assert translate_config(cfg)["bond_offsets"] == "auto"


def test_resolve_setting_values():
    assert T.resolve_setting(None) == "auto"
    assert T.resolve_setting(True) == "on" and T.resolve_setting("yes") == "on"
    assert T.resolve_setting(False) == "off" and T.resolve_setting("off") == "off"
    with pytest.raises(ValueError):
        T.resolve_setting("maybe")


def test_refinement_receives_the_minimums_point_group(monkeypatch):
    """setup_tilt hands fit_tilt the point group's projector (a property, not a
    method: calling it raised, a bare except hid it, and no step kept symmetry)."""
    be, x0, H0 = _water_min()
    seen = {}
    real = T.fit_tilt

    def spy(*a, **k):
        seen["sym"] = k.get("sym_projection")
        return real(*a, **k)

    monkeypatch.setattr(T, "fit_tilt", spy)
    table = {"testm/testb": {"classes": {"H-O": {"offset_ang": 0.008, "n": 1, "members": ["x"]}},
                             "pool": ["x"]}}
    with contextlib.redirect_stdout(io.StringIO()):
        _, info = T.setup_tilt(be, ELEMS, x0, H0, "testm", "testb", "auto", table=table)
    assert info["point_group"] == "C2v"
    P = seen["sym"]
    assert P is not None and P.shape == (9, 9) and np.allclose(P @ P, P, atol=1e-10)


def test_corrections_read_the_real_surface_under_a_tilt():
    """The fit's backend is tilted; the corrections' fallback Hessian, the
    anharmonic Hessians and the distortion predictions read the real surface."""
    from backend.quantize import MolecularOptimizer

    iso = {"name": "H2-16O", "masses": [15.99491461956, 1.00782503207, 1.00782503207],
           "obs_constants": [835840.3, 435351.7, 278138.7], "sigma_constants": [0.2, 0.2, 0.2],
           "alpha_constants": [0.0, 0.0, 0.0], "component_indices": [0, 1, 2]}
    tilt = {"pairs": [[0, 1], [0, 2]], "tau_ha_per_bohr": [0.02, 0.02], "level": "x/y"}
    with contextlib.redirect_stdout(io.StringIO()):
        opt = MolecularOptimizer(elems=ELEMS, coords=WATER, isotopologues=[iso], quantum_backend="analytic_water",
                                 harmonic_from_hessian=True, coordinate_mode="cartesian", quantum_tilt=tilt)
    real = opt._real_backend()
    assert not isinstance(real, T.TiltedBackend) and real is opt._backend._inner
    x = WATER + 0.003
    H_tilted = opt._backend.run_hessian(x).hessian_bohr
    assert np.allclose(opt._real_surface_hessian(H_tilted, x), real.run_hessian(x).hessian_bohr, atol=1e-12)
    with contextlib.redirect_stdout(io.StringIO()):
        plain = MolecularOptimizer(elems=ELEMS, coords=WATER, isotopologues=[iso], quantum_backend="analytic_water",
                                   harmonic_from_hessian=True, coordinate_mode="cartesian")
    assert plain._real_backend() is plain._backend
    assert plain._real_surface_hessian(H_tilted, x) is H_tilted


def test_true_is_refused_where_the_offsets_cannot_apply():
    """bond_offsets: true at a level with a table, but without the held
    corrections the tilt starts from, is a config error, not a run-time note."""
    from runner.run_generic import translate_config
    from runner.usability import ConfigError

    cfg = copy.deepcopy(yaml.safe_load((_ROOT / "dev" / "configs" / "water_analytic_endtoend.yaml").read_text()))
    cfg["quantum"] = {"backend": "pyscf_hf", "method": "hf", "basis": "6-31g"}
    cfg["rovibrational_corrections"]["harmonic_from_hessian"] = False
    cfg["bond_offsets"] = True
    import dev.pyscf_backend  # noqa: F401  registers pyscf_hf
    with pytest.raises(ConfigError, match="harmonic_from_hessian"):
        with contextlib.redirect_stdout(io.StringIO()):
            translate_config(cfg)
    cfg["rovibrational_corrections"]["harmonic_from_hessian"] = True
    cfg["rovibrational_corrections"]["correction_method"] = "hf"
    cfg["rovibrational_corrections"]["correction_basis"] = "sto-3g"
    with pytest.raises(ConfigError, match="separate level"):
        with contextlib.redirect_stdout(io.StringIO()):
            translate_config(cfg)
    cfg["bond_offsets"] = "auto"
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        translate_config(cfg)
    assert "not applied: the corrections are at a separate level" in buf.getvalue()


def test_table_pool_holds_every_equilibrium_reference_and_nothing_else():
    """Checkable on a clean checkout (D-493): the four scored molecules with an r_e
    structure and every calibration-only reference, less those whose theory minimum
    is another conformer, which the table names."""
    sys.argv = [sys.argv[0], "method=hf", "basis=6-31g"]
    import scripts.build_bond_offset_table as BUILD

    scored, references = BUILD.pool_molecules()
    assert len(scored) == 4 and len(references) == 32
    want = {m.key for m in [*scored, *references]}
    levels = T.load_table()
    assert set(levels) == {"hf/6-31g", "b3lyp/6-31g(d)"}
    for key, entry in levels.items():
        assert entry["reference"] == "r_e", key
        out = want - set(entry["pool"])
        assert set(entry["pool"]) <= want, key
        assert out == ({"hydrogen_peroxide", "isothiocyanic_acid"} if key == "hf/6-31g" else set()), key
        assert all(f"{k} left out" in entry["calibration_left_out"] for k in out), key


def test_a_slightly_asymmetric_minimum_gets_equal_tilts_on_equivalent_bonds():
    """A minimum converged to ~1e-5 A is not exactly symmetric. The refinement's
    steps keep the point group, so unequal targets on equivalent bonds cannot be
    reached; solved freely, tau put an unbounded antisymmetric tilt there
    (B3LYP formaldehyde: -1.33 / +1.32 Ha/bohr on its C-H bonds, a 2.2 Ha/bohr
    force the steps never saw, and a fit stuck at 274 MHz). Targets now come
    from the symmetrised minimum and tau is equal on equivalent bonds."""
    be, x0, H0 = _water_min()
    x = x0.copy()
    x[1] += 3e-5 * (x0[1] - x0[0]) / np.linalg.norm(x0[1] - x0[0])   # O-H1 0.03 mA longer
    table = {"testm/testb": {"classes": {"H-O": {"offset_ang": 0.008, "n": 1, "members": ["x"]}},
                             "pool": ["x"]}}
    with contextlib.redirect_stdout(io.StringIO()):
        tilt, info = T.setup_tilt(be, ELEMS, x, H0, "testm", "testb", "auto", table=table)
    assert info["applied"] and info["point_group"] == "C2v"
    tau = np.asarray(tilt["tau_ha_per_bohr"])
    assert abs(tau[0] - tau[1]) < 1e-9 * abs(tau[0])
    assert np.abs(tau).max() < 0.1                         # ~ k * 8 mA, not Ha/bohr-sized
    assert abs(tilt["targets_ang"][0] - tilt["targets_ang"][1]) < 1e-9     # vs the 3e-5 asymmetry
    assert info["setup"]["max_gradient_ha_per_bohr"] < 2e-4
    # The tilted surface's minimum, found without any symmetry, is where the
    # setup says: both O-H on the (equal) target.
    from scipy.optimize import minimize

    tb = T.TiltedBackend(be, tilt["pairs"], tau)

    def f(flat):
        r = tb.run_gradient(flat.reshape(-1, 3))
        return float(r.energy), np.ravel(r.gradient_bohr) * ANG_TO_BOHR

    xt = minimize(f, x.ravel(), jac=True, method="BFGS", options={"gtol": 1e-11}).x.reshape(-1, 3)
    assert np.allclose(_oh(xt), tilt["targets_ang"][:2], atol=2e-6)


def test_a_tilt_that_does_not_converge_is_not_applied(monkeypatch):
    """A refinement that misses its targets or leaves a force is not applied:
    the fit runs untilted and the run says why."""
    be, x0, H0 = _water_min()
    real = T.fit_tilt

    def broken(*a, **k):
        out = real(*a, **k)
        out.update(converged=False, max_gradient_ha_per_bohr=2.2)
        return out

    monkeypatch.setattr(T, "fit_tilt", broken)
    table = {"testm/testb": {"classes": {"H-O": {"offset_ang": 0.008, "n": 1, "members": ["x"]}},
                             "pool": ["x"]}}
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        tilt, info = T.setup_tilt(be, ELEMS, x0, H0, "testm", "testb", "auto", table=table)
    assert tilt is None and not info["applied"]
    assert "did not converge" in info["reason"] and "WARNING" in buf.getvalue()


def test_targets_are_orbit_means_whatever_the_detected_frame():
    """The detected symmetry frame can be ~1.5 deg off a minimum converged to
    1e-6 A; projecting the misaligned molecule shortened its bonds by up to
    0.3 mA, and the targets with them (verifier, T-144). The minimum is now
    rotated into the frame first: symmetrised bonds equal their orbit's mean."""
    from scipy.spatial.transform import Rotation
    from backend.symmetry import create_symmetry

    elems = ["C", "O", "H", "H"]
    x = np.array([[0, 0, -0.528], [0, 0, 0.682], [0, 0.9367, -1.1117], [0, -0.9367, -1.1117]], float)
    pairs = [(0, 1), (0, 2), (0, 3)]
    orbits = [[0], [1, 2]]

    def bonds(y):
        return np.array([np.linalg.norm(y[j] - y[i]) for i, j in pairs])

    rng = np.random.default_rng(1)
    worst_plain = worst = 0.0
    for _ in range(60):
        R = Rotation.random(random_state=int(rng.integers(1 << 31))).as_matrix()
        xr = x @ R.T + rng.normal(0.0, 1e-6, x.shape)
        s = create_symmetry("auto", elems, xr)
        b0 = bonds(xr)
        mean = np.array([b0[o].mean() for o in orbits for _ in o])
        worst_plain = max(worst_plain, np.abs(bonds(s.symmetrize(xr)) - mean).max())
        xs, _ = T._symmetrised_minimum(s, xr, np.eye(12))
        worst = max(worst, np.abs(bonds(xs) - mean).max())
    assert worst_plain > 1e-4            # the misaligned frame does occur here
    assert worst < 1e-8


def test_the_symmetrised_minimum_carries_its_hessian_with_it():
    from scipy.spatial.transform import Rotation
    from backend.symmetry import create_symmetry

    be, x0, H0 = _water_min()
    R = Rotation.from_euler("xyz", [0.3, -0.7, 1.1]).as_matrix()
    xr = x0 @ R.T + np.random.default_rng(2).normal(0.0, 1e-6, x0.shape)
    Hr = np.asarray(be.run_hessian(xr).hessian_bohr, dtype=float)
    s = create_symmetry("auto", ELEMS, xr)
    xs, Hs = T._symmetrised_minimum(s, xr, Hr)
    Hdirect = np.asarray(be.run_hessian(xs).hessian_bohr, dtype=float)
    assert np.abs(Hs - Hdirect).max() < 1e-4 * np.abs(Hdirect).max()


def test_fit_tilt_refuses_an_unsymmetrised_start_under_a_projector():
    from backend.symmetry import create_symmetry

    be, x0, H0 = _water_min()
    s = create_symmetry("auto", ELEMS, x0)
    x = x0.copy()
    x[1, 1] += 1e-4
    with pytest.raises(ValueError, match="symmetrise it first"):
        T.fit_tilt(be, x, H0, [(0, 1), (0, 2)], [0.95, 0.95], sym_projection=np.asarray(s.projection))


def test_the_step_model_stays_positive_definite_under_a_floor():
    """A tilt can flatten a soft mode of the model (HF ammonia's umbrella); an
    indefinite model steps uphill, so the refinement floors its curvature."""
    V = np.eye(3)
    H = np.diag([1.0, 0.2, -0.01])
    g = np.array([0.0, 0.0, 1e-3])
    step_free = -T._newton_inverse(H, V) @ g
    step = -T._newton_inverse(H, V, floor=0.05) @ g
    assert g @ step_free > 0             # uphill along the negative mode
    assert g @ step < 0 and np.isclose(step[2], -1e-3 / 0.05)


# ── bond_targets: mp2 (page item 26, D-284) ───────────────────────────────────
# The fit level is the detuned water surface (minimum 0.9687 A, 103.7 deg) and
# the "reference" the analytic one, standing in for MP2/cc-pVTZ: its minimum is
# known independently (scipy), so the targets can be checked exactly.

def _surface_min(name, start=WATER):
    from scipy.optimize import minimize

    be = get_backend(name)(elems=ELEMS)

    def f(flat):
        r = be.run_gradient(flat.reshape(-1, 3))
        return float(r.energy), np.ravel(r.gradient_bohr) * ANG_TO_BOHR

    x = minimize(f, np.asarray(start, dtype=float).ravel(), jac=True, method="BFGS",
                 options={"gtol": 1e-11}).x.reshape(-1, 3)
    return be, x, np.asarray(be.run_hessian(x).hessian_bohr, dtype=float)


def _hoh(x):
    x = np.asarray(x, dtype=float)
    u, v = x[1] - x[0], x[2] - x[0]
    return float(np.degrees(np.arccos(u @ v / np.linalg.norm(u) / np.linalg.norm(v))))


def test_resolve_targets_values():
    assert T.resolve_targets(None) == "offsets" and T.resolve_targets("Offsets") == "offsets"
    assert T.resolve_targets(" MP2 ") == "mp2"
    with pytest.raises(ValueError, match="offsets or mp2"):
        T.resolve_targets("ccsd")
    assert T.TARGET_SOURCES["mp2"] == ("mp2", "cc-pvtz")


@pytest.mark.parametrize("use_symmetry", [False, True])
def test_reference_minimum_finds_the_reference_surfaces_own_minimum(use_symmetry):
    """From the fit level's minimum, seeded with its Hessian, the quasi-Newton
    search lands on the reference surface's minimum (found independently)."""
    from backend.symmetry import create_symmetry

    _, x_fit, H_fit = _surface_min("analytic_water_detuned")
    ref, x_ref, _ = _surface_min("analytic_water")
    sym = None
    if use_symmetry:
        s = create_symmetry("auto", ELEMS, x_fit)
        x_fit, H_fit = T._symmetrised_minimum(s, x_fit, H_fit)
        sym = np.asarray(s.projection, dtype=float)
    out = T.reference_minimum(ref, x_fit, H_fit, sym_projection=sym, gtol_ha_per_ang=1e-7)
    # Seeded with the fit level's Hessian and updated (BFGS): 4 gradients here;
    # an unseeded or never-updated search takes 7-9.
    assert out["converged"] and out["gradient_calls"] <= 5
    assert np.allclose(_oh(out["coords_ang"]), _oh(x_ref), atol=2e-6)
    assert _hoh(out["coords_ang"]) == pytest.approx(_hoh(x_ref), abs=2e-4)
    assert abs(_oh(x_fit)[0] - _oh(x_ref)[0]) > 5e-3        # the two surfaces really differ
    if use_symmetry:                                          # the search kept C2v
        a, b = _oh(out["coords_ang"])
        assert abs(a - b) < 1e-9


def test_reference_minimum_reports_a_search_that_does_not_converge():
    _, x_fit, H_fit = _surface_min("analytic_water_detuned")
    ref = get_backend("analytic_water")(elems=ELEMS)
    out = T.reference_minimum(ref, x_fit, H_fit, max_iter=1, gtol_ha_per_ang=1e-9)
    assert not out["converged"] and out["max_gradient_ha_per_ang"] > 1e-9


def test_setup_tilt_with_mp2_targets_lands_on_the_reference_bonds():
    """targets='mp2': no table needed (the level has none); the tilted fit-level
    minimum carries the reference minimum's bond lengths; each row's offset is
    theory - target, the class table's sign."""
    from scipy.optimize import minimize

    be, x_fit, H_fit = _surface_min("analytic_water_detuned")
    ref, x_ref, _ = _surface_min("analytic_water")
    with contextlib.redirect_stdout(io.StringIO()) as buf:
        tilt, info = T.setup_tilt(be, ELEMS, x_fit, H_fit, "nolevel", "nobasis", "auto",
                                  table={}, targets="mp2", reference_backend=ref)
    assert info["applied"] and info["targets"] == "mp2" and tilt["targets"] == "mp2"
    assert info["reference"]["converged"] and info["reference_level"] == "mp2(fc)/cc-pvtz"
    assert "own mp2(fc)/cc-pvtz minimum" in buf.getvalue()
    r_ref = _oh(x_ref)[0]
    for row in info["bonds"]:
        assert row["target_ang"] == pytest.approx(r_ref, abs=2e-5)
        assert row["offset_ma"] == pytest.approx(1e3 * (row["theory_ang"] - row["target_ang"]), abs=1e-9)
    tb = T.TiltedBackend(be, [tuple(p) for p in tilt["pairs"]], tilt["tau_ha_per_bohr"])

    def f(flat):
        r = tb.run_gradient(flat.reshape(-1, 3))
        return float(r.energy), np.ravel(r.gradient_bohr) * ANG_TO_BOHR

    sol = minimize(f, x_fit.ravel(), jac=True, method="BFGS", options={"gtol": 1e-10})
    assert np.allclose(_oh(sol.x.reshape(-1, 3)), [r_ref, r_ref], atol=3e-5)


def test_setup_tilt_mp2_needs_a_reference_and_the_tilt():
    be, x_fit, H_fit = _surface_min("analytic_water_detuned")
    with pytest.raises(ValueError, match="reference backend"):
        T.setup_tilt(be, ELEMS, x_fit, H_fit, "x", "y", "auto", targets="mp2")
    with pytest.raises(ValueError, match="bond_offsets is false"):
        T.setup_tilt(be, ELEMS, x_fit, H_fit, "x", "y", "off", targets="mp2",
                     reference_backend=get_backend("analytic_water")(elems=ELEMS))


def test_an_unconverged_reference_minimum_leaves_the_fit_untilted(monkeypatch):
    be, x_fit, H_fit = _surface_min("analytic_water_detuned")
    real = T.reference_minimum
    monkeypatch.setattr(T, "reference_minimum", lambda *a, **k: real(*a, **{**k, "max_iter": 0}))
    with contextlib.redirect_stdout(io.StringIO()) as buf:
        tilt, info = T.setup_tilt(be, ELEMS, x_fit, H_fit, "x", "y", "auto", targets="mp2",
                                  reference_backend=get_backend("analytic_water")(elems=ELEMS))
    # No table at x/y, so nothing to fall back to: untilted, with both reasons kept.
    assert tilt is None and not info["applied"] and "did not converge" in info["fallback_from"]["reason"]
    assert "no bond-class offsets" in info["reason"] and "WARNING" in buf.getvalue()


def test_shared_tilt_builds_the_reference_through_the_fit_backend(monkeypatch):
    """multistart._shared_bond_offset_tilt asks make_reference_backend for the
    reference and hands it to setup_tilt; the offsets table is never needed."""
    from backend import multistart as MS

    be, x_fit, H_fit = _surface_min("analytic_water_detuned")
    seen = {}

    def fake(kwargs, elems):
        seen["backend"] = kwargs.get("quantum_backend")
        return get_backend("analytic_water")(elems=elems)

    monkeypatch.setattr(T, "make_reference_backend", fake)
    capture = {"backend": be, "corr_at_fit_level": True, "min_coords": x_fit, "min_hessian_bohr": H_fit}
    kw = {"quantum_backend": "analytic_water_detuned", "orca_method": "x", "orca_basis": "y"}
    with contextlib.redirect_stdout(io.StringIO()):
        out, info = MS._shared_bond_offset_tilt(ELEMS, kw, "auto", capture, targets="mp2")
    assert seen["backend"] == "analytic_water_detuned"
    assert info["applied"] and info["targets"] == "mp2" and out["quantum_tilt"]["targets"] == "mp2"
    with contextlib.redirect_stdout(io.StringIO()):
        plain, pinfo = MS._shared_bond_offset_tilt(ELEMS, kw, "auto", capture)
    assert "quantum_tilt" not in plain and "no bond-class offsets" in pinfo["reason"]
    with pytest.raises(ValueError, match="bond_offsets is false"):
        MS._shared_bond_offset_tilt(ELEMS, kw, "off", capture, targets="mp2")
    # Without a held minimum the request cannot apply: said loudly, run untilted.
    with contextlib.redirect_stdout(io.StringIO()) as buf:
        same, winfo = MS._shared_bond_offset_tilt(ELEMS, kw, "auto", {}, targets="mp2")
    assert "quantum_tilt" not in same and "bond_targets: mp2, but not applied" in buf.getvalue()


def test_reference_backend_is_frozen_core_mp2_cc_pvtz_and_orca_psi4_are_refused():
    import dev.pyscf_backend  # noqa: F401  registers pyscf_hf

    be = T.make_reference_backend({"quantum_backend": "pyscf_hf", "orca_method": "hf"}, ELEMS)
    assert (be.method, be.basis, be.frozen_core, be.scf_conv_tol) == ("mp2", "cc-pvtz", True, 1e-10)
    for qb in ("orca", "psi4", "ORCA"):
        with pytest.raises(ValueError, match="not wired"):
            T.make_reference_backend({"quantum_backend": qb}, ELEMS)


def test_pyscf_frozen_core_mp2_is_pyscfs_set_frozen():
    """frozen_core=True gives pyscf's frozen-core MP2 energy and gradient;
    the default stays all-electron; other methods refuse it."""
    from pyscf import gto, mp, scf

    import dev.pyscf_backend  # noqa: F401
    cls = get_backend("pyscf_hf")
    fc = cls(elems=ELEMS, method="mp2", basis="cc-pvdz", frozen_core=True, scf_conv_tol=1e-10)
    ae = cls(elems=ELEMS, method="mp2", basis="cc-pvdz")
    r_fc, r_ae = fc.run_gradient(WATER), ae.run_gradient(WATER)
    mol = gto.M(atom=[(e, tuple(c)) for e, c in zip(ELEMS, WATER)], basis="cc-pvdz", unit="Angstrom", verbose=0)
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-10
    mf.kernel()
    m = mp.MP2(mf).set_frozen()
    m.kernel()
    assert r_fc.energy == pytest.approx(m.e_tot, abs=1e-8)
    assert np.allclose(np.ravel(r_fc.gradient_bohr), np.ravel(m.nuc_grad_method().kernel()), atol=1e-6)
    assert abs(r_ae.energy - r_fc.energy) > 1e-3          # the core correlation is real
    with pytest.raises(ValueError, match="mp2 only"):
        cls(elems=ELEMS, method="hf", basis="sto-3g", frozen_core=True)


def test_bond_targets_config_is_validated():
    from runner.run_generic import translate_config
    from runner.usability import ConfigError, validate_config

    import dev.pyscf_backend  # noqa: F401  registers pyscf_hf
    base = copy.deepcopy(yaml.safe_load((_ROOT / "dev" / "configs" / "water_analytic_endtoend.yaml").read_text()))
    cfg = copy.deepcopy(base)
    cfg["bond_targets"] = "ccsd"
    with pytest.raises(ConfigError, match="bond_targets"):
        validate_config(cfg)
    cfg["bond_targets"] = "mp2"
    # The analytic surface has no frozen-core MP2: refused by validate and by run.
    with pytest.raises(ConfigError, match="no frozen-core MP2"):
        validate_config(cfg)
    with pytest.raises(ConfigError, match="no frozen-core MP2"):
        with contextlib.redirect_stdout(io.StringIO()):
            translate_config(cfg)
    for qb in ("orca", "psi4"):
        bad = copy.deepcopy(cfg)
        bad["quantum"] = {"backend": qb, "method": "hf", "basis": "6-31g"}
        with pytest.raises(ConfigError, match="not wired"):
            validate_config(bad)
    cfg["quantum"] = {"backend": "pyscf_hf", "method": "hf", "basis": "sto-3g"}     # a level with no table
    cfg["bond_offsets"] = False
    with pytest.raises(ConfigError, match="bond_offsets: false"):
        validate_config(cfg)
    with pytest.raises(ConfigError, match="bond_offsets: false"):
        with contextlib.redirect_stdout(io.StringIO()):
            translate_config(cfg)
    # No table at this level, but mp2 targets need none.
    cfg.pop("bond_offsets")
    validate_config(cfg)
    with contextlib.redirect_stdout(io.StringIO()) as buf:
        out = translate_config(cfg)
    assert out["bond_targets"] == "mp2" and "own MP2(fc)/cc-pVTZ minimum" in buf.getvalue()
    with contextlib.redirect_stdout(io.StringIO()):
        assert translate_config(copy.deepcopy(base))["bond_targets"] == "offsets"
    # Where the tilt cannot apply, asking for mp2 targets is refused, not ignored.
    cfg["rovibrational_corrections"]["harmonic_from_hessian"] = False
    with pytest.raises(ConfigError, match="harmonic_from_hessian"):
        with contextlib.redirect_stdout(io.StringIO()):
            translate_config(cfg)


def test_reference_backend_problem_names_the_backends_that_can():
    import dev.pyscf_backend  # noqa: F401

    assert T.reference_backend_problem("pyscf_hf") is None
    assert "not wired" in T.reference_backend_problem("ORCA")
    assert "not wired" in T.reference_backend_problem("psi4")
    assert "no frozen-core MP2" in T.reference_backend_problem("analytic_water")
    assert T.reference_backend_problem("no_such_backend") is None      # left to backend validation
    with pytest.raises(ValueError, match="no frozen-core MP2"):
        T.make_reference_backend({"quantum_backend": "analytic_water"}, ELEMS)


class _Stop(Exception):
    pass


def test_quantize_run_hands_bond_targets_to_the_multistart(monkeypatch):
    """runner.run_generic.main passes the config's bond_targets to run_multistart."""
    import runner.run_generic as RG

    import dev.pyscf_backend  # noqa: F401
    cfg = copy.deepcopy(yaml.safe_load((_ROOT / "dev" / "configs" / "water_analytic_endtoend.yaml").read_text()))
    cfg["quantum"] = {"backend": "pyscf_hf", "method": "hf", "basis": "sto-3g"}
    cfg["bond_targets"] = "mp2"
    cfg.setdefault("output", {})["root"] = str(Path(__file__).resolve().parent / ".." / ".." / ".cache" / "t149")
    seen = {}

    def spy(*a, **k):
        seen.update(k)
        raise _Stop

    monkeypatch.setattr(RG, "run_multistart", spy)
    with pytest.raises(_Stop), contextlib.redirect_stdout(io.StringIO()):
        RG.main(cfg)
    assert seen["bond_targets"] == "mp2" and seen["bond_offsets"] == "auto"


def test_run_multistart_hands_bond_targets_to_the_shared_tilt(monkeypatch):
    from backend import multistart as MS

    seen = {}

    def spy(elems, kwargs, setting, capture, targets="offsets", reference_cache_dir=None):
        seen["targets"], seen["setting"], seen["cache"] = targets, setting, reference_cache_dir
        raise _Stop

    monkeypatch.setattr(MS, "_shared_held_corrections", lambda starts, elems, isos, kw, capture=None: kw)
    monkeypatch.setattr(MS, "_shared_start_symmetry", lambda starts, elems, kw, held, **_: (starts, None))
    monkeypatch.setattr(MS, "_shared_dihedral_choice", lambda starts, elems, isos, kw: kw)
    monkeypatch.setattr(MS, "_shared_bond_offset_tilt", spy)
    kw = {"quantum_backend": "analytic_water", "spectral_only": False}
    with pytest.raises(_Stop), contextlib.redirect_stdout(io.StringIO()):
        MS.run_multistart([WATER], ELEMS, [], kw, bond_offsets="auto", bond_targets="mp2")
    assert seen == {"targets": "mp2", "setting": "auto", "cache": None}
    # output.cache_dir reaches the shared tilt (D-471).
    with pytest.raises(_Stop), contextlib.redirect_stdout(io.StringIO()):
        MS.run_multistart([WATER], ELEMS, [], kw, bond_offsets="auto", bond_targets="mp2",
                          reference_cache_dir="/some/dir")
    assert seen["cache"] == "/some/dir"


def test_the_uncertainty_path_hands_bond_targets_to_the_shared_tilt(monkeypatch):
    """quantize uncertainty (run_from_config) builds the tilt with the config's targets."""
    from backend import multistart as MS
    from runner.run_from_config import build_optimizer_from_config

    import dev.pyscf_backend  # noqa: F401
    cfg = copy.deepcopy(yaml.safe_load((_ROOT / "dev" / "configs" / "water_analytic_endtoend.yaml").read_text()))
    cfg["quantum"] = {"backend": "pyscf_hf", "method": "hf", "basis": "sto-3g"}
    cfg["bond_targets"] = "mp2"
    seen = {}

    def spy(elems, kwargs, setting, capture, targets="offsets", reference_cache_dir=None):
        seen["targets"], seen["cache"] = targets, reference_cache_dir
        raise _Stop

    monkeypatch.setattr(MS, "_shared_held_corrections", lambda starts, elems, isos, kwargs, capture=None: kwargs)
    monkeypatch.setattr(MS, "_shared_bond_offset_tilt", spy)
    with pytest.raises(_Stop), contextlib.redirect_stdout(io.StringIO()):
        build_optimizer_from_config(cfg, multistart=False)
    assert seen == {"targets": "mp2", "cache": None}
    # output.cache_dir reaches it too (D-471), as a path.
    cfg["output"] = {"cache_dir": "~/qcache"}
    with pytest.raises(_Stop), contextlib.redirect_stdout(io.StringIO()):
        build_optimizer_from_config(cfg, multistart=False)
    assert seen["cache"] == Path("~/qcache").expanduser()


def test_reference_search_steps_stay_in_the_point_groups_subspace():
    """With a projector every step is symmetric: from a start with a small
    asymmetric distortion, the search moves only within the symmetric subspace
    (the distortion is kept exactly), so it cannot wander off the point group."""
    from backend.symmetry import create_symmetry

    _, x_fit, H_fit = _surface_min("analytic_water_detuned")
    ref = get_backend("analytic_water")(elems=ELEMS)
    s = create_symmetry("auto", ELEMS, x_fit)
    x_sym, H_sym = T._symmetrised_minimum(s, x_fit, H_fit)
    P = np.asarray(s.projection, dtype=float)
    kick = np.zeros_like(x_sym)
    kick[1, 1] += 2e-3                       # stretch one O-H only
    x0 = x_sym + kick
    out = T.reference_minimum(ref, x0, H_sym, sym_projection=P, gtol_ha_per_ang=1e-6)
    d = (np.asarray(out["coords_ang"]) - x0).ravel()
    asym = float(np.linalg.norm(d - P @ d))
    assert np.linalg.norm(d) > 5e-3                   # it moved
    # Only symmetrically, up to the rigid-motion basis of the distorted start
    # (which does not commute exactly with the projector there; the real
    # starts are symmetrised, where it does).
    assert asym < 1e-3 * np.linalg.norm(d)
    free = T.reference_minimum(ref, x0, H_sym, gtol_ha_per_ang=1e-6)
    df = (np.asarray(free["coords_ang"]) - x0).ravel()
    assert float(np.linalg.norm(df - P @ df)) > 100 * asym    # unrestricted, it removes the distortion


def test_setup_tilt_gives_the_reference_search_the_point_group(monkeypatch):
    be, x_fit, H_fit = _surface_min("analytic_water_detuned")
    seen = {}
    real = T.reference_minimum

    def spy(*a, **k):
        seen["sym"] = k.get("sym_projection")
        return real(*a, **k)

    monkeypatch.setattr(T, "reference_minimum", spy)
    with contextlib.redirect_stdout(io.StringIO()):
        T.setup_tilt(be, ELEMS, x_fit, H_fit, "x", "y", "auto", targets="mp2",
                     reference_backend=get_backend("analytic_water")(elems=ELEMS))
    assert seen["sym"] is not None and seen["sym"].shape == (9, 9)


_TABLE = {"testm/testb": {"classes": {"H-O": {"offset_ang": 0.008, "n": 1, "members": ["x"]}}, "pool": ["x"]}}


@pytest.mark.parametrize("failure", ["no_convergence", "scf_error"])
def test_a_failed_mp2_reference_falls_back_to_the_class_offsets(monkeypatch, failure):
    be, x_fit, H_fit = _surface_min("analytic_water_detuned")
    real = T.reference_minimum
    if failure == "no_convergence":
        monkeypatch.setattr(T, "reference_minimum", lambda *a, **k: real(*a, **{**k, "max_iter": 0}))
    else:
        def boom(*a, **k):
            raise RuntimeError("PySCF SCF did not converge (mp2/cc-pvtz)")
        monkeypatch.setattr(T, "reference_minimum", boom)
    ref = get_backend("analytic_water")(elems=ELEMS)
    with contextlib.redirect_stdout(io.StringIO()) as buf:
        tilt, info = T.setup_tilt(be, ELEMS, x_fit, H_fit, "testm", "testb", "auto", table=_TABLE,
                                  targets="mp2", reference_backend=ref)
    assert tilt is not None and info["applied"] and info["targets"] == "offsets"
    assert info["fallback_from"]["targets"] == "mp2"
    assert ("did not converge" if failure == "no_convergence" else "search failed") in info["fallback_from"]["reason"]
    assert "falling back to the level's class offsets" in buf.getvalue()
    for row in info["bonds"]:
        assert row["target_ang"] == pytest.approx(row["theory_ang"] - 0.008, abs=2e-4)
    # No table at the level: nothing to fall back to, the fit runs untilted.
    with contextlib.redirect_stdout(io.StringIO()) as buf:
        none, info = T.setup_tilt(be, ELEMS, x_fit, H_fit, "other", "level", "on", table=_TABLE,
                                  targets="mp2", reference_backend=ref)
    assert none is None and info["fallback_from"]["targets"] == "mp2" and info["setting"] == "on"
    assert "the fit runs untilted" in buf.getvalue()


def test_the_run_summary_lists_per_bond_shifts_for_mp2_targets():
    from runner.run_generic import _offsets_summary

    rows = [{"pair": [0, 1], "class": "H-O", "offset_ma": -2.5, "theory_ang": 0.9, "target_ang": 0.9025},
            {"pair": [0, 2], "class": "H-O", "offset_ma": -2.5, "theory_ang": 0.9, "target_ang": 0.9025}]
    out = _offsets_summary({"setting": "auto", "applied": True, "targets": "mp2", "bonds": rows,
                            "reference": {"level": "mp2(fc)/cc-pvtz", "gradient_calls": 5}})
    assert out["targets"] == "mp2" and "classes_ma" not in out
    assert [b["shift_ma"] for b in out["bonds"]] == [-2.5, -2.5]
    plain = _offsets_summary({"setting": "auto", "applied": True, "targets": "offsets", "bonds": rows})
    assert "targets" not in plain and plain["classes_ma"] == {"H-O": -2.5}


def test_summary_and_report_carry_the_mp2_reference_and_any_fallback(tmp_path):
    from runner.run_generic import _offsets_summary
    from runner.usability import write_markdown_report

    rows = [{"pair": [0, 1], "class": "H-O", "offset_ma": -2.5, "theory_ang": 0.9, "target_ang": 0.9025}]
    ref = {"level": "mp2(fc)/cc-pvtz", "gradient_calls": 5, "seconds": 20.0, "converged": True}
    out = _offsets_summary({"setting": "auto", "applied": True, "targets": "mp2", "bonds": rows,
                            "reference": ref})
    assert out["reference"] == ref
    result = {"name": "w", "elems": ["O"], "best": {"coords": [[0.0, 0.0, 0.0]]}, "residual_rows": [],
              "bond_offsets": out}
    path = tmp_path / "report.md"
    write_markdown_report(path, result)
    text = path.read_text(encoding="utf-8")
    assert "own mp2(fc)/cc-pvtz minimum (5 gradients, 20 s)" in text and "H-O -2.5" in text
    fb = _offsets_summary({"setting": "auto", "applied": True, "targets": "offsets", "bonds": rows,
                           "fallback_from": {"targets": "mp2", "reason": "the search failed"}})
    assert fb["fallback_from"]["targets"] == "mp2" and "targets" not in fb
    write_markdown_report(path, {**result, "bond_offsets": fb})
    assert "`bond_targets: mp2` was not applied (the search failed)" in path.read_text(encoding="utf-8")


@pytest.mark.parametrize("scale", [0.4, 2.5])
def test_reference_search_learns_its_curvature_when_the_seed_is_off(scale):
    """BFGS corrects a seed Hessian that is off by a factor (7-8 gradients
    here); a search that never updated its model would take 26-41."""
    _, x_fit, H_fit = _surface_min("analytic_water_detuned")
    ref, x_ref, _ = _surface_min("analytic_water")
    out = T.reference_minimum(ref, x_fit, scale * H_fit, gtol_ha_per_ang=1e-7)
    assert out["converged"] and out["gradient_calls"] <= 12
    assert np.allclose(_oh(out["coords_ang"]), _oh(x_ref), atol=2e-6)
