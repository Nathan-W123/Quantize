"""Corrections at the shifted minimum (scripts/paper_shifted_corrections.py), on a model surface of formaldehyde."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import minimize

_ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [p for p in (str(_ROOT / ".github"), str(_ROOT), str(_ROOT / "scripts"), str(Path(__file__).resolve().parent)) if p not in sys.path]

import paper_benchmark as pb  # noqa: E402
import paper_controls as pc  # noqa: E402
import paper_prior_shape as ps  # noqa: E402
import paper_shifted_corrections as sh  # noqa: E402
from test_paper_controls import MOL, TRUE  # noqa: E402

BONDS, ANGLES = ((0, 1), (0, 2), (0, 3)), ((1, 0, 2), (1, 0, 3), (2, 0, 3))
R0 = [np.linalg.norm(TRUE[i] - TRUE[j]) for i, j in BONDS]
A0 = [ps.angle(TRUE, *t) for t in ANGLES]


def _energy(x, tau=0.0):
    """Ha: anharmonic bonds, harmonic angles and the plane; ``tau`` (Ha/bohr) pulls on the C=O."""
    x = np.asarray(x, float).reshape(4, 3)
    r = np.array([np.linalg.norm(x[i] - x[j]) for i, j in BONDS]) - R0
    a = np.radians(np.array([ps.angle(x, *t) for t in ANGLES]) - A0)
    n = np.cross(x[2] - x[0], x[3] - x[0])
    out = float((x[1] - x[0]) @ n / np.linalg.norm(n))
    k = np.array([2.8, 1.1, 1.1])
    return float(0.5 * k @ r ** 2 - 1.2 * k @ r ** 3 + 0.5 * 0.2 * np.sum(a ** 2) + 0.05 * out ** 2 - tau * (r[0] + R0[0]) / ps.BOHR)


def _hessian(x, tau=0.0, h=2e-3):
    x, n = np.asarray(x, float).ravel(), 12
    H, e = np.empty((n, n)), h * np.eye(n)
    for i in range(n):
        for j in range(i, n):
            H[i, j] = H[j, i] = (_energy(x + e[i] + e[j], tau) - _energy(x + e[i] - e[j], tau) - _energy(x - e[i] + e[j], tau) + _energy(x - e[i] - e[j], tau)) / (4 * h * h)
    return H * ps.BOHR ** 2


class _Backend:
    def __init__(self, tau=0.0):
        self.tau = tau

    def run_hessian(self, x):
        from backend.base_backend import HessianResult
        return HessianResult(0.0, np.zeros(12), _hessian(x, self.tau))

    def run_gradient(self, x):
        from backend.base_backend import GradientResult
        x, e = np.asarray(x, float).ravel(), 1e-5 * np.eye(12)
        return GradientResult(_energy(x), np.array([(_energy(x + d) - _energy(x - d)) / 2e-5 for d in e]) * ps.BOHR)


@pytest.fixture()
def folder(tmp_path, monkeypatch):
    import backend.registry
    monkeypatch.setattr(backend.registry, "get_backend", lambda name: lambda **k: _Backend())
    tau = 0.08
    low = minimize(_energy, TRUE.ravel(), args=(tau,), method="BFGS", options={"gtol": 1e-9}).x.reshape(4, 3)
    low = pc.aligned(low, TRUE)
    assert np.linalg.norm(low[0] - low[1]) - R0[0] > 0.02
    isos = [i for i in pb.isotopologue_inputs(MOL) if len(i["components"]) == 3][:3]
    sp, ax = np.divmod(np.arange(9), 3)
    b = np.array([i["obs_b0_mhz"] for i in isos], float).ravel()
    z = dict(coords_answer=TRUE, coords_theory=TRUE, coords_tilted_minimum=low, masses=np.array([i["masses"] for i in isos], float),
             constant_species=sp, constant_axis=ax, electronic_mhz=1e-4 * b, tilt_pairs=np.array([[0, 1]]), tilt_ha_per_bohr=np.array([tau]))
    old = sh.corrections(_Backend(), TRUE, z)
    from backend.spectral.correction_models import bob_delta_b, get_builtin_bob_params
    u = get_builtin_bob_params(list(MOL.elems), None)
    gone = np.array([bob_delta_b(list(MOL.elems), z["masses"][s], "ABC"[a], u, v)[0] for s, a, v in zip(sp, ax, b)])
    assert 1e-6 < max(abs(gone) / b) < 1e-4
    B = b + old + z["electronic_mhz"] + gone                         # as the engine sums them
    z |= dict(target_mhz=B, observed_mhz=B, sigma_stated_mhz=1e-6 * b, sigma_correction_mhz=2e-3 * b, axis_correlation=np.eye(3), rho=0.99,
              alpha_per_ha=300.0, sigma_x_ang=0.02, coords_gradient=low, gradient_ha_per_bohr=np.zeros(12), coords_hessian=low,
              hessian_ha_per_bohr2=_hessian(low, tau), tilt_targets_ang=np.array([1.24]))
    np.savez(tmp_path / "hf_formaldehyde_hybrid_inputs.npz", **z)
    (tmp_path / "hf_formaldehyde_hybrid.json").write_text(json.dumps({"provenance": {"commit": "c0"}}))
    return tmp_path, z, low, tau


def test_the_corrections_are_those_of_the_whole_shifted_surface(folder):
    d, z, low, tau = folder
    got = sh.run(d, "hf", "formaldehyde", d / "s")
    want = sh.corrections(_Backend(tau), low, z)              # the pull inside the energy, differentiated with it
    assert got["new_mhz"] == pytest.approx(want, rel=2e-3)
    assert max(abs(np.array(got["new_mhz"]) - got["old_mhz"]) / z["target_mhz"]) > 1e-4 and got["rebuilt_differs"] < 1e-12
    unshifted = sh.corrections(_Backend(), low, z)            # the pull matters to the corrections themselves
    assert max(abs(unshifted - want)) > 20 * max(abs(np.array(got["new_mhz"]) - want))


def test_a_run_with_other_corrections_or_another_minimum_is_refused(folder):
    d, z, low, tau = folder
    p = d / "hf_formaldehyde_hybrid_inputs.npz"
    np.savez(p, **{**z, "target_mhz": z["target_mhz"] * (1 + 1e-5)})
    assert sh.run(d, "hf", "formaldehyde", d / "s")["rebuilt_differs"] == pytest.approx(1e-5, rel=1e-3)
    np.savez(p, **{**z, "target_mhz": z["target_mhz"] * (1 + 3e-5)})
    with pytest.raises(SystemExit, match="differ from the run's"):
        sh.run(d, "hf", "formaldehyde", d / "s")
    for along, stops in ((1e-4, False), (1e-3, True)):               # the C=O is 1.5 Ha/bohr^2 stiff here: 3e-4 and 3e-3 Ha/bohr
        moved = low + along * np.outer(np.eye(4)[1], (low[1] - low[0]) / np.linalg.norm(low[1] - low[0]))
        np.savez(p, **{**z, "coords_tilted_minimum": moved})
        if stops:
            with pytest.raises(SystemExit, match="not stationary"):
                sh.run(d, "hf", "formaldehyde", d / "s")
        else:
            assert 5e-5 < sh.run(d, "hf", "formaldehyde", d / "s")["largest_force_ha_per_bohr"] < 5e-4
    np.savez(p, **{**z, "coords_tilted_minimum": TRUE})
    with pytest.raises(SystemExit, match="not stationary"):
        sh.run(d, "hf", "formaldehyde", d / "s")
    np.savez(p, **{**z, "tilt_pairs": np.zeros((0, 2), int)})
    with pytest.raises(SystemExit, match="not shifted"):
        sh.run(d, "hf", "formaldehyde", d / "s")


def test_a_correction_follows_its_axis_to_the_place_that_axis_has_at_the_answer(folder):
    """At an answer with the hydrogens far apart the C=O axis is no longer A but B, so the two corrections change places."""
    z, wide = folder[1], TRUE.copy()
    wide[2:, 0] *= 3.4
    here, there = (sh.corrections(_Backend(), TRUE, {**z, "coords_answer": x}).reshape(3, 3) for x in (TRUE, wide))
    assert there == pytest.approx(here[:, [1, 0, 2]]) and np.abs(here[:, 0] - here[:, 1]).min() > 1


def test_the_table_refits_with_the_difference_added(folder):
    d, z, low, tau = folder
    done = sh.run(d, "hf", "formaldehyde", d / "s")
    text = sh.table(d, d / "s").splitlines()
    cells = [c.strip() for c in text[2].strip("|").split("|")]
    move = np.array(done["new_mhz"]) - done["old_mhz"]
    assert float(cells[2]) == pytest.approx(max(100 * move[::3] / z["target_mhz"][::3], key=abs), abs=6e-4)
    inp = pc.Inputs(d / "hf_formaldehyde_hybrid_inputs.npz", MOL.elems)
    a, b = inp.fit(inp.data(), inp.surface()), inp.fit(inp.data(target=z["target_mhz"] + move), inp.surface())
    now, then = MOL.internal_coordinates(a), MOL.internal_coordinates(b)
    most = 1e3 * max(abs(then[n] - now[n]) for n in MOL.bonds)
    assert most > 0.05 and float(cells[6].split()[0]) == pytest.approx(most, abs=0.006)
    assert float(cells[7]) == pytest.approx(pb.score_coords(MOL, a)["bond_rms_ma"], abs=6e-4) and float(cells[8]) == pytest.approx(pb.score_coords(MOL, b)["bond_rms_ma"], abs=6e-4)
    cells = [c.strip() for c in text[3].strip("|").split("|")]
    a, b = (inp.fit(inp.data("shared", target=z["target_mhz"] + k * move), inp.surface()) for k in (0, 1))
    assert cells[5] == "shared-error" and [float(c) for c in cells[7:9]] == pytest.approx([pb.score_coords(MOL, q)["bond_rms_ma"] for q in (a, b)], abs=6e-4)
    assert cells[6:9] != [c.strip() for c in text[2].strip("|").split("|")][6:9]
    (d / "hf_formaldehyde_hybrid.json").write_text(json.dumps({"provenance": {"commit": "c1"}}))
    with pytest.raises(SystemExit, match="another commit"):
        sh.table(d, d / "s")
