"""A row with two correction sigmas is reported (T-211, B10 (b)).

A row this run corrected (apply_corrections_to_isotopologues marks it in
vibrational_correction_rows, folds the correction's sigma into
sigma_constants and writes it to sigma_systematic_constants) can also carry
a correction sigma stated in the input (sigma_correction_mhz, or a
rovibrational correction's). Then the weights add the stated sigma on top of
the applied one, and the correlated error model takes the stated one as the
row's correction sigma. That reads as a misconfiguration; the run now says
so, and changes nothing.
"""
from __future__ import annotations

import contextlib
import copy
import io
import sys
import types
from pathlib import Path

import numpy as np
import yaml

_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_ROOT / ".github"))
sys.path.insert(0, str(_ROOT))

import dev.analytic_water_backend  # noqa: F401,E402  (registers analytic_water)
from backend.quantize import MolecularOptimizer  # noqa: E402
from backend.spectral.correction_models import RovibCorrection  # noqa: E402
from backend.spectral.spectral import SpectralEngine  # noqa: E402

CONFIG = _ROOT / "dev" / "configs" / "water_analytic_endtoend.yaml"
MASSES = [15.9949146196, 1.00782503207, 1.00782503207]
B0 = [835840.29, 435351.72, 278138.70]
WARNING = "these rows carry a correction sigma stated in the input"


def _iso(marked=None, stated=None, comps=(0, 1, 2), rc=None):
    d = {"name": "H2-16O", "masses": MASSES, "component_indices": list(comps),
         "obs_constants": [B0[c] for c in comps], "sigma_constants": [40.0] * len(comps),
         "sigma_systematic_constants": [30.0] * len(comps)}
    if marked is not None:
        d["vibrational_correction_rows"] = list(marked)
    if stated is not None:
        d["sigma_correction_constants"] = list(stated)
    if rc is not None:
        d["rovib_correction"] = rc
    return d


def _engine(*isos, **kw):
    eng = SpectralEngine([copy.deepcopy(i) for i in isos], **kw)
    eng.correlated_weighting = (0.99, None)
    return eng


def test_only_rows_with_both_sigmas_are_listed():
    assert _engine(_iso(marked=[True, True, True])).rows_with_two_correction_sigmas() == {}
    assert _engine(_iso(stated=[5.0, 5.0, 5.0])).rows_with_two_correction_sigmas() == {}
    both = _engine(_iso(marked=[True, False, True], stated=[5.0, 5.0, 0.0]))
    assert both.rows_with_two_correction_sigmas() == {"H2-16O": ["A"]}


def test_labels_follow_the_components_the_row_holds():
    eng = _engine(_iso(marked=[True, True], stated=[5.0, 5.0], comps=(1, 2)))
    assert eng.rows_with_two_correction_sigmas() == {"H2-16O": ["B", "C"]}


def test_a_rovibrational_correction_s_sigma_counts_as_stated():
    rc = RovibCorrection(isotopologue="H2-16O", sigma_delta_A=None, sigma_delta_B=4.0,
                         sigma_delta_C=None)
    eng = _engine(_iso(marked=[True, True, True], rc=rc))
    assert eng.rows_with_two_correction_sigmas() == {"H2-16O": ["B"]}


def test_what_the_warning_says_the_fit_does():
    # The weights add the stated sigma on top of the folded one, and the
    # correlated error model takes the stated one as the correction's.
    # (No relative floor: at 0.1% of B it would hide both sigmas.)
    eng = _engine(_iso(marked=[True, True, True], stated=[5.0, 5.0, 5.0]), sigma_floor_rel=0.0)
    iso = eng.isotopologues[0]
    np.testing.assert_allclose(eng._effective_sigma(iso["sigma_constants"], iso=iso),
                               np.hypot(40.0, 5.0))
    np.testing.assert_allclose(eng.constant_error_parts()["s_corr"], 5.0)
    plain = _engine(_iso(marked=[True, True, True]))
    np.testing.assert_allclose(plain.constant_error_parts()["s_corr"], 30.0)


def test_the_warning_is_printed_once_per_set_of_rows():
    rows = {"H2-16O": ["A", "C"]}
    fake = types.SimpleNamespace(spectral=types.SimpleNamespace(
        rows_with_two_correction_sigmas=lambda: dict(rows)))
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        MolecularOptimizer._warn_two_correction_sigmas(fake)
        MolecularOptimizer._warn_two_correction_sigmas(fake)
        rows["D2-16O"] = ["B"]
        MolecularOptimizer._warn_two_correction_sigmas(fake)
    lines = [ln for ln in buf.getvalue().splitlines() if WARNING in ln]
    assert len(lines) == 2
    assert "H2-16O A, C:" in lines[0]
    assert "D2-16O B; H2-16O A, C:" in lines[1]


def _run(tmp_path, capfd, edit=None):
    from runner.run_generic import main as run_generic_main
    from runner.usability import prepare_run_directory, validate_config

    cfg = copy.deepcopy(yaml.safe_load(CONFIG.read_text(encoding="utf-8")))
    if edit is not None:
        edit(cfg)
    cfg["output"] = {"root": str(tmp_path / "runs"), "artifacts": False}
    validate_config(cfg)
    prepare_run_directory(cfg, CONFIG)
    capfd.readouterr()
    run_generic_main(cfg, refresh_hessian=True)
    return capfd.readouterr().out          # the starts' workers write to the fd


def test_a_run_warns_only_when_a_row_states_its_own_correction_sigma(tmp_path, capfd):
    def stated(cfg):
        cfg["isotopologues"][0]["sigma_correction_mhz"] = [0.5, 0.5, 0.5]
    out = _run(tmp_path, capfd, stated)
    assert "H2-16O A, B, C: " + WARNING in out
    plain = _run(tmp_path / "plain", capfd)
    assert "Rovibrational corrections (harmonic from Hessian)" in plain      # premise
    assert WARNING not in plain


def _coords(r=0.95785, deg=104.508):
    th = np.radians(deg)
    return np.array([[0.0, 0.0, 0.0],
                     [r * np.sin(th / 2), r * np.cos(th / 2), 0.0],
                     [-r * np.sin(th / 2), r * np.cos(th / 2), 0.0]])


def test_a_correction_table_applied_at_construction_is_checked_too():
    # The table is folded in before the engine is built; the input's own
    # sigma_correction_constants then sits on the same rows.
    def build(stated):
        iso = {"name": "H2-16O", "masses": MASSES, "obs_constants": list(B0),
               "component_indices": [0, 1, 2], "sigma_constants": [0.2] * 3}
        if stated:
            iso["sigma_correction_constants"] = [5.0, 5.0, 5.0]
        table = {"H2-16O": {"A": {"alpha_sum_mhz": 2000.0, "sigma_mhz": 300.0},
                            "B": {"alpha_sum_mhz": 900.0, "sigma_mhz": 150.0},
                            "C": {"alpha_sum_mhz": 600.0}}}
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            MolecularOptimizer(elems=["O", "H", "H"], coords=_coords(), isotopologues=[iso],
                               quantum_backend="analytic_water", use_autoconfig=False,
                               max_iter=3, quantum_prior_sigma_ang=0.02,
                               correction_table=table, correction_mode="user_only",
                               correction_sigma_vib_fraction=0.0)
        return buf.getvalue()
    out = build(stated=True)
    assert "H2-16O A, B: " + WARNING in out      # C carries no stated sigma: unmarked
    assert "Rovibrational corrections applied" in build(stated=False)   # premise
    assert WARNING not in build(stated=False)
