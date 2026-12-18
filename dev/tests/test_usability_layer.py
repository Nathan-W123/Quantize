from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from runner.usability import (
    ConfigError,
    load_config,
    prepare_run_directory,
    rebuild_report_from_run_dir,
    validate_config,
    write_outputs,
)
from runner.config_schema import CONFIG_SCHEMA_VERSION


def minimal_water_config():
    return {
        "name": "water_test",
        "elements": ["O", "H", "H"],
        "geometry": {
            "method": "coords",
            "coords_angstrom": [
                [0.0, 0.0, 0.1174],
                [0.0, 0.7572, -0.4696],
                [0.0, -0.7572, -0.4696],
            ],
        },
        "isotopologues": [
            {
                "name": "H2-16O",
                "masses": [15.99491461956, 1.00782503207, 1.00782503207],
                "components": ["A", "B", "C"],
                "obs_b0_mhz": [835840.3, 435351.7, 278138.7],
                "alpha_mhz": [-43390.0, 10560.0, 6240.0],
                "sigma_mhz": [0.2, 0.2, 0.2],
            }
        ],
        "quantum": {"backend": "none"},
        "preset": "FAST_DEBUG",
    }


def test_load_config_accepts_json(tmp_path):
    path = tmp_path / "water.json"
    path.write_text(json.dumps(minimal_water_config()), encoding="utf-8")

    cfg = load_config(path)

    assert cfg["name"] == "water_test"
    assert cfg["schema_version"] == CONFIG_SCHEMA_VERSION
    validate_config(cfg)


def test_validate_config_reports_bad_sigma():
    cfg = minimal_water_config()
    cfg["isotopologues"][0]["sigma_mhz"][1] = 0.0

    with pytest.raises(ConfigError, match="sigma_mhz\\[1\\].*positive"):
        validate_config(cfg)


def test_validate_config_torsion_scan_requires_phi():
    cfg = minimal_water_config()
    cfg["torsion_hamiltonian"] = {
        "enabled": True,
        "F": 5.0,
        "scan": {
            "mode": "quantum",
            "grid_points": [{"geometry": [[0.0, 0.0, 0.0]]}],
            "hindered_rotor_model": {"rotational_constant_F": 5.0},
        },
    }
    with pytest.raises(ConfigError, match="phi"):
        validate_config(cfg)


def test_validate_config_torsion_scan_quantum_requires_hr_model():
    cfg = minimal_water_config()
    cfg["torsion_hamiltonian"] = {
        "enabled": True,
        "F": 5.0,
        "scan": {
            "mode": "quantum",
            "grid_points": [{"phi": 0.0}],
        },
    }
    with pytest.raises(ConfigError, match="hindered_rotor_model"):
        validate_config(cfg)


def test_validate_config_internal_priors_adaptive_bounds():
    cfg = minimal_water_config()
    cfg["internal_priors"] = {
        "mode": "adaptive",
        "adaptive": {
            "identifiability_gamma": 2.0,
            "min_sigma_scale": 2.0,
            "max_sigma_scale": 1.0,
        },
    }
    with pytest.raises(ConfigError, match="max_sigma_scale"):
        validate_config(cfg)


def test_validate_config_internal_priors_user_prior_shape():
    cfg = minimal_water_config()
    cfg["internal_priors"] = {
        "mode": "soft",
        "user_priors": [
            {
                "type": "bond",
                "atoms": [1, 2],
                "target": 1.21,
                "sigma": 0.01,
                "units": "angstrom",
                "source": "literature",
            }
        ],
    }
    validate_config(cfg)


def test_validate_config_conformer_mixture_shape():
    cfg = minimal_water_config()
    cfg["conformer_mixture"] = {
        "enabled": True,
        "weight_mode": "boltzmann",
        "temperature_k": 250.0,
        "conformers": [
            {
                "name": "c1",
                "weight": 0.6,
                "relative_energy_cm1": 0.0,
                "coords_angstrom": [
                    [0.0, 0.0, 0.1174],
                    [0.0, 0.7572, -0.4696],
                    [0.0, -0.7572, -0.4696],
                ],
            },
            {
                "name": "c2",
                "weight": 0.4,
                "relative_energy_kcal_mol": 0.2,
                "offset_angstrom": [
                    [0.0, 0.0, 0.0],
                    [0.001, 0.0, 0.0],
                    [0.0, -0.001, 0.0],
                ],
            },
        ],
    }
    validate_config(cfg)


def test_validate_config_rejects_bad_conformer_coords():
    cfg = minimal_water_config()
    cfg["conformers"] = {
        "enabled": True,
        "conformers": [
            {
                "name": "bad",
                "coords_angstrom": [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            }
        ],
    }
    with pytest.raises(ConfigError, match="coords_angstrom"):
        validate_config(cfg)


def test_prepare_run_directory_copies_input(tmp_path):
    cfg = minimal_water_config()
    cfg["output"] = {"root": str(tmp_path / "runs")}
    input_path = tmp_path / "input.yaml"
    input_path.write_text("name: water_test\n", encoding="utf-8")

    run_dir = prepare_run_directory(cfg, input_path)

    assert run_dir.is_dir()
    assert (run_dir / "plots").is_dir()
    assert (run_dir / "exports").is_dir()
    assert (run_dir / "input.yaml").is_file()
    assert (run_dir / "run_metadata.json").is_file()
    assert Path(cfg["_run_dir"]) == run_dir


def test_write_outputs_creates_report_csvs_and_plots(tmp_path):
    coords = np.array(
        [
            [0.0, 0.0, 0.1174],
            [0.0, 0.7572, -0.4696],
            [0.0, -0.7572, -0.4696],
        ],
        dtype=float,
    )
    result = {
        "name": "water_test",
        "run_dir": str(tmp_path),
        "elems": ["O", "H", "H"],
        "best": {
            "idx": 1,
            "coords": coords,
            "freq_rms": 1.23,
            "energy": -76.0,
            "history": [
                {"iteration": 1, "freq_rms": 5.0, "step_norm": 1e-2},
                {"iteration": 2, "freq_rms": 1.23, "step_norm": 1e-4},
            ],
            "conformer_summary": {
                "enabled": True,
                "weight_mode": "boltzmann",
                "temperature_k": 298.15,
                "n_conformers": 2,
                "explicit_count": 1,
                "generated_count": 1,
                "conformers": [
                    {"name": "conf_a", "source": "explicit", "energy": 0.0, "energy_unit": "kcal/mol", "weight": 0.7},
                    {"name": "conf_b", "source": "generated", "energy": 0.5, "energy_unit": "kcal/mol", "weight": 0.3},
                ],
                "generation": {"rotatable_bonds": [], "generated_candidates": 2, "kept_candidates": 1, "pruned_candidates": 1},
            },
            "spectral_isotopologues_snapshot": [
                {
                    "name": "H2-16O",
                    "masses": [15.99491461956, 1.00782503207, 1.00782503207],
                    "obs_constants": [835840.3, 435351.7, 278138.7],
                    "sigma_constants": [0.2, 0.2, 0.2],
                    "alpha_constants": [-43390.0, 10560.0, 6240.0],
                    "component_indices": [0, 1, 2],
                }
            ],
        },
        "score": {"score": 75.0, "constrained_rank": 3, "internal_dof": 3},
    }

    artifacts = write_outputs(result)

    assert artifacts["report_md"].is_file()
    assert artifacts["report_html"].is_file()
    assert artifacts["report_payload_json"].is_file()
    assert artifacts["geometry_csv"].is_file()
    assert artifacts["residuals_csv"].is_file()
    assert artifacts["conformer_summary_json"].is_file()
    with artifacts["residuals_csv"].open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert [row["component"] for row in rows] == ["A", "B", "C"]
    # Plots are an OPTIONAL artifact: write_plots returns [] when matplotlib is
    # absent, because a missing figure must not fail a run whose numbers are
    # all present. Asserting the files unconditionally made a core-output test
    # fail for a missing optional dependency, so it is declared rather than
    # assumed.
    pytest.importorskip("matplotlib")
    assert (tmp_path / "plots" / "residuals.png").is_file()
    assert (tmp_path / "plots" / "singular_values.png").is_file()
    assert (tmp_path / "plots" / "convergence.png").is_file()
    assert (tmp_path / "plots" / "predicted_vs_observed.png").is_file()
    assert (tmp_path / "plots" / "normalized_residuals.png").is_file()
    assert artifacts["artifact_manifest_json"].is_file()


def test_rebuild_report_from_run_dir(tmp_path):
    coords = np.array(
        [
            [0.0, 0.0, 0.1174],
            [0.0, 0.7572, -0.4696],
            [0.0, -0.7572, -0.4696],
        ],
        dtype=float,
    )
    result = {
        "name": "water_report_rebuild",
        "run_dir": str(tmp_path),
        "elems": ["O", "H", "H"],
        "best": {
            "idx": 1,
            "coords": coords,
            "freq_rms": 1.23,
            "energy": -76.0,
            "history": [{"iteration": 1, "freq_rms": 1.23, "step_norm": 1e-3}],
            "spectral_isotopologues_snapshot": [
                {
                    "name": "H2-16O",
                    "masses": [15.99491461956, 1.00782503207, 1.00782503207],
                    "obs_constants": [835840.3, 435351.7, 278138.7],
                    "sigma_constants": [0.2, 0.2, 0.2],
                    "alpha_constants": [-43390.0, 10560.0, 6240.0],
                    "component_indices": [0, 1, 2],
                }
            ],
        },
        "score": {"score": 75.0, "constrained_rank": 3, "internal_dof": 3},
    }
    write_outputs(result)
    out = rebuild_report_from_run_dir(tmp_path)
    assert out["report_md"].is_file()
    assert out["report_html"].is_file()


def _fitted_water_result(tmp_path, **opt_kw):
    """A run result whose posterior comes from a real fit, as the multistart
    worker produces it -- the exports are built from that, not rebuilt."""
    import contextlib
    import io

    import dev.analytic_water_backend  # noqa: F401  (registers analytic_water)
    from backend.quantize import MolecularOptimizer
    from runner.run_generic import _posterior_rows

    coords = np.array([[0.0, 0.0, 0.1174], [0.0, 0.7572, -0.4696],
                       [0.0, -0.7572, -0.4696]], dtype=float)
    iso = {"name": "H2-16O", "masses": [15.99491461956, 1.00782503207, 1.00782503207],
           "obs_constants": [835840.3, 435351.7, 278138.7],
           "sigma_constants": [0.2, 0.2, 0.2], "component_indices": [0, 1, 2]}
    with contextlib.redirect_stdout(io.StringIO()):
        opt = MolecularOptimizer(
            elems=["O", "H", "H"], coords=coords, isotopologues=[dict(iso)],
            quantum_backend="analytic_water", use_autoconfig=False, max_iter=5,
            quantum_prior_sigma_ang=0.02, workdir=str(tmp_path / "fit"), **opt_kw)
        opt.run()
        posterior = opt.internal_coordinate_posterior()
    assert posterior is not None
    return {
        "name": "water_internal",
        "run_dir": str(tmp_path),
        "elems": ["O", "H", "H"],
        "cfg": {"coordinate_mode": "internal",
                "internal_coordinates": {"use_dihedrals": False, "damping": 1e-6}},
        "best": {
            "idx": 1, "coords": opt.coords.copy(), "freq_rms": 1.23, "energy": -76.0,
            "history": [{"iteration": 1, "freq_rms": 5.0, "step_norm": 1e-2},
                        {"iteration": 2, "freq_rms": 1.23, "step_norm": 1e-4}],
            "spectral_isotopologues_snapshot": [dict(iso)],
            "posterior": posterior,
        },
        "uncertainty_rows": _posterior_rows(posterior),
        "uncertainty_meta": {k: posterior.get(k) for k in
                             ("blocks", "objective_mode", "chi2_per_observation",
                              "n_observations", "alpha_q", "warnings")},
        "score": {"score": 75.0, "constrained_rank": 3, "internal_dof": 3},
    }


def test_write_outputs_internal_mode_exports_internal_tables(tmp_path):
    """With an internal prior in the fit, its provenance is exported too."""
    result = _fitted_water_result(tmp_path, ic_prior_weight=1.0)
    artifacts = write_outputs(result)
    assert artifacts["internal_uncertainty_csv"].is_file()
    assert artifacts["internal_covariance_csv"].is_file()
    assert artifacts["internal_identifiability_csv"].is_file()
    assert artifacts["internal_prior_provenance_csv"].is_file()
    # The prior-sensitivity export re-solved the fit without its quantum term,
    # so it described no fit this engine runs; it is gone, not empty.
    assert "internal_prior_sensitivity_csv" not in artifacts
    with artifacts["internal_prior_provenance_csv"].open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert rows
    assert "source" in rows[0]
    assert "mode" in rows[0]


def test_the_exported_covariance_is_the_fit_s_own(tmp_path):
    """Default fit, no internal prior: the covariance CSV is the posterior's
    matrix exactly, and there is no prior provenance to describe."""
    result = _fitted_water_result(tmp_path)
    artifacts = write_outputs(result)
    assert "internal_prior_provenance_csv" not in artifacts
    with artifacts["internal_covariance_csv"].open(newline="", encoding="utf-8") as fh:
        table = list(csv.reader(fh))
    names = table[0][1:]
    got = np.array([[float(v) for v in row[1:]] for row in table[1:]])
    assert names == result["best"]["posterior"]["names"]
    assert np.allclose(got, np.asarray(result["best"]["posterior"]["covariance"]),
                       rtol=1e-10, atol=0.0)


def test_write_outputs_exports_torsion_objective_csv(tmp_path):
    coords = np.array(
        [
            [0.0, 0.0, 0.1174],
            [0.0, 0.7572, -0.4696],
            [0.0, -0.7572, -0.4696],
        ],
        dtype=float,
    )
    result = {
        "name": "water_torsion",
        "run_dir": str(tmp_path),
        "elems": ["O", "H", "H"],
        "cfg": {"coordinate_mode": "internal"},
        "best": {
            "idx": 1,
            "coords": coords,
            "freq_rms": 1.23,
            "energy": -76.0,
            "history": [{"iteration": 1, "freq_rms": 1.23, "step_norm": 1e-3}],
            "spectral_isotopologues_snapshot": [
                {
                    "name": "H2-16O",
                    "masses": [15.99491461956, 1.00782503207, 1.00782503207],
                    "obs_constants": [835840.3, 435351.7, 278138.7],
                    "sigma_constants": [0.2, 0.2, 0.2],
                    "alpha_constants": [-43390.0, 10560.0, 6240.0],
                    "component_indices": [0, 1, 2],
                }
            ],
        },
        "torsion_objective_rows": [
            {
                "J": 0,
                "K": 0,
                "level_index": 0,
                "observed_cm-1": 10.0,
                "predicted_cm-1": 9.5,
                "residual_cm-1": 0.5,
            }
        ],
        "torsion_rms_cm-1": 0.5,
        "score": {"score": 75.0, "constrained_rank": 3, "internal_dof": 3},
    }
    artifacts = write_outputs(result)
    assert artifacts["torsion_objective_csv"].is_file()


def test_write_outputs_exports_torsion_transition_objective_csv(tmp_path):
    coords = np.array(
        [
            [0.0, 0.0, 0.1174],
            [0.0, 0.7572, -0.4696],
            [0.0, -0.7572, -0.4696],
        ],
        dtype=float,
    )
    result = {
        "name": "water_torsion_transition",
        "run_dir": str(tmp_path),
        "elems": ["O", "H", "H"],
        "cfg": {"coordinate_mode": "internal"},
        "best": {
            "idx": 1,
            "coords": coords,
            "freq_rms": 1.23,
            "energy": -76.0,
            "history": [{"iteration": 1, "freq_rms": 1.23, "step_norm": 1e-3}],
            "spectral_isotopologues_snapshot": [
                {
                    "name": "H2-16O",
                    "masses": [15.99491461956, 1.00782503207, 1.00782503207],
                    "component_indices": [0, 1, 2],
                    "obs_constants": [835840.3, 435351.7, 278138.7],
                    "sigma_constants": [0.2, 0.2, 0.2],
                    "alpha_constants": [0.0, 0.0, 0.0],
                }
            ],
        },
        "torsion_objective_rows": [
            {
                "J_lo": 0,
                "K_lo": 0,
                "level_lo": 0,
                "J_hi": 1,
                "K_hi": 0,
                "level_hi": 1,
                "observed_cm-1": 10.0,
                "predicted_cm-1": 9.5,
                "residual_cm-1": 0.5,
            }
        ],
        "torsion_rms_cm-1": 0.5,
        "score": {"score": 75.0, "constrained_rank": 3, "internal_dof": 3},
    }
    artifacts = write_outputs(result)
    assert artifacts["torsion_objective_csv"].is_file()


def test_write_outputs_exports_conformer_history(tmp_path):
    coords = np.array(
        [
            [0.0, 0.0, 0.1174],
            [0.0, 0.7572, -0.4696],
            [0.0, -0.7572, -0.4696],
        ],
        dtype=float,
    )
    result = {
        "name": "water_conf_mix",
        "run_dir": str(tmp_path),
        "elems": ["O", "H", "H"],
        "cfg": {"coordinate_mode": "internal"},
        "best": {
            "idx": 1,
            "coords": coords,
            "freq_rms": 1.23,
            "energy": -76.0,
            "history": [
                {"iteration": 1, "freq_rms": 2.0, "conformer_weights": [0.7, 0.3], "prior_wrms": 1.1},
                {"iteration": 2, "freq_rms": 1.2, "conformer_weights": [0.8, 0.2], "prior_wrms": 1.0},
            ],
            "spectral_isotopologues_snapshot": [
                {
                    "name": "H2-16O",
                    "masses": [15.99491461956, 1.00782503207, 1.00782503207],
                    "obs_constants": [835840.3, 435351.7, 278138.7],
                    "sigma_constants": [0.2, 0.2, 0.2],
                    "alpha_constants": [-43390.0, 10560.0, 6240.0],
                    "component_indices": [0, 1, 2],
                }
            ],
        },
        "score": {"score": 75.0, "constrained_rank": 3, "internal_dof": 3},
    }
    artifacts = write_outputs(result)
    assert artifacts["conformer_weights_history_csv"].is_file()
    assert artifacts["conformer_summary_json"].is_file()


def test_the_identifiability_table_reads_the_fit_s_own_jacobian(tmp_path, monkeypatch):
    """The multistart worker records the fit's weighted spectral Jacobian at
    its answer (spectral_jacobian_at_answer); an engine rebuilt from the
    isotopologue snapshot has none of the fit's weighting (T-153: correlated
    rows). A result without it falls back to that engine, as before."""
    import backend.internal.internal_fit as IF
    result = _fitted_water_result(tmp_path, ic_prior_weight=1.0)
    seen = []
    real = IF.spectral_jacobian_q
    monkeypatch.setattr(IF, "spectral_jacobian_q",
                        lambda J, B: seen.append(np.array(J, dtype=float)) or real(J, B))
    J_fit = np.full((3, 9), 3.0)
    result["best"]["spectral_jacobian_at_answer"] = J_fit
    write_outputs(result)
    assert seen and np.array_equal(seen[-1], J_fit)
    del result["best"]["spectral_jacobian_at_answer"]
    write_outputs(result)
    assert not np.array_equal(seen[-1], J_fit)
