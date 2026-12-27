"""A rebuilt report is the report the run wrote (T-208, B10).

`quantize report` rebuilds report.md from the run directory's
report_payload.json. The payload lacked part of what report.md reads, so the
rebuilt report lost, measured on the analytic water fixture: the
rovibrational-corrections table, the conformer section, the bond-offset line
and the outputs list (and, with three isotopologues, the Kraitchman section).
The payload now carries each of them; the corrections table as plain rows,
since the isotopologues' correction objects are not JSON.
"""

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

import dev.analytic_water_backend  # noqa: E402,F401  (registers analytic_water)
import backend.spectral.spectral as SP  # noqa: E402
from backend.spectral.correction_models import RovibCorrection  # noqa: E402
from runner.reporting import generate_rovib_report_section, rovib_report_rows  # noqa: E402

CONFIG = _ROOT / "dev" / "configs" / "water_analytic_endtoend.yaml"
M_O, M_H, M_D = 15.99491461956, 1.00782503207, 2.01410177812


def _run(tmp_path, edit=None):
    from runner.run_generic import main as run_generic_main
    from runner.usability import prepare_run_directory, validate_config

    cfg = copy.deepcopy(yaml.safe_load(CONFIG.read_text(encoding="utf-8")))
    if edit is not None:
        edit(cfg)
    cfg["output"] = {"root": str(tmp_path / "runs"), "artifacts": True}
    validate_config(cfg)
    prepare_run_directory(cfg, CONFIG)
    with contextlib.redirect_stdout(io.StringIO()):
        result = run_generic_main(cfg, refresh_hessian=True)
    return Path(result["run_dir"])


def _rebuilt(run_dir):
    from runner.usability import rebuild_report_from_run_dir

    written = {n: (run_dir / n).read_text(encoding="utf-8") for n in ("report.md", "report.html")}
    for n in written:
        (run_dir / n).unlink()
    rebuild_report_from_run_dir(run_dir)
    return written, {n: (run_dir / n).read_text(encoding="utf-8") for n in written}


def _three_isotopologues(cfg):
    x = np.array([[0, 0, 0.0], [0, 0.7572, 0.5865], [0, -0.7572, 0.5865]])
    base = cfg["isotopologues"][0]
    for name, m in (("D2-16O", [M_O, M_D, M_D]), ("HD-16O", [M_O, M_H, M_D])):
        iso = dict(base, name=name, masses=m)
        iso["obs_b0_mhz"] = [float(v) for v in SP._rotational_constants(x, np.array(m))]
        cfg["isotopologues"].append(iso)
    cfg["symmetry"] = "auto"


def test_a_rebuilt_report_is_the_one_the_run_wrote(tmp_path):
    written, rebuilt = _rebuilt(_run(tmp_path))
    md = written["report.md"]
    for part in ("## Rovibrational corrections", "## Conformers", "Bond-class offsets not applied",
                 "- `exports/rovib_corrections.csv`", "- `exports/conformer_summary.json`"):
        assert part in md                                                 # premise
    assert rebuilt == written


def test_a_rebuilt_report_keeps_its_substitution_analysis(tmp_path):
    written, rebuilt = _rebuilt(_run(tmp_path, _three_isotopologues))
    assert "## Kraitchman Substitution Analysis (rs)" in written["report.md"]   # premise
    assert "- `exports/kraitchman_rs.csv`" in written["report.md"]
    assert rebuilt == written


@pytest.mark.parametrize("transitions", [False, True])
def test_a_rebuilt_report_keeps_its_torsion_table(tmp_path, monkeypatch, transitions):
    # No offline run fits torsion levels: the rows are handed to the outputs
    # as a torsion run hands them.
    import runner.run_generic as RG
    import runner.usability as U

    level = {"J": 1, "K": 0, "level_index": 2, "observed_cm-1": 101.25,
             "predicted_cm-1": 101.5, "residual_cm-1": -0.25}
    trans = {"J_lo": 0, "K_lo": 0, "level_lo": 0, "J_hi": 1, "K_hi": 0, "level_hi": 1,
             "observed_cm-1": 7.5, "predicted_cm-1": 7.25, "residual_cm-1": 0.25}
    real = U.write_outputs

    def with_torsion(result):
        result["torsion_objective_rows"] = [trans if transitions else level]
        result["torsion_rms_cm-1"] = 0.25
        return real(result)
    monkeypatch.setattr(RG, "write_outputs", with_torsion)
    written, rebuilt = _rebuilt(_run(tmp_path))
    assert "## Torsion Objective" in written["report.md"]                  # premise
    assert "- Torsion RMS (cm^-1): `0.250000`" in written["report.md"]
    assert rebuilt == written


def test_a_torsion_run_s_report_shows_its_lam_section_and_rebuilds_it(tmp_path):
    # The run kept the torsion summary only under torsion_artifacts and
    # report.md read it from the top of the result: no report showed it.
    def torsion(cfg):
        cfg["torsion_hamiltonian"] = {
            "enabled": True, "F": 5.0, "rho": 0.1, "n_basis": 5, "n_levels": 4,
            "J_values": [0, 1], "K_values": [0],
            "potential": {"v0": 20.0, "vcos": {"3": -20.0}}}
    run_dir = _run(tmp_path, torsion)
    saved = json.loads((run_dir / "exports" / "torsion_summary.json").read_text(encoding="utf-8"))
    written, rebuilt = _rebuilt(run_dir)
    md = written["report.md"]
    assert "## LAM / Torsion Summary" in md
    assert f"| F (internal-rotation constant) | {saved['F_cm-1']:.5f} |" in md
    assert f"| ρ (coupling parameter) | {saved['rho']:.7f} |" in md
    for w in saved["warnings"]:
        assert f"- {w}" in md
    assert rebuilt == written


def test_an_older_payload_still_rebuilds(tmp_path):
    # A payload written before these fields: the report rebuilds without them,
    # as it did, instead of failing.
    run_dir = _run(tmp_path)
    path = run_dir / "report_payload.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    for k in ("rovib_report_rows", "bond_offsets", "kraitchman", "torsion_summary",
              "torsion_objective_rows", "torsion_rms_cm-1", "report_artifacts"):
        payload.pop(k, None)
    payload["best"].pop("conformer_summary", None)
    path.write_text(json.dumps(payload), encoding="utf-8")
    _, rebuilt = _rebuilt(run_dir)
    md = rebuilt["report.md"]
    assert "## Final Geometry" in md and "## Rovibrational corrections" not in md
    assert "- `exports/residuals.csv`" in md and "- `exports/rovib_corrections.csv`" not in md


def test_the_corrections_table_renders_the_same_from_its_rows():
    # Through JSON, as the payload stores it: a correction with warnings and
    # a missing component (NaN), and a species with only legacy alpha.
    rc = RovibCorrection(isotopologue="X", alpha_A=10.0, alpha_B=4.0, delta_vib_A=5.0,
                         delta_vib_B=2.0, sigma_delta_A=0.5, sigma_delta_B=0.25,
                         source="harmonic_hessian", method="hf", basis="sto-3g",
                         status="ok", warnings=["first", "second"])
    isos = [
        {"name": "X", "obs_constants": [1000.0, 500.0], "sigma_constants": [0.1, 0.1],
         "component_indices": [0, 1], "rovib_correction": rc},
        {"name": "Y", "obs_constants": [900.0, 450.0, 300.0], "sigma_constants": [0.1, 0.1, 0.1],
         "alpha_constants": [2.0, 1.0, 0.5], "component_indices": [0, 1, 2]},
    ]
    entries = json.loads(json.dumps(rovib_report_rows(isos)))
    text = generate_rovib_report_section(isos)
    assert "- **X**:" in text and "    - second" in text                  # premise
    assert "| X | A | 1000.0000 |" in text and "| Y | C | 300.0000 |" in text
    assert generate_rovib_report_section(entries=entries) == text
    assert generate_rovib_report_section([]) == generate_rovib_report_section(entries=[])
