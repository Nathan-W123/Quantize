"""quantize run's summary says what it knows, not more (N55, T-104).

On HNCO at HF/6-31G (four constants, two of five coordinates pinned by the
data) the summary printed the spread between three starts under "± std"
(0.000002 A, 0.0012 deg) above a posterior giving 0.019 A and 6.2 deg, and
called a score of 87.4 a "strong geometry recovery". The score measures how
settled the fit is (agreement between starts, reproduction of the data,
null-space convergence), not what the data determine.
"""
from __future__ import annotations

import contextlib
import copy
import io
import sys
from pathlib import Path

import numpy as np
import yaml

_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_ROOT / ".github"))
sys.path.insert(0, str(_ROOT))

import dev.analytic_water_backend  # noqa: F401,E402  (registers analytic_water)
from runner.run_generic import _convergence_verdict, _prior_set_summary, main as run_generic_main  # noqa: E402
from runner.usability import (  # noqa: E402
    prepare_run_directory, validate_config, write_html_report, write_markdown_report)

CONFIG = _ROOT / "dev" / "configs" / "water_analytic_endtoend.yaml"


def _posterior(labels, kinds=None, se=None):
    n = len(labels)
    kinds = kinds or ["bond"] * n
    return {"posterior": {
        "names": [f"q{i}" for i in range(n)], "kinds": kinds,
        "values": [1.0] * n, "std_err": se or [0.01] * n,
        "labels": labels, "data_fraction": [0.5] * n,
    }}


def test_the_prior_line_names_only_prior_dominated_rows():
    best = _posterior(["data-constrained", "prior-dominated", "mixed information",
                       "fixed by symmetry", "prior-dominated"],
                      kinds=["bond", "angle", "bond", "angle", "bond"],
                      se=[0.001, np.radians(6.2), 0.01, 0.0, 0.019])
    line = _prior_set_summary(best)
    assert line.startswith("q1 ± 6.20 deg, q4 ± 0.0190 Å")
    assert "q0" not in line and "q2" not in line and "q3" not in line


def test_the_prior_line_says_nothing_was_set_by_the_prior():
    line = _prior_set_summary(_posterior(["data-constrained", "mixed information"]))
    assert line.startswith("nothing")


def test_the_verdict_names_what_pulled_the_score_down():
    good = {"score": 87.4, "stability_score": 0.99, "spectral_agreement_score": 0.98,
            "quantum_quality_score": 0.97, "sigma_ratio": 0.11}
    assert _convergence_verdict(good) == "settled: the starts agree and the residuals are within the stated sigma"
    bad = {"score": 55.4, "stability_score": 0.95, "spectral_agreement_score": 0.0,
           "quantum_quality_score": 0.95, "sigma_ratio": 2717.94}
    assert _convergence_verdict(bad) == "not settled: the spectral RMS is 2.72e+03x the constants' stated sigma"
    split = {"score": 65.0, "stability_score": 0.2, "spectral_agreement_score": 0.9,
             "quantum_quality_score": 0.3, "sigma_ratio": 0.5}
    v = _convergence_verdict(split)
    assert v.startswith("partly settled: the starts disagree; ") and "not converged" in v


def test_no_posterior_no_prior_line():
    assert _prior_set_summary({}) is None
    assert _prior_set_summary({"posterior": {"error": "boom"}}) is None
    assert _prior_set_summary(_posterior(["fixed by symmetry"])) is None


def test_the_printed_and_written_summaries_do_not_overstate(tmp_path):
    cfg = copy.deepcopy(yaml.safe_load(CONFIG.read_text(encoding="utf-8")))
    cfg["output"] = {"root": str(tmp_path / "runs"), "artifacts": False}
    validate_config(cfg)
    prepare_run_directory(cfg, CONFIG)
    with contextlib.redirect_stdout(io.StringIO()) as out:
        res = run_generic_main(cfg, refresh_hessian=False)
    text = out.getvalue()
    summary = text[text.index("Inferred geometry"):text.index("Internal-coordinate uncertainty summary")]
    assert "± std" not in summary
    assert "start spread" in summary and "how well each value is known" in summary
    assert "Convergence score" in summary and "Success score" not in summary
    assert "strong geometry recovery" not in summary
    assert f"Verdict              : {_convergence_verdict(res['score'])}" in summary
    expect = _prior_set_summary(res["best"])
    assert expect is not None, "the end-to-end fit runs in internal coordinates"
    assert f"Set by the prior     : {expect}" in summary

    for writer, name in ((write_markdown_report, "report.md"), (write_html_report, "report.html")):
        path = tmp_path / name
        writer(path, res)
        body = path.read_text(encoding="utf-8")
        assert "Convergence score" in body and "Success score" not in body, name
