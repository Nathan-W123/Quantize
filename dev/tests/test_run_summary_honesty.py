"""quantize run's summary says what it knows, not more (N55, T-105).

On HNCO at HF/6-31G (four constants that pin two combinations of its five
coordinates) the summary printed the spread between three starts under
"± std" (0.000002 A, 0.0012 deg) above a posterior giving 0.019 A and 6.2 deg,
and called a score of 87.4 a "strong geometry recovery". The score measures
agreement between starts, the fit to the data against the constants' stated
sigma, and null-space convergence -- not what the data determine.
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
from runner.run_generic import _prior_set_summary, _score_parts_summary, main as run_generic_main  # noqa: E402
from runner.usability import (  # noqa: E402
    prepare_run_directory, validate_config, write_html_report, write_markdown_report)

CONFIG = _ROOT / "dev" / "configs" / "water_analytic_endtoend.yaml"


def _posterior(labels, kinds=None, se=None, **extra):
    n = len(labels)
    kinds = kinds or ["bond"] * n
    post = {
        "names": [f"q{i}" for i in range(n)], "kinds": kinds,
        "values": [1.0] * n, "std_err": se or [0.01] * n,
        "labels": labels, "data_fraction": [0.5] * n,
    }
    post.update(extra)
    return {"posterior": post}


def test_the_prior_line_names_the_rows_the_data_do_not_support():
    best = _posterior(["data-constrained", "prior-dominated", "mixed information",
                       "fixed by symmetry", "unidentifiable"],
                      kinds=["bond", "angle", "bond", "angle", "bond"],
                      se=[0.001, np.radians(6.2), 0.01, 0.0, 0.019])
    assert _prior_set_summary(best) == "q1 ± 6.20 deg, q4 ± 0.0190 Å (unidentifiable) (rows below)"


def test_the_prior_line_when_every_row_has_data_support():
    line = _prior_set_summary(_posterior(["data-constrained", "mixed information"]))
    assert line == "no row below is prior-dominated or unidentifiable"


def test_no_posterior_no_prior_line():
    assert _prior_set_summary({}) is None
    # names present, so only the error guard stops it
    assert _prior_set_summary(_posterior(["prior-dominated"], error="boom")) is None
    assert _prior_set_summary(_posterior(["fixed by symmetry"])) is None


def _parts(score=87.4, stab=0.99, spec=0.98, null=0.97, ratio=0.11):
    return {"score": score, "stability_score": stab, "spectral_agreement_score": spec,
            "quantum_quality_score": null, "sigma_ratio": ratio}


def test_the_score_parts_are_stated_as_they_came_out():
    # base 98.3, so 87.4 carries x0.89 of health penalties
    assert _score_parts_summary(_parts(), 3) == (
        "the starts agree; the spectral RMS is within the constants' stated sigma; "
        "health penalties x0.89")
    s = _score_parts_summary(_parts(score=55.4, stab=0.95, spec=0.0, null=0.95, ratio=2717.94), 3)
    assert s.startswith("the starts agree; the spectral RMS is 2.72e+03x the constants' stated sigma")
    s = _score_parts_summary(_parts(score=20.0, stab=0.2, spec=0.9, null=0.3, ratio=0.5), 3)
    assert s.startswith("the starts disagree; ") and "not converged" in s


def test_a_ratio_above_one_is_never_called_within_sigma():
    # a spectral part of 0.65 (ratio 2.18) used to read as "within the stated sigma"
    s = _score_parts_summary(_parts(spec=float(np.exp(-2.18 / 5.0)), ratio=2.18), 3)
    assert "within" not in s and "2.18x" in s


def test_one_start_does_not_claim_the_starts_agree():
    s = _score_parts_summary(_parts(stab=1.0), 1)
    assert s.startswith("one start, so agreement between starts is not tested")
    assert "starts agree" not in s


def test_missing_or_nan_parts_are_not_read_as_passing():
    assert _score_parts_summary({}, 3) == "no score parts available"
    s = _score_parts_summary(_parts(stab=float("nan"), ratio=float("nan")), 3)
    assert "agree" not in s and "within" not in s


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
    assert f"standard deviation across the {len(res['results'])} start(s)" in summary
    assert "is the uncertainty summary below" in summary
    assert "Convergence score" in summary and "Success score" not in summary
    assert "Verdict" not in summary

    # The data part is this fixture's ratio to the config's bare sigma (N56).
    ratio = float(res["score"]["sigma_ratio"])
    parts = next(l for l in summary.splitlines() if "Score parts" in l)
    assert ratio > 1.0 and f"{ratio:.3g}x" in parts and "within" not in parts

    # The prior line against the posterior's own labels, row by row.
    post = res["best"]["posterior"]
    line = next(l for l in summary.splitlines() if "Not from the data" in l)
    for name, label in zip(post["names"], post["labels"]):
        if label in ("prior-dominated", "unidentifiable"):
            assert name in line, (name, label)
    if not any(l in ("prior-dominated", "unidentifiable") for l in post["labels"]):
        assert line.endswith("no row below is prior-dominated or unidentifiable")

    for writer, name in ((write_markdown_report, "report.md"), (write_html_report, "report.html")):
        path = tmp_path / name
        writer(path, res)
        body = path.read_text(encoding="utf-8")
        assert "Convergence score" in body and "Success score" not in body, name
