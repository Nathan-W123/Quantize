"""quantize uncertainty writes under the config's stated output.root (T-218).

It used to write under output/trials whatever output.root said, while
quantize run honoured it. A config that states no root keeps that place.
"""
import contextlib
import io
import json
import sys
from pathlib import Path

import pytest
import yaml

_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_ROOT / ".github"))
sys.path.insert(0, str(_ROOT))

import dev.analytic_water_backend  # noqa: F401,E402  (registers analytic_water)
import cli  # noqa: E402

BASE = yaml.safe_load((_ROOT / "dev" / "configs" / "water_analytic_endtoend.yaml").read_text())
NAME = BASE["name"]
_ARGS = ["--mode", "bootstrap", "--samples", "2", "--workers", "1", "--seed", "3"]


def _config(tmp_path, output, **extra):
    cfg = dict(BASE)
    if output is _ABSENT:
        cfg.pop("output", None)
    else:
        cfg["output"] = output
    cfg.update(extra)
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path


_ABSENT = object()


def _uncertainty(path, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = cli.main(["uncertainty", str(path)] + _ARGS)
    return code, err.getvalue()


def _bundles(tmp_path):
    return sorted(p.relative_to(tmp_path).as_posix()
                  for p in tmp_path.rglob("uncertainty_run_summary.json"))


def test_a_stated_root_holds_the_fit_its_starts_and_its_bundle(tmp_path, monkeypatch):
    path = _config(tmp_path, {"root": "elsewhere/out", "artifacts": True})
    code, err = _uncertainty(path, tmp_path, monkeypatch)
    assert code == 0, err[-2000:]
    assert _bundles(tmp_path) == [f"elsewhere/out/single/{NAME}/uncertainty_v2/uncertainty_run_summary.json"]
    assert (tmp_path / "elsewhere" / "out" / "multistart_runs" / NAME).is_dir()
    assert not (tmp_path / "output").exists(), "nothing is left under output/trials"


@pytest.mark.parametrize("output", [_ABSENT, None, {"artifacts": True}, {"root": None}],
                         ids=["no-output", "output-null", "no-root", "root-null"])
def test_a_config_that_states_no_root_keeps_today_s_place(output, tmp_path, monkeypatch):
    path = _config(tmp_path, output)
    code, err = _uncertainty(path, tmp_path, monkeypatch)
    assert code == 0, err[-2000:]
    assert _bundles(tmp_path) == [f"output/trials/single/{NAME}/uncertainty_v2/uncertainty_run_summary.json"]
    assert (tmp_path / "output" / "trials" / "multistart_runs" / NAME).is_dir()


def test_the_shipped_root_is_honoured_too(tmp_path, monkeypatch):
    """Stating the default root is stating a root: the shipped configs state
    output/runs, and their uncertainty runs now land there beside quantize
    run's."""
    path = _config(tmp_path, {"root": "output/runs", "artifacts": True})
    code, err = _uncertainty(path, tmp_path, monkeypatch)
    assert code == 0, err[-2000:]
    assert _bundles(tmp_path) == [f"output/runs/single/{NAME}/uncertainty_v2/uncertainty_run_summary.json"]


def test_a_root_is_read_as_quantize_run_reads_it(tmp_path, monkeypatch):
    """User-expanded, and relative to the working directory, not the config's."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    path = _config(tmp_path, {"root": "~/q", "artifacts": True})
    code, err = _uncertainty(path, tmp_path, monkeypatch)
    assert code == 0, err[-2000:]
    assert _bundles(tmp_path) == [f"home/q/single/{NAME}/uncertainty_v2/uncertainty_run_summary.json"]

    sub = tmp_path / "work"
    sub.mkdir()
    path = _config(tmp_path, {"root": "rel", "artifacts": True})
    code, err = _uncertainty(path, sub, monkeypatch)
    assert code == 0, err[-2000:]
    assert (sub / "rel" / "single" / NAME / "uncertainty_v2" / "uncertainty_run_summary.json").is_file()
    assert not (tmp_path / "rel").exists()


def test_a_config_error_replaces_the_last_bundle_under_its_root(tmp_path, monkeypatch):
    """The failure's bundle goes where the last success's went, so a stale
    exit-0 bundle cannot outlive a failed run."""
    good = _config(tmp_path, {"root": "elsewhere/out", "artifacts": True})
    code, err = _uncertainty(good, tmp_path, monkeypatch)
    assert code == 0, err[-2000:]
    bad = _config(tmp_path, {"root": "elsewhere/out", "artifacts": True},
                  internal_coordinates="abc")
    code, err = _uncertainty(bad, tmp_path, monkeypatch)
    assert code == 2
    hits = _bundles(tmp_path)
    assert hits == [f"elsewhere/out/single/{NAME}/uncertainty_v2/uncertainty_run_summary.json"]
    bundle = json.loads((tmp_path / hits[0]).read_text(encoding="utf-8"))
    assert bundle["exit_status"] == 2 and bundle["config_error"].startswith("config:")


def test_a_usage_error_replaces_the_last_bundle_under_its_root(tmp_path, monkeypatch):
    """A refusal after the config loads (here --samples 0) is placed by the
    same rule as the fit."""
    good = _config(tmp_path, {"root": "elsewhere/out", "artifacts": True})
    code, err = _uncertainty(good, tmp_path, monkeypatch)
    assert code == 0, err[-2000:]
    monkeypatch.chdir(tmp_path)
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        code = cli.main(["uncertainty", str(good), "--samples", "0"])
    assert code == 2
    hits = _bundles(tmp_path)
    assert hits == [f"elsewhere/out/single/{NAME}/uncertainty_v2/uncertainty_run_summary.json"]
    assert json.loads((tmp_path / hits[0]).read_text(encoding="utf-8"))["exit_status"] == 2


def test_the_placed_workdir_is_the_optimizer_s(tmp_path, monkeypatch):
    """The stale-bundle path is computed from the config alone; it must be
    the folder the fit then writes in."""
    from runner.run_from_config import build_optimizer_from_config
    from runner.run_generic import config_workdir
    from runner.usability import load_config
    monkeypatch.chdir(tmp_path)
    path = _config(tmp_path, {"root": "elsewhere/out", "artifacts": True})
    cfg = cli._placed_under_stated_root(load_config(path), cli._raw_config_mapping(path))
    with contextlib.redirect_stdout(io.StringIO()):
        opt = build_optimizer_from_config(cfg, multistart=False, verbose=False)
    assert config_workdir(cfg) == opt.workdir == str(tmp_path / "elsewhere" / "out" / "single" / NAME)


def test_placing_leaves_the_loaded_config_alone(tmp_path):
    from runner.usability import load_config
    path = _config(tmp_path, {"root": "elsewhere/out", "artifacts": True})
    cfg = load_config(path)
    placed = cli._placed_under_stated_root(cfg, cli._raw_config_mapping(path))
    assert "_run_dir" not in cfg and "_run_dir" in placed
    assert cli._placed_under_stated_root(cfg, None) is cfg


def _success_then(path_bad, tmp_path, monkeypatch, output_good=_ABSENT):
    """A success with no root stated, then ``path_bad``'s run in the same
    folder; returns the bad run's exit code and the bundles left."""
    good = _config(tmp_path, output_good)
    code, err = _uncertainty(good, tmp_path, monkeypatch)
    assert code == 0, err[-2000:]
    code, _ = _uncertainty(path_bad, tmp_path, monkeypatch)
    return code, _bundles(tmp_path)


@pytest.mark.parametrize("root", ["", "   "], ids=["empty", "spaces"])
def test_a_blank_root_is_refused_where_a_config_without_one_ran(root, tmp_path, monkeypatch):
    """validate_config refuses a blank root; the refusal must replace the
    last success's bundle, which sat under output/trials, not start a folder
    named by the blank."""
    bad = tmp_path / "bad.yaml"
    cfg = dict(BASE)
    cfg["output"] = {"root": root, "artifacts": True}
    bad.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    code, hits = _success_then(bad, tmp_path, monkeypatch)
    assert code == 2
    assert hits == [f"output/trials/single/{NAME}/uncertainty_v2/uncertainty_run_summary.json"]
    assert json.loads((tmp_path / hits[0]).read_text(encoding="utf-8"))["exit_status"] == 2


def test_an_output_that_is_not_a_mapping_is_refused_where_it_would_run(tmp_path, monkeypatch):
    bad = tmp_path / "bad.yaml"
    cfg = dict(BASE)
    cfg["output"] = "foo"
    bad.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    code, hits = _success_then(bad, tmp_path, monkeypatch)
    assert code == 2
    assert hits == [f"output/trials/single/{NAME}/uncertainty_v2/uncertainty_run_summary.json"]
    bundle = json.loads((tmp_path / hits[0]).read_text(encoding="utf-8"))
    assert bundle["exit_status"] == 2 and bundle["config_error"].startswith("config:")


@pytest.mark.parametrize("root", [0, 5], ids=["zero", "five"])
def test_a_root_that_is_not_a_string_is_read_as_quantize_run_reads_it(root, tmp_path, monkeypatch):
    """quantize run takes str(root) (prepare_run_directory); so does this.
    That validation lets a number through is a separate gap (backlog)."""
    path = _config(tmp_path, {"root": root, "artifacts": True})
    code, err = _uncertainty(path, tmp_path, monkeypatch)
    assert code == 0, err[-2000:]
    assert _bundles(tmp_path) == [f"{root}/single/{NAME}/uncertainty_v2/uncertainty_run_summary.json"]


def test_a_root_through_a_link_resolves_as_the_filesystem_does(tmp_path, monkeypatch):
    """link/../out names the folder beside the link's target, as quantize
    run's open() reads it, not a folder beside the link."""
    (tmp_path / "elsewhere" / "tgt").mkdir(parents=True)
    (tmp_path / "link").symlink_to(tmp_path / "elsewhere" / "tgt")
    path = _config(tmp_path, {"root": "link/../out", "artifacts": True})
    code, err = _uncertainty(path, tmp_path, monkeypatch)
    assert code == 0, err[-2000:]
    assert _bundles(tmp_path) == [f"elsewhere/out/single/{NAME}/uncertainty_v2/uncertainty_run_summary.json"]
