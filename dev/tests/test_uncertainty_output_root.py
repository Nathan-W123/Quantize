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


@pytest.mark.parametrize("root", [0, 5, False], ids=["zero", "five", "false"])
def test_a_root_that_is_not_text_is_refused_where_a_config_without_one_runs(root, tmp_path, monkeypatch):
    """It used to pass validation and name a folder by its str() (T-218's
    verifier); now validate_config refuses it, and the refusal's bundle goes
    where a config that states no root runs, not into a folder it names."""
    path = _config(tmp_path, {"root": root, "artifacts": True})
    code, err = _uncertainty(path, tmp_path, monkeypatch)
    assert code == 2 and "'output.root' must be a folder path written as text" in err
    assert _bundles(tmp_path) == [f"output/trials/single/{NAME}/uncertainty_v2/uncertainty_run_summary.json"]
    assert not (tmp_path / str(root)).exists()


def test_a_root_through_a_link_resolves_as_the_filesystem_does(tmp_path, monkeypatch):
    """link/../out names the folder beside the link's target, as quantize
    run's open() reads it, not a folder beside the link."""
    (tmp_path / "elsewhere" / "tgt").mkdir(parents=True)
    (tmp_path / "link").symlink_to(tmp_path / "elsewhere" / "tgt")
    path = _config(tmp_path, {"root": "link/../out", "artifacts": True})
    code, err = _uncertainty(path, tmp_path, monkeypatch)
    assert code == 0, err[-2000:]
    assert _bundles(tmp_path) == [f"elsewhere/out/single/{NAME}/uncertainty_v2/uncertainty_run_summary.json"]


# ── The config's output section, for every command (T-219) ──────────────────

@pytest.mark.parametrize("key", ["root", "run_dir"])
@pytest.mark.parametrize("value", [5, 0, True, False, 2.5, ["a", "b"], {"a": 1}],
                         ids=["5", "0", "true", "false", "2.5", "list", "dict"])
def test_validation_refuses_an_output_path_that_is_not_text(key, value):
    from runner.usability import ConfigError, validate_config
    from runner.config_schema import normalize_config
    cfg = normalize_config(dict(BASE, output={"root": "output/runs", key: value}))
    with pytest.raises(ConfigError, match=rf"'output\.{key}' must be a folder path written as text"):
        validate_config(cfg)


@pytest.mark.parametrize("value", ["output/runs", "~/q", Path("a/b")], ids=["text", "home", "path"])
def test_validation_keeps_an_output_path_written_as_text(value):
    from runner.usability import validate_config
    from runner.config_schema import normalize_config
    validate_config(normalize_config(dict(BASE, output={"root": value, "run_dir": value})))


def test_a_yaml_root_that_reads_as_a_number_is_refused(tmp_path):
    """The case that bites: YAML reads 2024_01 as the integer 202401."""
    from runner.usability import ConfigError, load_config, validate_config
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(dict(BASE, output=None)).replace("output: null", "output:\n  root: 2024_01"),
                    encoding="utf-8")
    cfg = load_config(path)
    assert cfg["output"]["root"] == 202401
    with pytest.raises(ConfigError, match="202401"):
        validate_config(cfg)


@pytest.mark.parametrize("output", [{"root": None}, {"root": None, "artifacts": False}, None, {}],
                         ids=["root-null", "root-null-artifacts", "output-null", "empty"])
def test_a_null_root_is_no_root(output):
    from paths import OUTPUT_RUNS_DIR
    from runner.config_schema import normalize_config
    assert normalize_config(dict(BASE, output=output))["output"]["root"] == str(OUTPUT_RUNS_DIR)


def test_quantize_run_with_a_null_root_writes_under_the_default_root(tmp_path, monkeypatch):
    """It wrote into a folder named None."""
    path = _config(tmp_path, {"root": None, "artifacts": True})
    monkeypatch.chdir(tmp_path)
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        code = cli.main(["run", str(path)])
    assert code in (0, None)
    assert not (tmp_path / "None").exists()
    runs = [p.name for p in (tmp_path / "output" / "runs").iterdir()]
    assert len(runs) == 1 and runs[0].endswith(NAME), runs


def test_a_stated_root_is_unchanged_by_normalization():
    from runner.config_schema import normalize_config
    assert normalize_config(dict(BASE, output={"root": "elsewhere"}))["output"]["root"] == "elsewhere"


# ── output.run_dir, which quantize run puts before the root (T-220) ─────────

@pytest.mark.parametrize("output, where", [
    ({"run_dir": "rd"}, "rd"),
    ({"root": "elsewhere/out", "run_dir": "rd"}, "rd"),
    ({"root": "elsewhere/out", "run_dir": None}, "elsewhere/out"),
], ids=["run_dir-alone", "run_dir-before-root", "run_dir-null"])
def test_a_stated_run_dir_comes_before_the_root(output, where, tmp_path, monkeypatch):
    path = _config(tmp_path, dict(output, artifacts=True))
    code, err = _uncertainty(path, tmp_path, monkeypatch)
    assert code == 0, err[-2000:]
    assert _bundles(tmp_path) == [f"{where}/single/{NAME}/uncertainty_v2/uncertainty_run_summary.json"]
    assert (tmp_path / where / "multistart_runs" / NAME).is_dir()
    assert not (tmp_path / "output").exists()


def test_a_run_dir_is_reused_by_a_later_run(tmp_path, monkeypatch):
    """quantize run refuses a run_dir that exists (a fresh folder per run);
    the uncertainty command keeps one folder per config and replaces its
    bundle, as it does under a root."""
    path = _config(tmp_path, {"run_dir": "rd", "artifacts": True})
    for _ in range(2):
        code, err = _uncertainty(path, tmp_path, monkeypatch)
        assert code == 0, err[-2000:]
    assert _bundles(tmp_path) == [f"rd/single/{NAME}/uncertainty_v2/uncertainty_run_summary.json"]


@pytest.mark.parametrize("run_dir", ["", "   ", 5], ids=["empty", "spaces", "number"])
def test_a_refused_run_dir_is_refused_where_the_root_ran(run_dir, tmp_path, monkeypatch):
    """A blank or non-text run_dir is refused by validate_config; the
    refusal replaces the bundle the root's last success left, not one in a
    folder the bad value names."""
    good = _config(tmp_path, {"root": "elsewhere/out", "artifacts": True})
    code, err = _uncertainty(good, tmp_path, monkeypatch)
    assert code == 0, err[-2000:]
    bad = _config(tmp_path, {"root": "elsewhere/out", "run_dir": run_dir, "artifacts": True})
    code, err = _uncertainty(bad, tmp_path, monkeypatch)
    assert code == 2 and "output.run_dir" in err
    hits = _bundles(tmp_path)
    assert hits == [f"elsewhere/out/single/{NAME}/uncertainty_v2/uncertainty_run_summary.json"]
    assert json.loads((tmp_path / hits[0]).read_text(encoding="utf-8"))["exit_status"] == 2


def test_a_run_dir_is_read_as_quantize_run_reads_it(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    path = _config(tmp_path, {"run_dir": "~/rd", "artifacts": True})
    code, err = _uncertainty(path, tmp_path, monkeypatch)
    assert code == 0, err[-2000:]
    assert _bundles(tmp_path) == [f"home/rd/single/{NAME}/uncertainty_v2/uncertainty_run_summary.json"]
