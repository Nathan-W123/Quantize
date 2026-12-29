from __future__ import annotations

import csv
import os
import json
import re
import shutil
import hashlib
import html
from datetime import datetime, UTC
from pathlib import Path
from typing import Any

import numpy as np
from backend.spectral.spectral_model import normalize_spectral_model
from runner.config_schema import CONFIG_SCHEMA_VERSION, normalize_config

try:
    import yaml
except ModuleNotFoundError:  # pragma: no cover - handled by load_config error path
    yaml = None


COMPONENT_LABELS = ("A", "B", "C")
VALID_PRESETS = {"FAST_DEBUG", "BALANCED", "STRICT"}
#: Backend modules that register themselves on import but are not imported by
#: backend/__init__.py, because they depend on an optional package.
_OPTIONAL_BACKEND_MODULES = ("dev.pyscf_backend",)


def register_optional_backends() -> None:
    """Import the backend modules that register themselves on import.

    Without this the registry holds whatever happened to be imported first, so
    the set of accepted backend names depended on the caller. It really did:
    ``python -m cli validate`` rejected a perfectly good pyscf_hf config --
    "must be one of none, orca, psi4" -- because cli.py never imported
    dev.pyscf_backend, while the web UI accepted the same file because it did.
    A config that one entry point runs and another refuses is the worst kind of
    inconsistency, so registration happens here, once, for every caller.

    Failures are swallowed on purpose: an install without pyscf is a valid
    install, and the only consequence is that its name is not offered.
    """
    import importlib

    for name in _OPTIONAL_BACKEND_MODULES:
        try:
            importlib.import_module(name)
        except Exception:  # noqa: BLE001 - absence is not an error
            pass


def valid_backends() -> set[str]:
    """Backend names accepted in a config: whatever is registered, plus "none".

    Consulting the registry rather than a hardcoded list is what makes
    ``@register_backend`` actually usable — base_backend.py tells you to add a
    backend by registering it and importing it from backend/__init__.py, but a
    hardcoded validator rejected the new name before the runner ever saw it.

    Optional backends are registered first, so the answer does not depend on
    which module the caller happened to import.
    """
    from backend.registry import list_backends

    register_optional_backends()
    return set(list_backends()) | {"none"}


# Retained as a module-level name for callers that imported it.
#: run_generic handles all four, and its own error message for an unknown one
#: says "Use: smiles, bonds, pubchem, or coords" -- but "smiles" was missing
#: here, so the validator refused a geometry the runner knows how to build.
VALID_GEOMETRY_METHODS = {"smiles", "bonds", "pubchem", "coords"}
_ELEMENT_RE = re.compile(r"^[A-Z][a-z]?$")
_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9_.-]+")


class ConfigError(ValueError):
    """Raised when a Quantize config is invalid."""


def load_config(path: Path | str) -> dict[str, Any]:
    """Load a Quantize YAML or JSON config file."""
    cfg_path = Path(path)
    if not cfg_path.is_file():
        raise ConfigError(f"Config file not found: {cfg_path}")
    suffix = cfg_path.suffix.lower()
    try:
        text = cfg_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ConfigError(f"Could not read {cfg_path}: {exc}") from exc
    try:
        if suffix == ".json":
            data = json.loads(text)
        elif suffix in {".yaml", ".yml"}:
            if yaml is None:
                raise ConfigError("PyYAML is required to read YAML configs. Install PyYAML.")
            data = yaml.safe_load(text)
        else:
            raise ConfigError("Config file must end in .yaml, .yml, or .json.")
    except ConfigError:
        raise
    except Exception as exc:
        raise ConfigError(f"Could not parse {cfg_path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"Config {cfg_path} must contain a mapping/object at top level.")
    try:
        return normalize_config(data)
    except ConfigError:
        raise
    except (ValueError, TypeError, KeyError, AttributeError) as exc:
        # A block of the wrong shape ("internal_coordinates: abc") failed
        # inside the normalizer with Python's own message.
        raise ConfigError(f"Could not normalize {cfg_path}: {type(exc).__name__}: {exc}") from exc


def _expect_mapping(cfg: dict[str, Any], key: str) -> dict[str, Any]:
    value = cfg.get(key, {})
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ConfigError(f"'{key}' must be a mapping/object.")
    return value


def _as_list(value: Any, path: str) -> list[Any]:
    if not isinstance(value, list):
        raise ConfigError(f"'{path}' must be a list.")
    return value


def _check_numeric_list(value: Any, path: str, n: int | None = None, positive: bool = False) -> None:
    items = _as_list(value, path)
    if n is not None and len(items) != n:
        raise ConfigError(f"'{path}' must contain {n} values; got {len(items)}.")
    for i, item in enumerate(items):
        try:
            x = float(item)
        except (TypeError, ValueError) as exc:
            raise ConfigError(f"'{path}[{i}]' must be numeric; got {item!r}.") from exc
        if not np.isfinite(x):
            raise ConfigError(f"'{path}[{i}]' must be finite; got {item!r}.")
        if positive and x <= 0.0:
            raise ConfigError(f"'{path}[{i}]' must be positive; got {item!r}.")


def cd_model_sigma_problem(block: Any, where: str) -> str | None:
    """Why a cd_model_sigma block is not usable, or None. Each value must be
    a finite, positive number of MHz: null used to be dropped silently, and
    zero, negative or infinite values reached the engine (or crashed a
    multistart worker) instead of stopping the config."""
    if not isinstance(block, dict):
        return f"'{where}.cd_model_sigma' must be a mapping of constant name to MHz."
    from backend.spectral.centrifugal_distortion import CD_NAMES
    for k, v in block.items():
        if str(k) not in CD_NAMES:
            return (f"'{where}.cd_model_sigma.{k}' names no distortion constant; use "
                    f"{', '.join(CD_NAMES)} (case matters).")
        try:
            fv = float(v) if not isinstance(v, bool) and v is not None else float("nan")
        except (TypeError, ValueError):
            fv = float("nan")
        if not np.isfinite(fv) or fv <= 0.0:
            return (f"'{where}.cd_model_sigma.{k}' is {v!r}; it must be a finite, positive "
                    f"number of MHz (the model's error on that constant), or be left out.")
    return None


def bob_zero_centred_setting(value) -> bool:
    """Whether ``rovibrational_corrections.use_builtin_bob`` asks for the
    zero-centred built-in BOB placeholders (T-230): the word zero_centred, in
    any case, with ``_``, ``-`` or a space, spelled centred or centered.
    true, false and other non-text values keep their truth value as before.
    Any other word raises ConfigError: YAML reads ``"false"`` or a misspelled
    zero_centred as text, and text used to count as true, so the shifted
    placeholders ran without a word."""
    if not isinstance(value, str):
        return False
    word = re.sub(r"[\s_-]+", "_", value.strip().lower()).replace("centered", "centred")
    if word == "zero_centred":
        return True
    raise ConfigError(
        "'rovibrational_corrections.use_builtin_bob' must be true, false or "
        f"zero_centred, not the text {value!r} (unquoted true/false in YAML)."
    )


def validate_config(cfg: dict[str, Any]) -> None:
    """Validate supported legacy and generalized config shapes with clear errors."""
    if not isinstance(cfg, dict):
        raise ConfigError("Config must be a mapping/object.")
    schema_v = str(cfg.get("schema_version", CONFIG_SCHEMA_VERSION)).strip()
    if schema_v != CONFIG_SCHEMA_VERSION:
        raise ConfigError(
            f"'schema_version' must be '{CONFIG_SCHEMA_VERSION}' for this build (got '{schema_v}')."
        )

    has_elements = "elements" in cfg
    has_molecule = "molecule" in cfg
    if has_elements and has_molecule:
        raise ConfigError("Set either 'elements' for a generalized run or 'molecule' for legacy mode, not both.")
    if not has_elements and not has_molecule:
        raise ConfigError("Config must set either 'elements' or 'molecule'.")

    preset = cfg.get("preset")
    if preset is not None and str(preset).strip().upper() not in VALID_PRESETS:
        raise ConfigError(f"'preset' must be one of {', '.join(sorted(VALID_PRESETS))}.")

    output = _expect_mapping(cfg, "output")
    for key in ("root", "run_dir", "cache_dir"):
        value = output.get(key)
        if value is None:
            continue
        # A number, a boolean or a list used to pass and name a folder by its
        # str(): YAML reads `root: 2024_01` as the integer 202401.
        if not isinstance(value, (str, os.PathLike)):
            raise ConfigError(
                f"'output.{key}' must be a folder path written as text, not "
                f"{type(value).__name__} {value!r} (in YAML, put it in quotes).")
        if not str(value).strip():
            raise ConfigError(f"'output.{key}' cannot be blank.")
        # The run expands ~ in each (Path.expanduser), which raises for a
        # ~user that does not exist: named here instead of as a traceback.
        try:
            Path(str(value)).expanduser()
        except RuntimeError as exc:
            raise ConfigError(f"'output.{key}' starts with ~, but that home directory cannot be "
                              f"found ({value!r}: {exc})") from exc

    if has_molecule:
        molecule = str(cfg.get("molecule", "")).strip()
        if not molecule:
            raise ConfigError("'molecule' cannot be blank.")
        return

    elements = _as_list(cfg.get("elements"), "elements")
    if not elements:
        raise ConfigError("'elements' must contain at least one atom.")
    for i, elem in enumerate(elements):
        if not isinstance(elem, str) or not _ELEMENT_RE.match(elem.strip()):
            raise ConfigError(f"'elements[{i}]' must be an element symbol like C, H, O, or Cl.")
    n_atoms = len(elements)

    geometry = _expect_mapping(cfg, "geometry")
    if geometry.get("smiles"):
        pass
    else:
        method = str(geometry.get("method", "bonds")).strip().lower()
        if method not in VALID_GEOMETRY_METHODS:
            raise ConfigError("'geometry.method' must be one of bonds, pubchem, or coords.")
        if method == "bonds":
            bonds = _as_list(geometry.get("bonds"), "geometry.bonds")
            if not bonds:
                raise ConfigError("'geometry.bonds' must contain at least one [i, j] pair.")
            for b_i, pair in enumerate(bonds):
                if not isinstance(pair, list) or len(pair) != 2:
                    raise ConfigError(f"'geometry.bonds[{b_i}]' must be a two-item list.")
                for atom_i in pair:
                    if not isinstance(atom_i, int) or atom_i < 0 or atom_i >= n_atoms:
                        raise ConfigError(
                            f"'geometry.bonds[{b_i}]' contains atom index {atom_i!r}, "
                            f"but valid indices are 0..{n_atoms - 1}."
                        )
            if "bond_lengths" in geometry and geometry["bond_lengths"] is not None:
                _check_numeric_list(geometry["bond_lengths"], "geometry.bond_lengths", len(bonds), positive=True)
        elif method == "pubchem":
            if not str(geometry.get("identifier", "")).strip():
                raise ConfigError("'geometry.identifier' is required when geometry.method is pubchem.")
        elif method == "coords":
            rows = _as_list(geometry.get("coords_angstrom"), "geometry.coords_angstrom")
            if len(rows) != n_atoms:
                raise ConfigError(f"'geometry.coords_angstrom' must have {n_atoms} coordinate rows.")
            for row_i, row in enumerate(rows):
                _check_numeric_list(row, f"geometry.coords_angstrom[{row_i}]", 3)

    isotopologues = _as_list(cfg.get("isotopologues"), "isotopologues")
    if not isotopologues:
        raise ConfigError("'isotopologues' must contain at least one entry.")
    seen_iso_names: set[str] = set()
    for iso_i, iso in enumerate(isotopologues):
        if not isinstance(iso, dict):
            raise ConfigError(f"'isotopologues[{iso_i}]' must be a mapping/object.")
        prefix = f"isotopologues[{iso_i}]"
        iso_name = str(iso.get("name", "")).strip()
        if not iso_name:
            raise ConfigError(f"'{prefix}.name' is required and cannot be blank.")
        if iso_name in seen_iso_names:
            raise ConfigError(f"Duplicate isotopologue name '{iso_name}' in '{prefix}.name'.")
        seen_iso_names.add(iso_name)
        _check_numeric_list(iso.get("masses"), f"{prefix}.masses", n_atoms, positive=True)
        comps = iso.get("components", ["A", "B", "C"])
        comps = _as_list(comps, f"{prefix}.components")
        if not comps:
            raise ConfigError(f"'{prefix}.components' must contain at least one component.")
        norm_comps: list[str] = []
        for comp in comps:
            c = str(comp).strip().upper()
            if c not in COMPONENT_LABELS:
                raise ConfigError(f"'{prefix}.components' values must be A, B, or C.")
            norm_comps.append(c)
        if len(set(norm_comps)) != len(norm_comps):
            raise ConfigError(f"'{prefix}.components' contains duplicate entries; each of A/B/C can appear once.")
        n_comp = len(comps)
        if "obs_b0_mhz" not in iso:
            raise ConfigError(f"'{prefix}.obs_b0_mhz' is required (one value per listed component).")
        if "alpha_mhz" not in iso:
            raise ConfigError(f"'{prefix}.alpha_mhz' is required (one value per listed component).")
        if "sigma_mhz" not in iso:
            raise ConfigError(f"'{prefix}.sigma_mhz' is required (one value per listed component).")
        _check_numeric_list(iso.get("obs_b0_mhz"), f"{prefix}.obs_b0_mhz", n_comp)
        _check_numeric_list(iso.get("alpha_mhz"), f"{prefix}.alpha_mhz", n_comp)
        _check_numeric_list(iso.get("sigma_mhz"), f"{prefix}.sigma_mhz", n_comp, positive=True)
        if iso.get("cd_model_sigma") is not None:
            why = cd_model_sigma_problem(iso.get("cd_model_sigma"), f"{prefix} ({iso_name})")
            if why:
                raise ConfigError(why)
        red = iso.get("cd_reduction")
        if red is not None and str(red).strip().upper() not in ("A", "S", "AUTO", "LINEAR"):
            raise ConfigError(f"'{prefix} ({iso_name}).cd_reduction' is {red!r}; it names the "
                              f"Watson reduction the observed distortion constants are quoted "
                              f"in, 'A' or 'S' (or 'auto': chosen from the observed A, B, C; "
                              f"or 'linear' for a linear molecule, whose D is given as DJ).")

    if "spectral_model" in cfg and cfg.get("spectral_model") is not None:
        try:
            normalize_spectral_model(str(cfg.get("spectral_model")))
        except ValueError as exc:
            raise ConfigError(str(exc)) from exc

    quantum = _expect_mapping(cfg, "quantum")
    backend = str(quantum.get("backend", "orca")).strip().lower()
    allowed = valid_backends()
    if backend not in allowed:
        raise ConfigError(
            f"'quantum.backend' must be one of {', '.join(sorted(allowed))}."
        )

    # Opt-in (T-181): the cubic's displaced Hessians this many at a time in
    # separate processes; only a backend with run_hessians uses it.
    workers = quantum.get("hessian_workers")
    if workers is not None:
        problem = _number_problem(workers, "quantum.hessian_workers", integer=True)
        if problem is None and int(float(workers)) < 1:
            problem = f"'quantum.hessian_workers' must be at least 1 (got {workers!r})."
        if problem is not None:
            raise ConfigError(problem)

    _check_inertial_defects(cfg)
    _validate_run_controls(cfg, elements)
    _validate_rovibrational_corrections_block(cfg)
    _validate_conformer_mixture_block(cfg, n_atoms=n_atoms)
    _validate_torsion_block(cfg)
    _validate_internal_priors_block(cfg, n_atoms=n_atoms)
    # Last, once every block it reads has been checked: what quantize run's
    # translation refuses about the bond-offset tilt, refused here too (it
    # used to pass validate and stop the run after its run directory was made).
    _tilt = bond_offsets_check(cfg)
    if _tilt["refusal"]:
        raise ConfigError(f"{_tilt['refusal']}.")


def bond_offsets_check(cfg: dict[str, Any]) -> dict[str, Any]:
    """Whether quantize run's bond-offset tilt can apply to a config, read as
    the run reads it (B3(c), D-471).

    One function for both callers: translate_config raises ValueError with
    ``refusal`` and prints ``level`` and ``why_not``; validate_config raises
    ConfigError with ``refusal``, so a config quantize validate accepts is not
    refused by the run's tilt checks. Every value is read exactly as
    translate_config reads it (defaults and ``bool()`` included).

    Expects ``bond_offsets`` and ``bond_targets`` to be valid (validate_config
    checks them first). Returns a dict: ``setting`` ("auto", "on", "off"),
    ``targets`` ("offsets", "mp2"), ``level`` (the (method, basis) the tilt
    is looked up at), ``why_not`` (why the tilt cannot apply, or None) and
    ``refusal`` (the run's error message when the config asks for the tilt
    anyway, or None).
    """
    from backend.spectral.bond_offset_tilt import (
        offsets_for_level,
        reference_backend_problem,
        resolve_setting,
        resolve_targets,
    )
    from backend.spectral.prior_widths import level_for_backend

    qsec = cfg.get("quantum") or {}
    backend = str(qsec.get("backend", "orca")).strip().lower()
    spectral_only = backend == "none"
    method = str(qsec.get("method", "wB97X-D4")).strip()
    basis = str(qsec.get("basis", "def2-TZVPP")).strip()
    rc = cfg.get("rovibrational_corrections") or {}
    harmonic_from_hessian = bool(rc.get("harmonic_from_hessian", False))
    separate_level = rc.get("correction_method") or rc.get("correction_basis")
    at_theory_minimum = bool(rc.get("corrections_at_theory_minimum", True))
    setting = resolve_setting(cfg.get("bond_offsets"))
    targets = resolve_targets(cfg.get("bond_targets"))
    # The run passes the optimizer's psi4 pair, which the translation never
    # sets, so a psi4 fit looks the tilt up at ('', ''): no table.
    level = level_for_backend(backend, method, basis, None, None)
    has_table = offsets_for_level(*level)[0] is not None
    # The tilt starts from the theory minimum and its Hessian that the held
    # vibrational corrections compute (no extra quantum work), so it applies
    # only where those are built at the fit level's own minimum.
    why_not = None
    if spectral_only:
        why_not = "spectral-only fit (no quantum surface to tilt)"
    elif not has_table and targets == "offsets":
        why_not = f"no bond-class offsets for {level[0]}/{level[1]}"
    elif not harmonic_from_hessian:
        why_not = ("they start from the held corrections' theory minimum: set "
                   "rovibrational_corrections.harmonic_from_hessian: true")
    elif separate_level:
        why_not = "the corrections are at a separate level (correction_method/correction_basis)"
    elif not at_theory_minimum:
        why_not = "rovibrational_corrections.corrections_at_theory_minimum is false"
    refusal = None
    if targets != "offsets" and setting == "off":
        refusal = (f"bond_targets: {targets} tilts the quantum surface, so it cannot run "
                   "with bond_offsets: false")
    elif setting == "on" and why_not:
        refusal = f"bond_offsets: true, but they cannot apply: {why_not}"
    elif targets != "offsets":
        refusal = (f"bond_targets: {targets}, but the tilt cannot apply: {why_not}" if why_not
                   else reference_backend_problem(backend))
    return {"setting": setting, "targets": targets, "level": level,
            "why_not": why_not, "refusal": refusal}


def _number_problem(value: Any, path: str, *, integer: bool = False) -> str | None:
    """Why a config value is not a number (an integer, when asked), or None."""
    if isinstance(value, bool):
        return f"'{path}' must be {'an integer' if integer else 'numeric'}, not true/false."
    if integer:
        if isinstance(value, int) or (isinstance(value, float) and value.is_integer()):
            return None
        if isinstance(value, str):          # the builder's int() reads "17"
            try:
                int(value.strip())
                return None
            except ValueError:
                pass
        return f"'{path}' must be an integer (got {value!r})."
    try:
        v = float(value)
    except (TypeError, ValueError):
        return f"'{path}' must be numeric (got {value!r})."
    if not np.isfinite(v):
        return f"'{path}' must be finite (got {value!r})."
    return None


def seed_value(value: Any, path: str = "rng_seed") -> int:
    """The non-negative integer a seed value stands for.

    One reading for the validator, the builder and the CLI, which used to
    differ: 7.0 seeded the fit's starts with 7 but the CLI's draws with 42
    (labelled as the config's), 1e16 passed the number check and then raised
    a traceback in the sign check, and null passed validation and then
    failed in the builder's int(). Null is refused by name, as it was before
    the sign check: leave the key out for the default, 42.
    """
    why = _number_problem(value, path, integer=True)
    if why:
        raise ConfigError(why + (" Leave it out for the default, 42." if value is None else ""))
    seed = int(value.strip()) if isinstance(value, str) else int(value)
    if seed < 0:
        raise ConfigError(f"'{path}' must be >= 0 (got {value!r}).")
    return seed


def _validate_run_controls(cfg: dict[str, Any], elements: list[Any]) -> None:
    """The fields the fit reads with int()/float() or looks up in a table,
    so that a bad value is named here instead of surfacing from the builder
    as Python's own message ("could not convert string to float: 'x'",
    "'Xx' is not in list")."""
    from backend.quantum import _ELEMENTS  # covalent radii: H to Rn

    known = set(_ELEMENTS[1:])
    for i, elem in enumerate(elements):
        if str(elem).strip() not in known:
            raise ConfigError(
                f"'elements[{i}]' is '{elem}', which is not an element this engine has "
                f"data for (H to Rn)."
            )
    if "rng_seed" in cfg:
        seed_value(cfg["rng_seed"])
    mode = cfg.get("coordinate_mode")
    if mode is not None and str(mode).strip().lower() not in {"internal", "cartesian"}:
        raise ConfigError(f"'coordinate_mode' must be internal or cartesian (got {mode!r}).")
    if "bond_offsets" in cfg:
        from backend.spectral.bond_offset_tilt import resolve_setting

        try:
            resolve_setting(cfg["bond_offsets"])
        except ValueError as exc:
            raise ConfigError(f"'bond_offsets' must be auto, true or false (got {cfg['bond_offsets']!r}).") from exc
    if "prior_surface" in cfg:
        from backend.spectral.harmonic_prior import resolve_surface

        try:
            resolve_surface(cfg["prior_surface"])
        except ValueError as exc:
            raise ConfigError(f"'prior_surface' must be real or harmonic (got {cfg['prior_surface']!r}).") from exc
    if "bond_targets" in cfg:
        from backend.spectral.bond_offset_tilt import resolve_setting, resolve_targets

        try:
            _targets = resolve_targets(cfg["bond_targets"])
        except ValueError as exc:
            raise ConfigError(f"'bond_targets' must be offsets or mp2 (got {cfg['bond_targets']!r}).") from exc
        try:
            _offsets_off = resolve_setting(cfg.get("bond_offsets")) == "off"
        except ValueError:
            _offsets_off = False      # reported above
        if _targets != "offsets" and _offsets_off:
            raise ConfigError(f"'bond_targets: {_targets}' tilts the quantum surface, so it cannot run with "
                              "'bond_offsets: false'.")
        if _targets != "offsets":
            from backend.spectral.bond_offset_tilt import reference_backend_problem

            _qsec = cfg.get("quantum") if isinstance(cfg.get("quantum"), dict) else {}
            _why = reference_backend_problem(_qsec.get("backend", "orca"))
            if _why:
                raise ConfigError(f"{_why}.")
    if cfg.get("symmetry") not in (None, ""):
        from backend.symmetry import _GROUP_OPS, _normalize_pg

        sym = str(cfg.get("symmetry")).strip()
        if sym.lower() != "auto" and _normalize_pg(sym) not in _GROUP_OPS:
            raise ConfigError(
                f"'symmetry' must be auto, null (none imposed) or a point group "
                f"({', '.join(_GROUP_OPS)}); got {sym!r}."
            )
    ic = cfg.get("internal_coordinates")
    if ic is not None:
        if not isinstance(ic, dict):
            raise ConfigError("'internal_coordinates' must be a mapping/object.")
        _dih = ic.get("use_dihedrals")
        if _dih is not None and not (isinstance(_dih, bool)
                                     or (isinstance(_dih, str) and _dih.strip().lower() == "auto")):
            raise ConfigError(
                f"'internal_coordinates.use_dihedrals' must be true, false or auto (got {_dih!r}).")
        if ic.get("cartesian_fallback") is not None and not isinstance(ic.get("cartesian_fallback"), bool):
            raise ConfigError("'internal_coordinates.cartesian_fallback' must be true or false "
                              f"(got {ic.get('cartesian_fallback')!r}).")
        for key, integer in (("damping", False), ("microiterations", True)):
            if ic.get(key) is not None:
                why = _number_problem(ic.get(key), f"internal_coordinates.{key}", integer=integer)
                if why:
                    raise ConfigError(why)
    rc = cfg.get("rovibrational_corrections")
    if isinstance(rc, dict):
        # The first four are read as float(block.get(key, default)), so a
        # stated null is float(None); rovib_recalc_every falls back to its
        # default on null.
        for key, integer, nullable in (("harmonic_sigma_fraction", False, False),
                                       ("cd_sigma_fraction", False, False),
                                       ("cd_weight", False, False), ("lam_freq_cm", False, False),
                                       ("rovib_recalc_every", True, True)):
            if key not in rc or (rc.get(key) is None and nullable):
                continue
            why = _number_problem(rc.get(key), f"rovibrational_corrections.{key}",
                                  integer=integer)
            if why:
                raise ConfigError(why)
        # A separate level for the Hessian-built corrections: it acts only on
        # those corrections, and is evaluated at its own minimum, which needs a
        # backend that optimises (the constructor would refuse both later).
        level = {k: rc.get(k) for k in ("correction_method", "correction_basis")
                 if rc.get(k) is not None}
        for key, value in level.items():
            if not isinstance(value, str) or not value.strip():
                raise ConfigError(f"'rovibrational_corrections.{key}' must be a method or "
                                  f"basis name (got {value!r}).")
        if level:
            if not rc.get("harmonic_from_hessian"):
                raise ConfigError(
                    "'rovibrational_corrections.correction_method/correction_basis' set the "
                    "level of the Hessian-built corrections, but harmonic_from_hessian is "
                    "off, so there are none for them to change: set harmonic_from_hessian: "
                    "true, or drop them.")
            backend = str((cfg.get("quantum") or {}).get("backend", "orca")).strip().lower()
            if backend != "pyscf_hf":
                raise ConfigError(
                    f"'rovibrational_corrections.correction_method/correction_basis' need a "
                    f"backend that optimises the correction level's own minimum (pyscf_hf); "
                    f"'quantum.backend' is {backend!r}.")
    # The flat legacy spellings the builder still falls back to.
    for key, integer in (("rovib_recalc_every", True), ("correction_sigma_vib_fraction", False),
                         ("correction_sigma_elec_fraction", False)):
        if cfg.get(key) is not None:
            why = _number_problem(cfg.get(key), key, integer=integer)
            if why:
                raise ConfigError(why)
    _validate_optimizer_block(cfg)
    _validate_model_error(cfg)
    for i, iso in enumerate(cfg.get("isotopologues") or []):
        if not isinstance(iso, dict):
            continue
        label = str(iso.get("name") or f"isotopologues[{i}]")
        for key in ("cd_observed", "centrifugal_distortion", "cd_sigma"):
            block = iso.get(key)
            if not block:                   # absent, null, {} or []: the builder skips it
                continue
            if not isinstance(block, dict):
                raise ConfigError(f"'{key}' of {label} must be a mapping of constant -> MHz.")
            for k, v in block.items():
                if v is None:
                    continue
                why = _number_problem(v, f"{key}.{k}")
                if why:
                    raise ConfigError(f"{why[:-1]} in {label}.")


#: optimizer: overrides the builder passes to MolecularOptimizer as given,
#: by the type the constructor reads them as (a null keeps the default for
#: the two that take one).
_OPTIMIZER_FLOATS = ("trust_radius", "lambda_damp", "sv_threshold",
                     "alpha_quantum", "spectral_delta", "orca_update_thresh", "conv_freq",
                     "conv_step_range", "conv_step_null", "conv_grad_null",
                     "quantum_weight_beta", "quantum_weight_min", "quantum_weight_max")
# null is the constructor's own default for these: null_trust_radius half the
# trust radius, quantum_prior_sigma_ang the legacy weight, sv_min_abs 1/sigma_x.
_OPTIMIZER_NULLABLE_FLOATS = ("null_trust_radius", "quantum_prior_sigma_ang", "sv_min_abs")
_OPTIMIZER_INTS = ("max_iter", "hess_recalc_every", "hess_recalc_min", "hess_recalc_max")
# match_prior_bond_widths: the calibrated quantum prior's RMS bond width is
# sigma_x (default true, D-170); false restores 1 / (1/2 lambda_bar sigma_x^2).
# exact_curvature_where_flagged: false reproduces the Gauss-Newton fit and
# report (D-145); absent, the constructor's default (true) applies.
# symmetric_subspace_step: solve the joint step inside the imposed point
# group's symmetric directions instead of solving over all and symmetrising
# (default false, D-480; joint objective only).
_OPTIMIZER_BOOLS = ("adaptive_hess_schedule", "dynamic_quantum_weight",
                    "match_prior_bond_widths", "exact_curvature_where_flagged",
                    "symmetric_subspace_step")
#: Every key an optimizer: block may carry -- the builder passes exactly these
#: to MolecularOptimizer (run_generic.build_run_inputs).
_OPTIMIZER_KEYS = (_OPTIMIZER_FLOATS + _OPTIMIZER_NULLABLE_FLOATS + _OPTIMIZER_INTS
                   + _OPTIMIZER_BOOLS + ("objective_mode",))


def _validate_model_error(cfg: dict[str, Any]) -> None:
    """model_error: {auto, isotopologue_correlation, correlated_weighting,
    correlated_floor} and
    the per-isotopologue sigma_systematic_mhz / sigma_includes_systematic."""
    me = cfg.get("model_error")
    if me is not None:
        if not isinstance(me, dict):
            raise ConfigError("'model_error' must be a mapping/object.")
        unknown = sorted(set(me) - {"auto", "isotopologue_correlation", "correlated_weighting",
                                    "correlated_floor"})
        if unknown:
            raise ConfigError(f"'model_error' has unknown key(s) {unknown}; it takes auto, "
                              f"isotopologue_correlation, correlated_weighting and "
                              f"correlated_floor.")
        floor = me.get("correlated_floor")
        if floor is not None and floor not in ("measurement", "total", "spread"):
            raise ConfigError(f"'model_error.correlated_floor' must be \"measurement\", "
                              f"\"total\" or \"spread\" (got {floor!r}).")
        for flag in ("auto", "correlated_weighting"):
            if me.get(flag) is not None and not isinstance(me[flag], bool):
                raise ConfigError(f"'model_error.{flag}' must be true or false (got {me[flag]!r}).")
        rho = me.get("isotopologue_correlation")
        if rho is not None:
            why = _number_problem(rho, "model_error.isotopologue_correlation")
            if why:
                raise ConfigError(why)
            if not 0.0 <= float(rho) <= 1.0:
                raise ConfigError(f"'model_error.isotopologue_correlation' must lie in "
                                  f"[0, 1] (got {rho!r}).")
    # Only an explicit auto: true counts here, though the estimate is on by
    # default (D-165): the flag says sigma_mhz already holds the model error,
    # and the flat estimate can exceed it (8358 MHz against a 0.2 MHz sigma_mhz
    # on water), so how much it holds has to be stated (T-81 review).
    auto = isinstance(me, dict) and me.get("auto") is True
    for i, iso in enumerate(cfg.get("isotopologues") or []):
        if not isinstance(iso, dict):
            continue
        label = str(iso.get("name") or f"isotopologues[{i}]")
        sys_sig = iso.get("sigma_systematic_mhz")
        if sys_sig is not None:
            if not isinstance(sys_sig, list):
                raise ConfigError(f"'sigma_systematic_mhz' of {label} must be a list, one "
                                  f"per component.")
            n_obs = len(iso.get("obs_b0_mhz") or [])
            if len(sys_sig) != n_obs:
                raise ConfigError(f"'sigma_systematic_mhz' of {label} has {len(sys_sig)} "
                                  f"values for {n_obs} components.")
            for k, v in enumerate(sys_sig):
                why = _number_problem(v, f"sigma_systematic_mhz[{k}]")
                if why:
                    raise ConfigError(f"{why[:-1]} in {label}.")
                if float(v) < 0.0:
                    raise ConfigError(f"'sigma_systematic_mhz[{k}]' of {label} must be >= 0.")
        inc = iso.get("sigma_includes_systematic")
        if inc is not None and not isinstance(inc, bool):
            raise ConfigError(f"'sigma_includes_systematic' of {label} must be true or false.")
        # The flag says how much of sigma_mhz is model error only through
        # sigma_systematic_mhz (or the engine's estimate); alone it did
        # nothing, and the report then said the widths carry no model error
        # though sigma_mhz holds it.
        if inc and sys_sig is None and not auto:
            raise ConfigError(
                f"'sigma_includes_systematic' of {label} says sigma_mhz already holds the "
                f"model error, but nothing says how much of it: give sigma_systematic_mhz "
                f"(the model-error part, taken out of sigma_mhz and propagated as shared "
                f"across isotopologues), or model_error: {{auto: true}} to use the engine's "
                f"estimate for it, or drop the flag.")


def _validate_optimizer_block(cfg: dict[str, Any]) -> None:
    """The optimizer: block reaches MolecularOptimizer unconverted, so a bad
    value failed in its constructor -- inside the multistart, as a
    traceback ("could not convert string to float: 'x'"), and an unknown
    objective_mode ran silently as joint."""
    opt = cfg.get("optimizer")
    if opt is None:
        return
    if not isinstance(opt, dict):
        raise ConfigError("'optimizer' must be a mapping/object.")
    # Any other key was dropped without a word: conv_step: 1e-9 ran at 1e-7,
    # and a typo (max_iters) or a constructor argument no config sets
    # (robust_loss) passed and did nothing.
    unknown = sorted(str(k) for k in opt if k not in _OPTIMIZER_KEYS)
    if unknown:
        raise ConfigError(
            f"'optimizer' has key(s) {unknown} that a config cannot set; it takes "
            f"{', '.join(sorted(_OPTIMIZER_KEYS))}.")
    for key in _OPTIMIZER_FLOATS + _OPTIMIZER_NULLABLE_FLOATS:
        if key not in opt or (opt[key] is None and key in _OPTIMIZER_NULLABLE_FLOATS):
            continue
        why = _number_problem(opt[key], f"optimizer.{key}")
        if why:
            raise ConfigError(why)
        if key in ("trust_radius", "null_trust_radius") and float(opt[key]) <= 0.0:
            raise ConfigError(f"'optimizer.{key}' must be > 0 (got {opt[key]!r}).")
    for key in _OPTIMIZER_INTS:
        if key in opt:
            why = _number_problem(opt[key], f"optimizer.{key}", integer=True)
            if why:
                raise ConfigError(why)
            if int(float(str(opt[key]).strip())) < 1:
                raise ConfigError(f"'optimizer.{key}' must be >= 1 (got {opt[key]!r}).")
    for key in _OPTIMIZER_BOOLS:
        if key in opt and not isinstance(opt[key], bool):
            raise ConfigError(f"'optimizer.{key}' must be true or false (got {opt[key]!r}).")
    if "objective_mode" in opt:
        mode = str(opt["objective_mode"]).strip().lower()
        if mode not in ("joint", "split"):
            raise ConfigError(
                f"'optimizer.objective_mode' must be joint or split (got {opt['objective_mode']!r}).")
        if mode == "split" and opt.get("symmetric_subspace_step") is True:
            raise ConfigError("'optimizer.symmetric_subspace_step' applies to the joint objective "
                              "only; it cannot be used with objective_mode: split.")


_VALID_ROVIB_MODES = {
    "hybrid_auto", "user_only", "orca_only",
    "manual_alpha", "manual_delta", "none",
    "strict_user", "strict_backend",
}


def _validate_internal_priors_block(cfg: dict[str, Any], n_atoms: int) -> None:
    ip = cfg.get("internal_priors")
    if ip is None:
        return
    if not isinstance(ip, dict):
        raise ConfigError("'internal_priors' must be a mapping/object.")

    mode = str(ip.get("mode", "soft")).strip().lower()
    valid_modes = {"off", "soft", "adaptive", "hard_freeze"}
    if mode not in valid_modes:
        raise ConfigError(f"'internal_priors.mode' must be one of {sorted(valid_modes)}.")

    fsf = ip.get("freeze_sigma_floor")
    if fsf is not None:
        try:
            fv = float(fsf)
        except (TypeError, ValueError) as exc:
            raise ConfigError("'internal_priors.freeze_sigma_floor' must be numeric.") from exc
        if fv <= 0.0:
            raise ConfigError("'internal_priors.freeze_sigma_floor' must be positive.")

    ad = ip.get("adaptive")
    if ad is not None:
        if not isinstance(ad, dict):
            raise ConfigError("'internal_priors.adaptive' must be a mapping/object.")
        for key in ("identifiability_gamma", "min_sigma_scale", "max_sigma_scale"):
            if key in ad and ad[key] is not None:
                try:
                    fv = float(ad[key])
                except (TypeError, ValueError) as exc:
                    raise ConfigError(f"'internal_priors.adaptive.{key}' must be numeric.") from exc
                if fv < 0.0:
                    raise ConfigError(f"'internal_priors.adaptive.{key}' must be >= 0.")
        if "min_sigma_scale" in ad and "max_sigma_scale" in ad:
            if float(ad["max_sigma_scale"]) < float(ad["min_sigma_scale"]):
                raise ConfigError(
                    "'internal_priors.adaptive.max_sigma_scale' must be >= min_sigma_scale."
                )

    priors = ip.get("user_priors", [])
    if priors is None:
        return
    if not isinstance(priors, list):
        raise ConfigError("'internal_priors.user_priors' must be a list.")
    for i, p in enumerate(priors):
        path = f"internal_priors.user_priors[{i}]"
        if not isinstance(p, dict):
            raise ConfigError(f"'{path}' must be a mapping/object.")
        kind = str(p.get("type", p.get("kind", ""))).strip().lower()
        if kind not in {"bond", "angle", "dihedral"}:
            raise ConfigError(f"'{path}.type' must be bond, angle, or dihedral.")
        atoms = p.get("atoms")
        if not isinstance(atoms, list):
            raise ConfigError(f"'{path}.atoms' must be a list of atom indices.")
        need = 2 if kind == "bond" else 3 if kind == "angle" else 4
        if len(atoms) != need:
            raise ConfigError(f"'{path}.atoms' must contain {need} indices for type '{kind}'.")
        for a in atoms:
            if not isinstance(a, int):
                raise ConfigError(f"'{path}.atoms' indices must be integers.")
            # Accept either 0-based or 1-based user indices.
            if a < 0 or a > n_atoms:
                raise ConfigError(f"'{path}.atoms' index {a} is out of range.")
        for req_key in ("target", "sigma"):
            if req_key not in p:
                raise ConfigError(f"'{path}.{req_key}' is required.")
            try:
                fv = float(p[req_key])
            except (TypeError, ValueError) as exc:
                raise ConfigError(f"'{path}.{req_key}' must be numeric.") from exc
            if req_key == "sigma" and fv <= 0.0:
                raise ConfigError(f"'{path}.sigma' must be positive.")
        units = p.get("units")
        if units is not None and str(units).strip().lower() not in {
            "angstrom", "a", "å", "radian", "rad", "degree", "degrees", "deg"
        }:
            raise ConfigError(f"'{path}.units' must be angstrom, radian, or degree variants.")


#: Allowed miss (amu*A^2) between an isotopologue's observed inertial defect
#: and the one its structure gives, plus _INERTIAL_DEFECT_REL of the latter.
#:
#: The defect I_c - I_a - I_b equals -2 P_c, where P_c = sum(m c^2) is the
#: out-of-plane second moment: zero for a rigid planar molecule, positive --
#: so the defect is large and negative -- for any non-planar one (fluoroethane
#: -6.3 to -7.7). Zero-point motion adds a little: a planar molecule's
#: observed defect sits slightly positive, about +0.05 for water and +0.1 for
#: ozone or formyl fluoride, and a floppy out-of-plane mode can push it to
#: order 1. So a defect well above +1 fits no structure at all, and one far
#: from the structure's own fits none near the given geometry. Measured on
#: the benchmark's 37 fully assigned isotopologues: observed minus reference
#: structure -0.070 to +0.113; against its start geometries at most 0.26
#: (7.5%, chlorofluoromethane). The shipped fluorobenzene constants miss by
#: +5.6.
_INERTIAL_DEFECT_WARN = 1.0
_INERTIAL_DEFECT_REL = 0.1
_INERTIA_TO_MHZ = 505379.0084353526


def _left_out_note(best: dict[str, Any]) -> str | None:
    """The report's line for modes the selected start's corrections leave
    out (backend.spectral.harmonic_alpha.modes_left_out_note), or None."""
    from backend.spectral.harmonic_alpha import modes_left_out_note
    note = modes_left_out_note(best.get("correction_modes_left_out"))
    return None if note is None else note[0].upper() + note[1:]


def _outside_group_note(best: dict[str, Any]) -> str | None:
    """The report's line for a selected answer outside the point group its
    fit was held to (backend.multistart.outside_group_record, B14), or None."""
    rec = best.get("outside_group")
    if not rec:
        return None
    from backend.multistart import outside_group_note
    note = outside_group_note(rec)
    return note[0].upper() + note[1:]


def _near_tie_note(best: dict[str, Any]) -> str | None:
    """The report's line for multistart starts near-tied with the selected one
    but far from it (backend.multistart.near_tied_starts), or None."""
    near = best.get("multistart_near_ties") or []
    if not near:
        return None
    from backend.multistart import near_tie_note
    return near_tie_note(near)


def inertial_defect_mhz(a_mhz: float, b_mhz: float, c_mhz: float) -> float:
    """I_c - I_a - I_b in amu*A^2 from rotational constants in MHz."""
    moments = [_INERTIA_TO_MHZ / float(v) for v in (a_mhz, b_mhz, c_mhz)]
    return moments[2] - moments[0] - moments[1]


def structure_inertial_defect(coords_ang, masses) -> float:
    """I_c - I_a - I_b in amu*A^2 of a rigid structure, from its principal
    moments about the centre of mass."""
    x = np.asarray(coords_ang, dtype=float)
    m = np.asarray(masses, dtype=float)
    r = x - (m[:, None] * x).sum(axis=0) / m.sum()
    inertia = np.einsum("i,ij,ik->jk", m, r, r)
    inertia = np.trace(inertia) * np.eye(3) - inertia
    i_a, i_b, i_c = np.sort(np.linalg.eigvalsh(inertia))
    return float(i_c - i_a - i_b)


#: Rotations of a config's coordinates, and nudged copies of them, that
#: ``quantize validate`` places a stated point group on (T-227). Fixed and
#: seeded, so a verdict repeats.
STATED_GROUP_ROTATIONS = 12
STATED_GROUP_NUDGES = 12
#: The run's nudge of its later starts: every coordinate N(0, 0.03 A)
#: (multistart.symmetrize_starts).
STATED_GROUP_NUDGE_ANG = 0.03


def _rotations(n: int, seed: int = 0) -> list[np.ndarray]:
    """n proper rotation matrices, uniformly random from a fixed seed."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        q, r = np.linalg.qr(rng.normal(size=(3, 3)))
        q = q * np.sign(np.diag(r))
        if np.linalg.det(q) < 0:
            q[:, 0] = -q[:, 0]
        out.append(q)
    return out


def _nudges(n: int, shape: tuple[int, ...], seed: int = 1) -> list[np.ndarray]:
    """n displacements as the run nudges its later starts, from a fixed seed."""
    rng = np.random.default_rng(seed)
    return [rng.normal(0.0, STATED_GROUP_NUDGE_ANG, size=shape) for _ in range(n)]


def _ang(value: float) -> str:
    """A distance for a warning: three figures, in exponent form below
    1 mA so that a value just over the 1e-4 A tolerance does not print as it."""
    return f"{value:.3g}" if value >= 1e-3 else f"{value:.2e}"


def stated_group_check(cfg: dict[str, Any]) -> tuple[str | None, list[str]]:
    """Place a stated point group on the config's own coordinates, as
    ``quantize run`` will, before any quantum work (T-227).

    Returns ``(error, warnings)``. ``error`` is the StatedGroupPlacementError
    message when the group cannot be placed at the given coordinates: the run
    stops there (T-224). ``warnings`` name, as ``[config-warning]`` lines:

    - coordinates more than OUTSIDE_GROUP_TOL_ANG from the nearest structure
      the placed group allows. Start 1 is fitted as given, not projected onto
      a stated group (D-277), and a fit from a start outside its group can end
      there (B14; the run flags it, T-222). When a rotation of the same
      coordinates is placed with them on the group, they are in it and the
      placement put the group in a wrong frame, and the warning says that
      instead;
    - rotations of the coordinates in which the group is refused, or placed
      in a frame the coordinates sit off. The placement follows the spread of
      the coordinates, which leaves a direction free for a group smaller than
      a symmetric or spherical top's own (D-459: every BALANCED CH4 run with a
      stated group failed);
    - copies nudged as the run nudges its later starts (N(0, 0.03 A) per
      coordinate) and projected onto the group placed on the coordinates, in
      which the group is refused or misplaced. A run fits a nudged start from
      that projection when its correction probe finds start 1 leads to a
      minimum in its group (multistart _shared_start_symmetry) or when the
      group cannot be placed on the start as built
      (_place_stated_group_on_nudged_starts, T-228), and places the group on
      it afresh, so such a start can fail or be held to a misplaced group.
      Refusals as built are not counted: the run projects those starts
      (staggered ethane stated C3v: every nudged copy refused as built, every
      projection placed, and the run completes).

    Only generalized configs with ``geometry.method: coords`` (and no SMILES)
    are checked, read as the run reads them (symbols, method and SMILES
    stripped): SMILES, bonds and PubChem geometries are built at run time
    (PubChem over the network). ``symmetry: auto`` (or none) is never refused
    (T-223) and is not checked. Only the refusal at the given coordinates
    builds the run's full message; the copies count refusals only (each
    message runs detect_symmetry). Nothing here changes a run:
    ``validate_config`` does not call it.
    """
    sym = cfg.get("symmetry")
    if sym in (None, "") or str(sym).strip().lower() in ("", "auto") or "elements" not in cfg:
        return None, []
    geometry = cfg.get("geometry") if isinstance(cfg.get("geometry"), dict) else {}
    if (str(geometry.get("smiles", "") or "").strip()
            or str(geometry.get("method", "bonds")).strip().lower() != "coords"):
        return None, []
    import contextlib
    import io

    from backend.multistart import OUTSIDE_GROUP_TOL_ANG as tol
    from backend.symmetry import StatedGroupPlacementError, _normalize_pg, create_symmetry

    elements = [str(e).strip() for e in cfg["elements"]]
    x = np.asarray(geometry.get("coords_angstrom"), dtype=float)
    label = str(sym).strip()
    pg = _normalize_pg(label)

    def place(coords, explain=False):
        with contextlib.redirect_stdout(io.StringIO()):
            g = create_symmetry(label, elements, coords, explain=explain)
        off = float(np.max(np.linalg.norm(np.asarray(g.symmetrize(coords)) - coords, axis=1)))
        return g, off

    try:
        group, off = place(x, explain=True)
    except StatedGroupPlacementError as exc:
        return str(exc), []
    except Exception as exc:  # pylint: disable=broad-except -- a check must not crash validate
        return None, [f"[config-warning] The stated point group {pg} could not be checked on "
                      f"the coordinates ({type(exc).__name__}: {exc})."]

    def tally(copies):
        """(refused, misplaced, worst off of a misplaced copy, on the group)."""
        refused = misplaced = on = 0
        worst = 0.0
        for c in copies:
            try:
                _, off_c = place(c)
            except StatedGroupPlacementError:
                refused += 1
                continue
            except Exception:  # pylint: disable=broad-except
                continue
            on += off_c <= tol
            if off_c > 2.0 * off + tol:
                misplaced += 1
                worst = max(worst, off_c)
        return refused, misplaced, worst, on

    def what(refused, misplaced, worst):
        parts = []
        if refused:
            parts.append(f"refused in {refused}")
        if misplaced:
            parts.append(f"placed in a frame the copy sits up to {_ang(worst)} A off in {misplaced}")
        return " and ".join(parts)

    centred = x - x.mean(axis=0)
    r_ref, r_mis, r_worst, r_on = tally(centred @ rot.T for rot in _rotations(STATED_GROUP_ROTATIONS))
    nudges = _nudges(STATED_GROUP_NUDGES, x.shape)
    p_ref, p_mis, p_worst, _ = tally(np.asarray(group.symmetrize(x + d)) for d in nudges)

    warnings: list[str] = []
    if off > tol and r_on:
        warnings.append(
            f"[config-warning] {pg} was placed on the given coordinates in a frame they sit "
            f"{_ang(off)} A off, although they are in {pg} (in {r_on} of "
            f"{STATED_GROUP_ROTATIONS} rotations of them it was placed with them on it): the "
            f"placement put the group in a wrong frame, and start 1, fitted as given, then "
            f"starts outside the group its fit is held to. `symmetry: auto` keeps the frame "
            f"detection finds.")
    elif off > tol:
        warnings.append(
            f"[config-warning] The coordinates sit {_ang(off)} A from the nearest structure the "
            f"stated {pg} allows in the frame the placement found: either they are not in {pg}, "
            f"or the placement put {pg} in a wrong frame. Start 1 is fitted as given, not "
            f"projected onto {pg}, and a fit from a start outside its group can end there (the "
            f"run says so if it does). Use `symmetry: auto`, or give coordinates in {pg}.")
    if r_ref or r_mis:
        warnings.append(
            f"[config-warning] {pg} was placed on the given coordinates, but of "
            f"{STATED_GROUP_ROTATIONS} rotations of them it was {what(r_ref, r_mis, r_worst)}. "
            f"The placement follows the spread of the coordinates, which leaves a direction "
            f"free here, and each multistart start is placed afresh, so a later start can be "
            f"held to a misplaced {pg}, or fail where {pg} cannot be placed on it nor on its "
            f"projection onto start 1's {pg}. `symmetry: auto` keeps the frame detection finds.")
    if p_ref or p_mis:
        warnings.append(
            f"[config-warning] Of {STATED_GROUP_NUDGES} copies of the coordinates nudged as the "
            f"run nudges its later starts ({STATED_GROUP_NUDGE_ANG} A per coordinate) and "
            f"projected onto the {pg} placed on the coordinates, it was "
            f"{what(p_ref, p_mis, p_worst)}. A run with more than one start (the BALANCED and "
            f"STRICT presets) fits a nudged start from such a projection when its correction "
            f"probe finds start 1 leads to a minimum in {pg}, or when {pg} cannot be placed on "
            f"the start as built, and places {pg} on it afresh, so a later start can fail or be "
            f"held to a misplaced {pg}. `symmetry: auto` keeps the frame detection finds.")
    return None, warnings


def _check_inertial_defects(cfg: dict[str, Any]) -> None:
    """Warn when supplied constants cannot come from the structure given.

    This is nearly free and catches transcription errors before a run burns
    hours converging on impossible data. With coordinates in the config
    (geometry.method coords) each isotopologue's defect is compared with the
    one that geometry gives for its masses; otherwise only a defect no
    structure can give (above +1) is flagged. Constants labelled out of the
    order A >= B >= C -- what a swapped label looks like -- get their own
    warning. It only warns: the check needs all three of A, B and C, and a
    very floppy molecule can legitimately sit near the threshold.
    """
    geometry = cfg.get("geometry") if isinstance(cfg.get("geometry"), dict) else {}
    coords = None
    if (not geometry.get("smiles")
            and str(geometry.get("method", "bonds")).strip().lower() == "coords"):
        coords = geometry.get("coords_angstrom")
    unordered: list[str] = []
    suspect: list[str] = []
    for i, iso in enumerate(_as_list(cfg.get("isotopologues"), "isotopologues"), start=1):
        if not isinstance(iso, dict):
            continue
        name = iso.get("name", f"iso_{i}")
        comps = [str(c).strip().upper() for c in (iso.get("components") or [])]
        obs = iso.get("obs_b0_mhz")
        if sorted(comps) != ["A", "B", "C"] or not isinstance(obs, list) or len(obs) != 3:
            continue
        try:
            values = {c: float(v) for c, v in zip(comps, obs)}
            if not values["A"] >= values["B"] >= values["C"]:
                unordered.append(f"{name}: A {values['A']:.4f}, B {values['B']:.4f}, "
                                 f"C {values['C']:.4f} MHz")
                continue
            defect = inertial_defect_mhz(values["A"], values["B"], values["C"])
        except (TypeError, ValueError, ZeroDivisionError):
            continue
        expected = None
        masses = iso.get("masses")
        if (coords is not None and isinstance(masses, list)
                and len(masses) == len(coords)):
            try:
                expected = structure_inertial_defect(coords, masses)
            except (TypeError, ValueError, np.linalg.LinAlgError):
                expected = None
        if expected is None:
            if defect > _INERTIAL_DEFECT_WARN:
                suspect.append(f"{name}: {defect:+.3f}")
        elif abs(defect - expected) > _INERTIAL_DEFECT_WARN + _INERTIAL_DEFECT_REL * abs(expected):
            suspect.append(f"{name}: {defect:+.3f} (its geometry gives {expected:+.3f})")

    if unordered:
        print(
            "[config-warning] Rotational constants are not in the order A >= B >= C for:\n"
            + "".join(f"  - {s}\n" for s in unordered)
            + "[config-warning] Check the component labels before trusting a fit to them."
        )
    if suspect:
        print(
            "[config-warning] Inertial defect I_c - I_a - I_b is implausible for:\n"
            + "".join(f"  - {s} amu*A^2\n" for s in suspect)
            + "[config-warning] A planar molecule gives a small positive value (about +0.05\n"
            "[config-warning] to +0.4), a non-planar one the -2 P_c of its structure; none\n"
            "[config-warning] gives a large positive one. Check the constants before\n"
            "[config-warning] trusting a fit to them."
        )


def _validate_rovibrational_corrections_block(cfg: dict[str, Any]) -> None:
    """Validate the optional rovibrational_corrections: block."""
    rc = cfg.get("rovibrational_corrections")
    if rc is None:
        return
    if not isinstance(rc, dict):
        raise ConfigError("'rovibrational_corrections' must be a mapping/object.")

    mode = rc.get("mode")
    if mode is not None and str(mode).strip().lower() not in _VALID_ROVIB_MODES:
        raise ConfigError(
            f"'rovibrational_corrections.mode' must be one of "
            f"{sorted(_VALID_ROVIB_MODES)}, got '{mode}'."
        )

    correction_table = rc.get("correction_table")
    if correction_table is not None:
        p = Path(str(correction_table)).expanduser()
        if not p.is_file():
            raise ConfigError(
                f"'rovibrational_corrections.correction_table' not found: {p}"
            )
        suf = p.suffix.lower()
        if suf not in (".csv", ".yaml", ".yml"):
            raise ConfigError(
                "'rovibrational_corrections.correction_table' must be a .csv, .yaml, or .yml file."
            )

    for frac_key in ("sigma_vib_fraction", "sigma_elec_fraction"):
        v = rc.get(frac_key)
        if v is not None:
            try:
                fv = float(v)
            except (TypeError, ValueError) as exc:
                raise ConfigError(
                    f"'rovibrational_corrections.{frac_key}' must be numeric."
                ) from exc
            if fv < 0.0:
                raise ConfigError(
                    f"'rovibrational_corrections.{frac_key}' must be >= 0."
                )

    elec = rc.get("electronic_correction")
    if elec is not None and not isinstance(elec, bool):
        raise ConfigError(
            "'rovibrational_corrections.electronic_correction' must be true or false."
        )

    bob_zero_centred_setting(rc.get("use_builtin_bob", True))   # raises on an unknown word (T-230)

    bob = rc.get("bob_params")
    if bob is not None and not isinstance(bob, dict):
        raise ConfigError(
            "'rovibrational_corrections.bob_params' must be a mapping of element → component → u-value."
        )

    g_tensor = rc.get("g_tensor")
    if g_tensor is not None:
        if not isinstance(g_tensor, dict):
            raise ConfigError(
                "'rovibrational_corrections.g_tensor' must be a mapping of "
                "component (A/B/C) → g-value."
            )
        for comp, val in g_tensor.items():
            comp_u = str(comp).strip().upper()
            if comp_u not in {"A", "B", "C"}:
                raise ConfigError(
                    f"'rovibrational_corrections.g_tensor' key '{comp}' must be A, B, or C."
                )
            try:
                float(val)
            except (TypeError, ValueError) as exc:
                raise ConfigError(
                    f"'rovibrational_corrections.g_tensor.{comp_u}' must be numeric."
                ) from exc

    for flag_key in ("harmonic_from_hessian", "anharmonic_from_hessian",
                     "harmonic_cd_from_hessian", "fit_cd_constants",
                     "corrections_at_theory_minimum"):
        v = rc.get(flag_key)
        if v is not None and not isinstance(v, bool):
            raise ConfigError(
                f"'rovibrational_corrections.{flag_key}' must be true or false."
            )

    if "cubic_symmetry" in rc:
        raise ConfigError(
            "'rovibrational_corrections.cubic_symmetry' was removed: optimised "
            "minima are symmetric only to about 1e-5 A, so it skipped no Hessian, "
            "and making them exactly symmetric moved results past the code's "
            "noise (D-379). Delete the key."
        )

    if rc.get("anharmonic_from_hessian") and not rc.get("harmonic_from_hessian"):
        raise ConfigError(
            "'rovibrational_corrections.anharmonic_from_hessian' requires "
            "'harmonic_from_hessian: true' — the anharmonic term is added to the "
            "Hessian-derived alpha, which is only computed in that mode."
        )

    # The cubic term's sampling route. Anything else used to validate and run
    # the Cartesian route silently ("normal-mode", "nm", null), while an
    # absent key runs normal_mode (D-191).
    cubic = rc.get("cubic_scheme")
    if cubic is not None and str(cubic).strip().lower() not in ("normal_mode", "cartesian"):
        raise ConfigError(
            "'rovibrational_corrections.cubic_scheme' must be 'normal_mode' (the default) or "
            f"'cartesian'; got {cubic!r}."
        )

    policy = rc.get("nonconvergent_policy")
    if policy is not None:
        valid_policies = {"warn", "inflate", "drop"}
        if str(policy).strip().lower() not in valid_policies:
            raise ConfigError(
                f"'rovibrational_corrections.nonconvergent_policy' must be one of "
                f"{sorted(valid_policies)}, got '{policy}'."
            )

    step = rc.get("anharmonic_fd_delta_ang")
    if step is not None:
        try:
            sv = float(step)
        except (TypeError, ValueError) as exc:
            raise ConfigError(
                "'rovibrational_corrections.anharmonic_fd_delta_ang' must be numeric."
            ) from exc
        if not 1e-4 <= sv <= 0.1:
            raise ConfigError(
                "'rovibrational_corrections.anharmonic_fd_delta_ang' must be between "
                "1e-4 and 0.1 Angstrom; smaller amplifies Hessian noise, larger "
                "loses the third-derivative signal to truncation error."
            )


_VALID_TORSION_SYMMETRY_MODES = {"c3", "3fold", "threefold", "c2", "2fold", "twofold", "none", "off", "null", ""}
_VALID_SCAN_ANGLE_UNITS = {"degrees", "deg", "degree", "radians", "rad", "radian"}
_VALID_SCAN_ENERGY_UNITS = {"cm-1", "cm_1", "hartree", "ha", "kcal/mol", "kcal", "kj/mol", "kj"}


def _validate_conformer_mixture_block(cfg: dict[str, Any], n_atoms: int) -> None:
    """Validate both explicit-conformer blocks.

    ``conformer_mixture`` (fixed/Boltzmann mixture) and ``conformers`` (the
    generation workflow) are parsed by the same ``_explicit_conformer_defs``
    reader, so both accept a ``conformers:`` list of ``coords_angstrom`` /
    ``offset_angstrom`` entries and both need the same shape checks.
    """
    for key in ("conformer_mixture", "conformers"):
        _validate_conformer_block(cfg.get(key), key, n_atoms)


def _validate_conformer_block(cm: Any, key: str, n_atoms: int) -> None:
    if cm is None:
        return
    if not isinstance(cm, dict):
        raise ConfigError(f"'{key}' must be a mapping/object.")
    if "enabled" in cm and not isinstance(cm["enabled"], bool):
        raise ConfigError(f"'{key}.enabled' must be true or false.")
    mode = str(cm.get("weight_mode", "fixed")).strip().lower()
    if mode not in {"fixed", "boltzmann"}:
        raise ConfigError(f"'{key}.weight_mode' must be fixed or boltzmann.")
    if "temperature_k" in cm:
        try:
            t = float(cm["temperature_k"])
        except (TypeError, ValueError) as exc:
            raise ConfigError(f"'{key}.temperature_k' must be numeric.") from exc
        if t <= 0.0:
            raise ConfigError(f"'{key}.temperature_k' must be > 0.")
    conformers = cm.get("conformers")
    if conformers is None:
        return
    if not isinstance(conformers, list):
        raise ConfigError(f"'{key}.conformers' must be a list.")
    for i, c in enumerate(conformers):
        p = f"{key}.conformers[{i}]"
        if not isinstance(c, dict):
            raise ConfigError(f"'{p}' must be a mapping/object.")
        if "weight" in c and c["weight"] is not None:
            try:
                w = float(c["weight"])
            except (TypeError, ValueError) as exc:
                raise ConfigError(f"'{p}.weight' must be numeric.") from exc
            if w < 0.0:
                raise ConfigError(f"'{p}.weight' must be >= 0.")
        for ekey in ("energy", "relative_energy_cm1", "relative_energy_kcal_mol"):
            if ekey in c and c[ekey] is not None:
                try:
                    float(c[ekey])
                except (TypeError, ValueError) as exc:
                    raise ConfigError(f"'{p}.{ekey}' must be numeric.") from exc
        if "coords_angstrom" in c and c["coords_angstrom"] is not None:
            rows = _as_list(c["coords_angstrom"], f"{p}.coords_angstrom")
            if len(rows) != n_atoms:
                raise ConfigError(f"'{p}.coords_angstrom' must have {n_atoms} rows.")
            for j, row in enumerate(rows):
                _check_numeric_list(row, f"{p}.coords_angstrom[{j}]", 3)
        if "offset_angstrom" in c and c["offset_angstrom"] is not None:
            rows = _as_list(c["offset_angstrom"], f"{p}.offset_angstrom")
            if len(rows) != n_atoms:
                raise ConfigError(f"'{p}.offset_angstrom' must have {n_atoms} rows.")
            for j, row in enumerate(rows):
                _check_numeric_list(row, f"{p}.offset_angstrom[{j}]", 3)


def _validate_torsion_block(cfg: dict[str, Any]) -> None:
    """Validate the optional torsion_hamiltonian: block (Phase 0+1+2 fields)."""
    t = cfg.get("torsion_hamiltonian")
    if t is None:
        return
    if not isinstance(t, dict):
        raise ConfigError("'torsion_hamiltonian' must be a mapping/object.")

    # --- enabled ---
    enabled_raw = t.get("enabled")
    if enabled_raw is not None and not isinstance(enabled_raw, bool):
        raise ConfigError("'torsion_hamiltonian.enabled' must be true or false.")
    enabled = bool(enabled_raw) if enabled_raw is not None else False

    # --- units ---
    if "units" in t and str(t["units"]).strip().lower() != "cm-1":
        raise ConfigError("'torsion_hamiltonian.units' must be 'cm-1'.")

    # --- F required if enabled ---
    if enabled and "F" not in t:
        raise ConfigError("'torsion_hamiltonian.F' is required when enabled is true.")

    # --- scalar numeric fields ---
    for fkey in ("F", "rho", "F4", "F6", "c_mk", "c_k2"):
        v = t.get(fkey)
        if v is not None:
            try:
                float(v)
            except (TypeError, ValueError) as exc:
                raise ConfigError(f"'torsion_hamiltonian.{fkey}' must be numeric.") from exc

    # --- positive integer fields ---
    for ikey in ("n_basis", "n_levels"):
        v = t.get(ikey)
        if v is not None:
            try:
                iv = int(v)
            except (TypeError, ValueError) as exc:
                raise ConfigError(f"'torsion_hamiltonian.{ikey}' must be an integer.") from exc
            if iv < 1:
                raise ConfigError(f"'torsion_hamiltonian.{ikey}' must be >= 1.")

    # --- J_values, K_values ---
    for jkkey in ("J_values", "K_values"):
        v = t.get(jkkey)
        if v is not None:
            if not isinstance(v, list):
                raise ConfigError(f"'torsion_hamiltonian.{jkkey}' must be a list.")
            for i, jkv in enumerate(v):
                try:
                    iv = int(jkv)
                except (TypeError, ValueError) as exc:
                    raise ConfigError(f"'torsion_hamiltonian.{jkkey}[{i}]' must be an integer.") from exc
                if iv < 0:
                    raise ConfigError(f"'torsion_hamiltonian.{jkkey}[{i}]' must be >= 0.")

    # --- symmetry_mode ---
    sym = t.get("symmetry_mode")
    if sym is not None and str(sym).strip().lower() not in _VALID_TORSION_SYMMETRY_MODES:
        raise ConfigError(
            f"'torsion_hamiltonian.symmetry_mode' must be one of "
            f"{sorted(_VALID_TORSION_SYMMETRY_MODES)} or null."
        )

    # --- boolean flags ---
    for bool_key in ("label_levels", "export_symmetry_blocks", "use_in_selection"):
        v = t.get(bool_key)
        if v is not None and not isinstance(v, bool):
            raise ConfigError(f"'torsion_hamiltonian.{bool_key}' must be true or false.")

    # --- selection_weight ---
    sw = t.get("selection_weight")
    if sw is not None:
        try:
            sw_f = float(sw)
        except (TypeError, ValueError) as exc:
            raise ConfigError("'torsion_hamiltonian.selection_weight' must be numeric.") from exc
        if sw_f <= 0.0:
            raise ConfigError("'torsion_hamiltonian.selection_weight' must be positive.")

    # --- potential block ---
    pot = t.get("potential")
    if pot is not None:
        if not isinstance(pot, dict):
            raise ConfigError("'torsion_hamiltonian.potential' must be a mapping/object.")
        if "v0" in pot:
            try:
                float(pot["v0"])
            except (TypeError, ValueError) as exc:
                raise ConfigError("'torsion_hamiltonian.potential.v0' must be numeric.") from exc
        for vc_key in ("vcos", "vsin"):
            vc = pot.get(vc_key)
            if vc is not None:
                if not isinstance(vc, dict):
                    raise ConfigError(f"'torsion_hamiltonian.potential.{vc_key}' must be a mapping.")
                for k, v in vc.items():
                    try:
                        ki = int(k)
                    except (TypeError, ValueError) as exc:
                        raise ConfigError(
                            f"'torsion_hamiltonian.potential.{vc_key}' keys must be integers, got {k!r}."
                        ) from exc
                    if ki <= 0:
                        raise ConfigError(
                            f"'torsion_hamiltonian.potential.{vc_key}' keys must be positive integers."
                        )
                    try:
                        float(v)
                    except (TypeError, ValueError) as exc:
                        raise ConfigError(
                            f"'torsion_hamiltonian.potential.{vc_key}[{k}]' must be numeric."
                        ) from exc

    # --- F_alpha block ---
    fa = t.get("F_alpha")
    if fa is not None:
        if not isinstance(fa, dict):
            raise ConfigError("'torsion_hamiltonian.F_alpha' must be a mapping/object.")
        if "f0" not in fa:
            raise ConfigError("'torsion_hamiltonian.F_alpha.f0' is required.")
        try:
            f0_val = float(fa["f0"])
        except (TypeError, ValueError) as exc:
            raise ConfigError("'torsion_hamiltonian.F_alpha.f0' must be numeric.") from exc
        if f0_val <= 0.0:
            raise ConfigError(
                "'torsion_hamiltonian.F_alpha.f0' must be positive (mean torsion constant)."
            )
        for fa_vc in ("fcos", "fsin"):
            vc = fa.get(fa_vc)
            if vc is not None:
                if not isinstance(vc, dict):
                    raise ConfigError(f"'torsion_hamiltonian.F_alpha.{fa_vc}' must be a mapping.")
                for k, v in vc.items():
                    try:
                        int(k)
                    except (TypeError, ValueError) as exc:
                        raise ConfigError(
                            f"'torsion_hamiltonian.F_alpha.{fa_vc}' keys must be integers."
                        ) from exc
                    try:
                        float(v)
                    except (TypeError, ValueError) as exc:
                        raise ConfigError(
                            f"'torsion_hamiltonian.F_alpha.{fa_vc}[{k}]' must be numeric."
                        ) from exc

    # --- targets list ---
    targets = t.get("targets")
    if targets is not None:
        if not isinstance(targets, list):
            raise ConfigError("'torsion_hamiltonian.targets' must be a list.")
        for ti, targ in enumerate(targets):
            if not isinstance(targ, dict):
                raise ConfigError(f"'torsion_hamiltonian.targets[{ti}]' must be a mapping/object.")
            for req_key in ("J", "K"):
                if req_key not in targ:
                    raise ConfigError(f"'torsion_hamiltonian.targets[{ti}].{req_key}' is required.")
                try:
                    iv = int(targ[req_key])
                except (TypeError, ValueError) as exc:
                    raise ConfigError(
                        f"'torsion_hamiltonian.targets[{ti}].{req_key}' must be an integer."
                    ) from exc
                if iv < 0:
                    raise ConfigError(
                        f"'torsion_hamiltonian.targets[{ti}].{req_key}' must be >= 0."
                    )
            if "level_index" not in targ:
                raise ConfigError(f"'torsion_hamiltonian.targets[{ti}].level_index' is required.")
            try:
                li = int(targ["level_index"])
            except (TypeError, ValueError) as exc:
                raise ConfigError(
                    f"'torsion_hamiltonian.targets[{ti}].level_index' must be an integer."
                ) from exc
            if li < 0:
                raise ConfigError(
                    f"'torsion_hamiltonian.targets[{ti}].level_index' must be >= 0."
                )
            if "energy_cm-1" not in targ:
                raise ConfigError(f"'torsion_hamiltonian.targets[{ti}].energy_cm-1' is required.")
            try:
                float(targ["energy_cm-1"])
            except (TypeError, ValueError) as exc:
                raise ConfigError(
                    f"'torsion_hamiltonian.targets[{ti}].energy_cm-1' must be numeric."
                ) from exc

    # --- transitions list ---
    transitions = t.get("transitions")
    if transitions is not None:
        if not isinstance(transitions, list):
            raise ConfigError("'torsion_hamiltonian.transitions' must be a list.")
        for ti, trans in enumerate(transitions):
            if not isinstance(trans, dict):
                raise ConfigError(
                    f"'torsion_hamiltonian.transitions[{ti}]' must be a mapping/object."
                )
            for req_key in ("J_lo", "K_lo", "level_lo", "J_hi", "K_hi", "level_hi"):
                if req_key not in trans:
                    raise ConfigError(
                        f"'torsion_hamiltonian.transitions[{ti}].{req_key}' is required."
                    )
                try:
                    float(trans[req_key])
                except (TypeError, ValueError) as exc:
                    raise ConfigError(
                        f"'torsion_hamiltonian.transitions[{ti}].{req_key}' must be numeric."
                    ) from exc
            # freq_cm-1 or freq_mhz required (Phase 4: allow MHz input)
            has_freq = "freq_cm-1" in trans or "freq_mhz" in trans
            if not has_freq:
                raise ConfigError(
                    f"'torsion_hamiltonian.transitions[{ti}]' must have 'freq_cm-1' or 'freq_mhz'."
                )
            for freq_key in ("freq_cm-1", "freq_mhz"):
                v = trans.get(freq_key)
                if v is not None:
                    try:
                        float(v)
                    except (TypeError, ValueError) as exc:
                        raise ConfigError(
                            f"'torsion_hamiltonian.transitions[{ti}].{freq_key}' must be numeric."
                        ) from exc
            # optional symmetry selection fields (Phase 4)
            for sym_key in ("symmetry_lo", "symmetry_hi"):
                v = trans.get(sym_key)
                if v is not None and not isinstance(v, str):
                    raise ConfigError(
                        f"'torsion_hamiltonian.transitions[{ti}].{sym_key}' must be a string (e.g. 'A', 'E')."
                    )
            # optional per-transition uncertainty
            sig = trans.get("sigma_cm-1")
            if sig is not None:
                try:
                    sv = float(sig)
                except (TypeError, ValueError) as exc:
                    raise ConfigError(
                        f"'torsion_hamiltonian.transitions[{ti}].sigma_cm-1' must be numeric."
                    ) from exc
                if sv <= 0.0:
                    raise ConfigError(
                        f"'torsion_hamiltonian.transitions[{ti}].sigma_cm-1' must be positive."
                    )

    # --- uncertainty block ---
    unc = t.get("uncertainty")
    if unc is not None:
        if not isinstance(unc, dict):
            raise ConfigError("'torsion_hamiltonian.uncertainty' must be a mapping/object.")
        if "enabled" in unc and not isinstance(unc["enabled"], bool):
            raise ConfigError("'torsion_hamiltonian.uncertainty.enabled' must be true or false.")
        if "include_completeness" in unc and not isinstance(unc["include_completeness"], bool):
            raise ConfigError(
                "'torsion_hamiltonian.uncertainty.include_completeness' must be true or false."
            )
        for fkey in ("damping", "rank_tol", "default_sigma_cm1"):
            v = unc.get(fkey)
            if v is not None:
                try:
                    fv = float(v)
                except (TypeError, ValueError) as exc:
                    raise ConfigError(
                        f"'torsion_hamiltonian.uncertainty.{fkey}' must be numeric."
                    ) from exc
                if fv <= 0.0:
                    raise ConfigError(
                        f"'torsion_hamiltonian.uncertainty.{fkey}' must be positive."
                    )

    # --- auto_assign block (Phase 5) ---
    aa = t.get("auto_assign")
    if aa is not None:
        if not isinstance(aa, dict):
            raise ConfigError("'torsion_hamiltonian.auto_assign' must be a mapping/object.")
        if "enabled" in aa and not isinstance(aa["enabled"], bool):
            raise ConfigError("'torsion_hamiltonian.auto_assign.enabled' must be true or false.")
        if "method" in aa and str(aa["method"]).strip().lower() not in {"global", "greedy", "auto"}:
            raise ConfigError("'torsion_hamiltonian.auto_assign.method' must be global, greedy, or auto.")
        v = aa.get("max_delta_cm1")
        if v is not None:
            try:
                fv = float(v)
            except (TypeError, ValueError) as exc:
                raise ConfigError(
                    "'torsion_hamiltonian.auto_assign.max_delta_cm1' must be numeric."
                ) from exc
            if fv <= 0.0:
                raise ConfigError(
                    "'torsion_hamiltonian.auto_assign.max_delta_cm1' must be positive."
                )
        v = aa.get("ambiguity_tol_cm1")
        if v is not None:
            try:
                fv = float(v)
            except (TypeError, ValueError) as exc:
                raise ConfigError(
                    "'torsion_hamiltonian.auto_assign.ambiguity_tol_cm1' must be numeric."
                ) from exc
            if fv < 0.0:
                raise ConfigError(
                    "'torsion_hamiltonian.auto_assign.ambiguity_tol_cm1' must be >= 0."
                )
        obs = aa.get("observed_cm1")
        if obs is not None:
            if not isinstance(obs, list):
                raise ConfigError(
                    "'torsion_hamiltonian.auto_assign.observed_cm1' must be a list of energies."
                )
            for i, v in enumerate(obs):
                try:
                    float(v)
                except (TypeError, ValueError) as exc:
                    raise ConfigError(
                        f"'torsion_hamiltonian.auto_assign.observed_cm1[{i}]' must be numeric."
                    ) from exc

    # --- fitting block (Phase 6) ---
    fit = t.get("fitting")
    if fit is not None:
        if not isinstance(fit, dict):
            raise ConfigError("'torsion_hamiltonian.fitting' must be a mapping/object.")
        if "enabled" in fit and not isinstance(fit["enabled"], bool):
            raise ConfigError("'torsion_hamiltonian.fitting.enabled' must be true or false.")
        for bkey in ("use_levels", "use_transitions"):
            v = fit.get(bkey)
            if v is not None and not isinstance(v, bool):
                raise ConfigError(f"'torsion_hamiltonian.fitting.{bkey}' must be true or false.")
        mi = fit.get("max_iter")
        if mi is not None:
            try:
                iv = int(mi)
            except (TypeError, ValueError) as exc:
                raise ConfigError(
                    "'torsion_hamiltonian.fitting.max_iter' must be an integer."
                ) from exc
            if iv < 1:
                raise ConfigError("'torsion_hamiltonian.fitting.max_iter' must be >= 1.")
        for fkey in ("xtol", "ftol", "damping"):
            v = fit.get(fkey)
            if v is not None:
                try:
                    fv = float(v)
                except (TypeError, ValueError) as exc:
                    raise ConfigError(
                        f"'torsion_hamiltonian.fitting.{fkey}' must be numeric."
                    ) from exc
                if fv <= 0.0:
                    raise ConfigError(
                        f"'torsion_hamiltonian.fitting.{fkey}' must be positive."
                    )
        params = fit.get("params")
        if params is not None:
            if not isinstance(params, list):
                raise ConfigError("'torsion_hamiltonian.fitting.params' must be a list of parameter names.")
            for i, pn in enumerate(params):
                if not isinstance(pn, str) or not str(pn).strip():
                    raise ConfigError(
                        f"'torsion_hamiltonian.fitting.params[{i}]' must be a non-empty string."
                    )
        for map_key in ("bounds", "priors"):
            if map_key in fit and fit[map_key] is not None and not isinstance(fit[map_key], dict):
                raise ConfigError(f"'torsion_hamiltonian.fitting.{map_key}' must be a mapping/object.")
        stages = fit.get("stages")
        if stages is not None:
            if not isinstance(stages, list):
                raise ConfigError("'torsion_hamiltonian.fitting.stages' must be a list.")
            for i, stage in enumerate(stages):
                if not isinstance(stage, dict):
                    raise ConfigError(f"'torsion_hamiltonian.fitting.stages[{i}]' must be a mapping/object.")

    # --- fitting cross-validation (Phase 6 troubleshooting) ---
    fit = t.get("fitting")
    if isinstance(fit, dict) and fit.get("enabled", False):
        has_targets = bool(t.get("targets"))
        has_transitions = bool(t.get("transitions"))
        if not has_targets and not has_transitions:
            raise ConfigError(
                "'torsion_hamiltonian.fitting.enabled' is true but neither 'targets' nor "
                "'transitions' are provided. Add observed levels or transition frequencies to fit against."
            )

    # --- potential sign-convention warning ---
    # Physics-level check: only meaningful when the torsion pipeline will run.
    pot = t.get("potential")
    if enabled and isinstance(pot, dict):
        vcos = pot.get("vcos") or {}
        if isinstance(vcos, dict):
            for k, v in vcos.items():
                try:
                    ki, vi = int(k), float(v)
                except (TypeError, ValueError):
                    continue
                # Only check the fundamental 3-fold term — higher harmonics (V6, V9…)
                # are overtone corrections whose sign is physically independent.
                if ki == 3 and vi > 0:
                    raise ConfigError(
                        f"'torsion_hamiltonian.potential.vcos[{k}]' = {vi:.4f} is positive. "
                        f"In this codebase the Fourier convention is V(a) = v0 + sum vcos_n*cos(n*a). "
                        f"A 3-fold barrier V3 maps to vcos3 = -V3/2 (negative). "
                        f"If your barrier is {vi:.1f} cm^-1, set v0={vi:.4f} and vcos3={-vi:.4f}."
                    )

    # --- n_basis adequacy check ---
    n_basis_v = t.get("n_basis")
    pot_check = t.get("potential")
    if n_basis_v is not None and isinstance(pot_check, dict):
        nb_ok = True
        try:
            nb = int(n_basis_v)
        except (TypeError, ValueError):
            nb_ok = False
        if nb_ok:
            vcos_c = pot_check.get("vcos") or {}
            vsin_c = pot_check.get("vsin") or {}
            coeff_vals = []
            max_harmonic = 0
            for src in (vcos_c, vsin_c):
                if not isinstance(src, dict):
                    continue
                for k, v in src.items():
                    try:
                        ki = int(k)
                        vi = abs(float(v))
                    except (TypeError, ValueError):
                        continue
                    coeff_vals.append(vi)
                    if ki > max_harmonic:
                        max_harmonic = ki
            max_barrier = max(coeff_vals, default=0.0)
            # n_basis must be >= highest harmonic order to represent V_n correctly
            if max_harmonic > 0 and nb < max_harmonic:
                raise ConfigError(
                    f"'torsion_hamiltonian.n_basis' = {nb} is smaller than the highest "
                    f"potential harmonic order {max_harmonic}. Set n_basis >= {max_harmonic} "
                    f"so that V_{max_harmonic} is correctly represented in the Fourier basis."
                )
            if nb < 8 and max_barrier > 150.0:
                raise ConfigError(
                    f"'torsion_hamiltonian.n_basis' = {nb} may be too small for a barrier "
                    f"of ~{max_barrier:.0f} cm^-1. Use n_basis >= 10 for moderate barriers "
                    f"(~200-500 cm^-1) and n_basis >= 15 for high barriers (> 500 cm^-1). "
                    f"Run 'quantize lam-diagnose --convergence' to check basis convergence."
                )

    # --- geometry_coupling block (Phase 7) ---
    gc = t.get("geometry_coupling")
    if gc is not None:
        if not isinstance(gc, dict):
            raise ConfigError("'torsion_hamiltonian.geometry_coupling' must be a mapping/object.")
        if "enabled" in gc and not isinstance(gc["enabled"], bool):
            raise ConfigError("'torsion_hamiltonian.geometry_coupling.enabled' must be true or false.")
        gc_enabled = bool(gc.get("enabled", False))
        if gc_enabled:
            if not gc.get("top_indices"):
                raise ConfigError(
                    "'torsion_hamiltonian.geometry_coupling.top_indices' is required when "
                    "geometry_coupling.enabled is true. "
                    "Specify the atom indices (0-based) of the rotating top (e.g. [2, 3, 4] for methyl H atoms)."
                )
            if not gc.get("axis_atom_indices"):
                raise ConfigError(
                    "'torsion_hamiltonian.geometry_coupling.axis_atom_indices' is required when "
                    "geometry_coupling.enabled is true. "
                    "Specify two atom indices (0-based) defining the rotation axis (e.g. [0, 1] for C-O)."
                )
        top = gc.get("top_indices")
        if top is not None:
            if not isinstance(top, list) or not top:
                raise ConfigError(
                    "'torsion_hamiltonian.geometry_coupling.top_indices' must be a non-empty list of integers."
                )
            for i, t_idx in enumerate(top):
                try:
                    int(t_idx)
                except (TypeError, ValueError) as exc:
                    raise ConfigError(
                        f"'torsion_hamiltonian.geometry_coupling.top_indices[{i}]' must be an integer."
                    ) from exc
        axis = gc.get("axis_atom_indices")
        if axis is not None:
            if not isinstance(axis, (list, tuple)) or len(axis) != 2:
                raise ConfigError(
                    "'torsion_hamiltonian.geometry_coupling.axis_atom_indices' must be a 2-element list of integers."
                )
            for i, a_idx in enumerate(axis):
                try:
                    int(a_idx)
                except (TypeError, ValueError) as exc:
                    raise ConfigError(
                        f"'torsion_hamiltonian.geometry_coupling.axis_atom_indices[{i}]' must be an integer."
                    ) from exc
        dx = gc.get("dx_ang")
        if dx is not None:
            try:
                dxv = float(dx)
            except (TypeError, ValueError) as exc:
                raise ConfigError(
                    "'torsion_hamiltonian.geometry_coupling.dx_ang' must be numeric."
                ) from exc
            if dxv <= 0.0:
                raise ConfigError("'torsion_hamiltonian.geometry_coupling.dx_ang' must be positive.")

    # --- scan block ---
    scan = t.get("scan")
    if scan is None:
        return
    if not isinstance(scan, dict):
        raise ConfigError("'torsion_hamiltonian.scan' must be a mapping/object.")

    au = scan.get("angle_unit")
    if au is not None and str(au).strip().lower() not in _VALID_SCAN_ANGLE_UNITS:
        raise ConfigError(
            "'torsion_hamiltonian.scan.angle_unit' must be 'degrees' or 'radians'."
        )
    eu = scan.get("energy_unit")
    if eu is not None and str(eu).strip().lower() not in _VALID_SCAN_ENERGY_UNITS:
        raise ConfigError(
            "'torsion_hamiltonian.scan.energy_unit' must be one of: cm-1, hartree, kcal/mol, kj/mol."
        )
    per = scan.get("periodic")
    if per is not None and not isinstance(per, bool):
        raise ConfigError("'torsion_hamiltonian.scan.periodic' must be true or false.")

    gps = scan.get("grid_points")
    csv_path = scan.get("csv_path") or scan.get("path")
    if csv_path is not None and not isinstance(csv_path, (str, Path)):
        raise ConfigError("'torsion_hamiltonian.scan.csv_path' must be a path string.")
    if gps is None:
        if not csv_path:
            raise ConfigError("'torsion_hamiltonian.scan.grid_points' must be a non-empty list.")
    elif not isinstance(gps, list):
        raise ConfigError("'torsion_hamiltonian.scan.grid_points' must be a list.")
    elif len(gps) == 0 and not csv_path:
        raise ConfigError("'torsion_hamiltonian.scan.grid_points' must be a non-empty list.")
    for i, gp in enumerate(gps or []):
        if not isinstance(gp, dict):
            raise ConfigError(f"'torsion_hamiltonian.scan.grid_points[{i}]' must be a mapping/object.")
        if "phi" not in gp:
            raise ConfigError(f"'torsion_hamiltonian.scan.grid_points[{i}].phi' is required.")
        try:
            float(gp["phi"])
        except (TypeError, ValueError) as exc:
            raise ConfigError(
                f"'torsion_hamiltonian.scan.grid_points[{i}].phi' must be numeric."
            ) from exc
        if "energy" in gp and gp["energy"] is not None:
            try:
                float(gp["energy"])
            except (TypeError, ValueError) as exc:
                raise ConfigError(
                    f"'torsion_hamiltonian.scan.grid_points[{i}].energy' must be numeric."
                ) from exc

    mode = str(scan.get("mode", "quantum")).strip().lower()
    if mode not in {"quantum", "boltzmann", "quantum_thermal", "thermal_quantum"}:
        raise ConfigError(
            "'torsion_hamiltonian.scan.mode' must be 'quantum', 'boltzmann', or 'quantum_thermal'."
        )
    has_grid_points = isinstance(gps, list) and len(gps) > 0
    if mode in {"quantum", "quantum_thermal", "thermal_quantum"} and has_grid_points:
        hr = scan.get("hindered_rotor_model")
        if hr is None or not isinstance(hr, dict):
            raise ConfigError(
                "'torsion_hamiltonian.scan.hindered_rotor_model' is required in quantum scan mode."
            )
        if hr.get("rotational_constant_F") is None:
            raise ConfigError(
                "'torsion_hamiltonian.scan.hindered_rotor_model.rotational_constant_F'"
                " is required in quantum mode."
            )

    # --- preprocess block (Phase 3) ---
    pp = scan.get("preprocess")
    if pp is not None:
        if not isinstance(pp, dict):
            raise ConfigError("'torsion_hamiltonian.scan.preprocess' must be a mapping/object.")
        for bkey in ("sort", "deduplicate", "extend_by_symmetry"):
            v = pp.get(bkey)
            if v is not None and not isinstance(v, bool):
                raise ConfigError(
                    f"'torsion_hamiltonian.scan.preprocess.{bkey}' must be true or false."
                )
        tol = pp.get("endpoint_tol_rad")
        if tol is not None:
            try:
                tv = float(tol)
            except (TypeError, ValueError) as exc:
                raise ConfigError(
                    "'torsion_hamiltonian.scan.preprocess.endpoint_tol_rad' must be numeric."
                ) from exc
            if tv <= 0.0:
                raise ConfigError(
                    "'torsion_hamiltonian.scan.preprocess.endpoint_tol_rad' must be positive."
                )

    # --- fit_potential block (Phase 2) ---
    fp = scan.get("fit_potential")
    if fp is None or fp is False:
        return
    if fp is True:
        return
    if not isinstance(fp, dict):
        raise ConfigError("'torsion_hamiltonian.scan.fit_potential' must be a mapping or bool.")
    if "enabled" in fp and not isinstance(fp["enabled"], bool):
        raise ConfigError("'torsion_hamiltonian.scan.fit_potential.enabled' must be true or false.")
    for ikey in ("n_harmonics", "symmetry_number"):
        v = fp.get(ikey)
        if v is not None:
            try:
                iv = int(v)
            except (TypeError, ValueError) as exc:
                raise ConfigError(
                    f"'torsion_hamiltonian.scan.fit_potential.{ikey}' must be an integer."
                ) from exc
            if iv < 1:
                raise ConfigError(
                    f"'torsion_hamiltonian.scan.fit_potential.{ikey}' must be >= 1."
                )
    for bkey in ("cosine_only", "zero_at_minimum"):
        v = fp.get(bkey)
        if v is not None and not isinstance(v, bool):
            raise ConfigError(
                f"'torsion_hamiltonian.scan.fit_potential.{bkey}' must be true or false."
            )


def safe_run_name(name: str | None) -> str:
    raw = str(name or "quantize_run").strip().lower()
    safe = _SAFE_NAME_RE.sub("_", raw).strip("._-")
    return safe or "quantize_run"


def prepare_run_directory(cfg: dict[str, Any], config_path: Path | None = None) -> Path:
    """Create and annotate an output run directory."""
    output = _expect_mapping(cfg, "output")
    explicit = output.get("run_dir")
    if explicit:
        run_dir = Path(str(explicit)).expanduser()
    else:
        root = Path(str(output.get("root", "runs"))).expanduser()
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = root / f"{stamp}_{safe_run_name(cfg.get('name') or cfg.get('molecule'))}"
        if run_dir.exists():
            base = run_dir
            for i in range(2, 1000):
                candidate = base.with_name(f"{base.name}_{i:03d}")
                if not candidate.exists():
                    run_dir = candidate
                    break
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "plots").mkdir(exist_ok=True)
    (run_dir / "exports").mkdir(exist_ok=True)
    if config_path is not None and config_path.is_file():
        copied = run_dir / f"input{config_path.suffix.lower()}"
        shutil.copy2(config_path, copied)
    else:
        copied = None
    # Run metadata snapshot for reproducibility.
    cfg_blob = json.dumps(cfg, sort_keys=True, default=str)
    meta = {
        "schema_version": cfg.get("schema_version", CONFIG_SCHEMA_VERSION),
        "created_at": datetime.now(UTC).isoformat(),
        "name": cfg.get("name", cfg.get("molecule", "quantize_run")),
        "preset": cfg.get("preset"),
        "coordinate_mode": cfg.get("coordinate_mode"),
        "config_path": (str(config_path.resolve()) if config_path else None),
        "copied_config": (str(copied) if copied else None),
        "config_sha256": hashlib.sha256(cfg_blob.encode("utf-8")).hexdigest(),
    }
    (run_dir / "run_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    cfg["_run_dir"] = str(run_dir.resolve())
    return run_dir.resolve()


def write_final_geometry_csv(path: Path, elems: list[str], coords: np.ndarray) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["atom_index", "element", "x_angstrom", "y_angstrom", "z_angstrom"])
        for i, (elem, xyz) in enumerate(zip(elems, np.asarray(coords, dtype=float))):
            writer.writerow([i, elem, f"{xyz[0]:.10f}", f"{xyz[1]:.10f}", f"{xyz[2]:.10f}"])


def residual_rows(coords: np.ndarray, spectral_isotopologues: list[dict[str, Any]]) -> list[dict[str, Any]]:
    from backend.spectral.spectral import SpectralEngine

    engine = SpectralEngine(spectral_isotopologues)
    rows: list[dict[str, Any]] = []
    for iso in engine.isotopologues:
        calc_all = engine.rotational_constants(coords, iso["masses"])
        idx = np.asarray(iso["component_indices"], dtype=int)
        target = iso["obs_constants"] + 0.5 * iso["alpha_constants"]
        for j, comp in enumerate(idx):
            calc = float(calc_all[int(comp)])
            rows.append(
                {
                    "isotopologue": iso["name"],
                    "component": COMPONENT_LABELS[int(comp)],
                    "target_mhz": float(target[j]),
                    "calculated_mhz": calc,
                    "residual_mhz": float(target[j] - calc),
                    "sigma_mhz": float(iso["sigma_constants"][j]),
                    "kind": "rotational",
                }
            )
    return rows


def _row_kind(row: dict[str, Any]) -> str:
    """'rotational' or 'distortion'; rows from before the kind existed are
    rotational."""
    return str(row.get("kind") or "rotational")


def _distortion_rows_for_report(result: dict[str, Any]) -> list[dict[str, Any]]:
    """The fitted distortion rows: the posterior's own (with z and the
    reduction), or -- for a payload written without them -- the residual
    rows of that kind, so a rebuilt report does not drop them."""
    cd_rows = (result.get("uncertainty_meta") or {}).get("distortion_rows") or []
    if cd_rows:
        return list(cd_rows)
    out = []
    for r in result.get("residual_rows", []) or []:
        if _row_kind(r) != "distortion":
            continue
        sg = float(r.get("sigma_mhz", np.nan))
        res = float(r["residual_mhz"])
        out.append({"isotopologue": r["isotopologue"], "constant": r["component"],
                    "observed_mhz": float(r["target_mhz"]), "predicted_mhz": float(r["calculated_mhz"]),
                    "residual_mhz": res, "sigma_mhz": sg,
                    "z": res / sg if np.isfinite(sg) and sg > 0 else float("nan"),
                    "reduction": r.get("reduction", ""), "reduction_source": r.get("reduction_source", "")})
    return out


def write_residuals_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    # kind separates the rotational rows from the distortion rows (MHz both,
    # but constants of 10^5 against 10^1-10^3); without it a reader could
    # tell them apart only by the component's name.
    fields = ["isotopologue", "component", "kind", "target_mhz", "calculated_mhz",
              "residual_mhz", "sigma_mhz"]
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(dict(row, kind=_row_kind(row)))


def singular_values(coords: np.ndarray, spectral_isotopologues: list[dict[str, Any]]) -> np.ndarray:
    from backend.spectral.spectral import SpectralEngine

    engine = SpectralEngine(spectral_isotopologues)
    J, _ = engine.stacked_unweighted(coords)
    return np.linalg.svd(J, compute_uv=False)


def kraitchman_run_analysis(coords: np.ndarray, spectral_isotopologues: list[dict[str, Any]]) -> dict[str, Any] | None:
    """
    Kraitchman rs analysis for a completed run.

    Uses only isotopologues that observe all three components (A, B, C); the
    substitution coordinates are compared against the fitted geometry in its
    principal axis system.  Returns None when fewer than two full-ABC species
    are available.
    """
    from backend.kraitchman import compare_rs_to_geometry, kraitchman_analysis

    full_abc = []
    for iso in spectral_isotopologues:
        comp = sorted(int(c) for c in iso.get("component_indices", []))
        obs = np.asarray(iso.get("obs_constants", []), dtype=float)
        if comp == [0, 1, 2] and obs.size == 3 and np.all(obs > 0):
            full_abc.append({
                "name": iso.get("name"),
                "masses": np.asarray(iso["masses"], dtype=float),
                "obs_constants": obs,
            })
    if len(full_abc) < 2:
        return None
    out = kraitchman_analysis(full_abc)
    parent_masses = full_abc[0]["masses"]
    out["comparison"] = compare_rs_to_geometry(out["rows"], np.asarray(coords, dtype=float), parent_masses)
    return out


def write_kraitchman_csv(path: Path, kr: dict[str, Any]) -> None:
    """Write rs coordinates (+fit comparison) and inertial defects to one CSV."""
    fields = [
        "name", "atom_index", "delta_mass_amu",
        "abs_a_angstrom", "abs_b_angstrom", "abs_c_angstrom",
        "sigma_a_angstrom", "sigma_b_angstrom", "sigma_c_angstrom",
        "fit_abs_a_angstrom", "fit_abs_b_angstrom", "fit_abs_c_angstrom",
        "delta_a_angstrom", "delta_b_angstrom", "delta_c_angstrom",
        "imaginary_axes", "inertial_defect_amuA2",
    ]
    rows = list(kr.get("comparison") or kr.get("rows") or [])
    defects = {d["name"]: d["inertial_defect_amuA2"] for d in kr.get("defects", [])}
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            out = dict(row)
            out["inertial_defect_amuA2"] = defects.get(row.get("name"), "")
            writer.writerow(out)
        # Species without substitution rows (e.g. the parent) still get defects.
        named = {r.get("name") for r in rows}
        for name, defect in defects.items():
            if name not in named:
                writer.writerow({"name": name, "inertial_defect_amuA2": defect})


def generate_kraitchman_report_section(kr: dict[str, Any]) -> str:
    """Markdown section comparing Kraitchman rs coordinates with the fit."""
    lines = ["## Kraitchman Substitution Analysis (rs)", ""]
    comparison = kr.get("comparison") or []
    if comparison:
        lines.extend([
            "Substitution coordinates |a|, |b|, |c| from Kraitchman's equations vs the fitted geometry",
            "(parent principal axis system; sigma = Costain rule 0.0015/|z|):",
            "",
            "| species | atom | rs |a| | rs |b| | rs |c| | fit |a| | fit |b| | fit |c| | max dev (Å) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for row in comparison:
            max_dev = max(abs(row[f"delta_{ax}_angstrom"]) for ax in ("a", "b", "c"))
            lines.append(
                f"| {row['name']} | {row['atom_index']} | "
                f"{row['abs_a_angstrom']:.5f} | {row['abs_b_angstrom']:.5f} | {row['abs_c_angstrom']:.5f} | "
                f"{row['fit_abs_a_angstrom']:.5f} | {row['fit_abs_b_angstrom']:.5f} | {row['fit_abs_c_angstrom']:.5f} | "
                f"{max_dev:.5f} |"
            )
    defects = kr.get("defects") or []
    if defects:
        lines.extend([
            "",
            "Inertial defects (Δ = I_c − I_a − I_b; ≈ 0 for rigid planar molecules):",
            "",
            "| species | Δ (amu·Ų) |",
            "|---|---:|",
        ])
        for d in defects:
            lines.append(f"| {d['name']} | {d['inertial_defect_amuA2']:.5f} |")
    for w in kr.get("warnings", []):
        lines.append(f"- ⚠ {w}")
    return "\n".join(lines)


def write_uncertainty_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Per-coordinate value, standard error and 95% interval.

    The engine's own note on geometry_uncertainty says a structure quoted
    without an uncertainty cannot be used. These numbers were being printed to
    the terminal and then dropped, so a run directory carried the structure and
    not the uncertainty. Now they are exported next to it.
    """
    cols = ["name", "value", "value_unit", "std_err", "std_err_unit",
            "ci_lo", "ci_hi", "ci_unit", "chi2_scale",
            "prior_dominance", "prior_sensitivity"]
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for r in rows:
            w.writerow([r.get(c, "") for c in cols])


def generate_uncertainty_report_section(result: dict[str, Any]) -> str:
    """The uncertainty table, or an explicit statement that there is none.

    What the widths are a posterior OF is stated from the blocks the fit
    actually carried (result["uncertainty_meta"]), not from a fixed sentence:
    the old fixed text said the widths included the quantum prior while the
    computation behind them had none.
    """
    rows = result.get("uncertainty_rows")
    meta = result.get("uncertainty_meta") or {}
    lines = ["## Parameter Uncertainty", ""]
    if not rows:
        mode = str((result.get("cfg") or {}).get("coordinate_mode", "internal"))
        why = meta.get("error")
        lines.extend([
            f"No parameter uncertainty was computed (coordinate_mode = `{mode}`).",
            "",
            (f"The posterior could not be formed: {why}." if why else
             "The fit produced no posterior to report."),
            "A structure without an uncertainty cannot be used for anything that "
            "depends on its precision, so this is recorded as an absence rather "
            "than left out of the report.",
        ])
        return "\n".join(lines)

    lines.extend([
        "| coordinate | value | std err | 95% interval | support |",
        "|---|---:|---:|:---:|---|",
    ])
    for r in rows:
        unit = r.get("value_unit", "")
        prior = str(r.get("prior_dominance", "") or "")
        sens = str(r.get("prior_sensitivity", "") or "")
        both = prior if not sens else f"{prior}/{sens}"
        lines.append(
            f"| {r['name']} | {float(r['value']):.6f} {unit} "
            f"| {float(r['std_err']):.6f} "
            f"| {float(r['ci_lo']):.5f} to {float(r['ci_hi']):.5f} "
            f"| {both} |"
        )
    blocks = [str(b) for b in (meta.get("blocks") or [])]
    of = ", ".join(blocks) if blocks else "the fitted objective"
    has_prior = any(b not in {"spectral data", "systematic model error"} for b in blocks)
    lines.extend([
        "",
        f"- These are POSTERIOR widths of the objective the fit minimised: {of}."
        + (" A coordinate the spectrum cannot see therefore reports the prior's "
           "width rather than infinity; the `support` column says which is which."
           if has_prior else
           " No prior carries any direction, so a coordinate the spectrum cannot "
           "see is reported as unidentifiable rather than given a width."),
    ])
    pw = meta.get("prior_weight_match")
    if isinstance(pw, dict):
        sig = pw.get("sigma_x_ang")
        sig_txt = f" = {float(sig):.4f} A" if sig is not None else ""
        if pw.get("matched"):
            fac = pw.get("factor")
            bonds = list(pw.get("bonds") or [])
            lines.append(
                f"- Quantum prior weight: set so the RMS width of its {len(bonds) or pw.get('n_bonds')} "
                f"covalent bond(s) is sigma_x{sig_txt}"
                + (f" ({float(fac):.2f}x the 1/(1/2 lambda_bar sigma_x^2) weight)" if fac is not None else "")
                + (f"; bonds: {', '.join(bonds)}." if bonds else "."))
        else:
            lines.append(
                "- Quantum prior weight: the 1/(1/2 lambda_bar sigma_x^2) formula"
                f"{(' (sigma_x' + sig_txt + ')') if sig_txt else ''}, not matched to bond widths: "
                f"{pw.get('reason') or 'no bonds'}.")
    if any(str(r.get("prior_dominance", "")) == "fixed by symmetry" for r in rows):
        lines.append(
            "- `fixed by symmetry`: the coordinate cannot change without breaking the "
            "point group the fit imposes (a 180-degree angle, for one), so its width is "
            "zero by construction, not a measurement.")
    if any(str(r.get("name", "")).startswith("bend ") for r in rows):
        lines.append(
            "- `bend i-j-k (wider / narrower)`: an angle within 5 degrees of straight "
            "can bend two ways, and its own row covers only one; these two rows give "
            "both, along the directions where its width is largest and smallest.")
    if any(str(r.get("prior_dominance", "")) == "undefined at this geometry" for r in rows):
        lines.append(
            "- `undefined at this geometry`: the coordinate has no value here (a "
            "dihedral through a straight-line segment), so its zero width is not a "
            "measurement.")
    chi2 = meta.get("chi2_per_observation")
    if chi2 is not None and np.isfinite(float(chi2)):
        chi2 = float(chi2)
        verdict = ("residuals within their stated sigma" if chi2 <= 1.0 else
                   f"residuals {np.sqrt(chi2):.2f}x their stated sigma")
        n_cd = int(meta.get("n_distortion_rows") or 0)
        over = (f" over {int(meta.get('n_observations') or 0)} rows "
                f"({int(meta.get('n_rotational_rows') or 0)} rotational + {n_cd} distortion)"
                if n_cd else "")
        lines.append(
            f"- Spectral chi-square per observation: `{chi2:.3f}`{over} ({verdict}). "
            "Reported, not applied: no width is rescaled by it.")
    lines.append(
        "- They are a PRECISION, not an accuracy: they propagate the stated "
        "uncertainties on the constants and know nothing about residual "
        "B0-versus-Be correction bias. Expect them to be optimistic.")
    for w in (meta.get("warnings") or []):
        lines.append(f"- Warning: {w}")
    if result.get("uncertainty_covariance_npy"):
        lines.append(f"- Full covariance: `{result['uncertainty_covariance_npy']}`"
                     + (" (not found when this report was rebuilt)"
                        if result.get("uncertainty_covariance_missing") else ""))
    return "\n".join(lines)


def write_markdown_report(path: Path, result: dict[str, Any], artifacts: dict[str, Any] | None = None) -> None:
    from runner.reporting import (
        generate_conformer_report_section,
        generate_lam_report_section,
        generate_rovib_report_section,
    )

    best = result["best"]
    score = result.get("score", {})
    lines = [
        f"# Quantize Report: {result.get('name', 'run')}",
        "",
        f"- Run directory: `{result.get('run_dir', '.')}`",
        f"- Best start: `{best.get('idx', 'n/a')}`",
        f"- Spectral RMS: `{float(best.get('freq_rms', np.nan)):.6f}` MHz",
        f"- Energy at the last quantum point: `{float(best.get('energy', np.nan)):.10g}` Eh"
        + (" (on the bond-offset tilted surface: the real energy minus sum of tau_b r_b; see below)"
           if (result.get("bond_offsets") or {}).get("applied") else ""),
    ]
    _outside = _outside_group_note(best)
    if _outside:
        lines.append(f"- Warning: {_outside}")
    _near = _near_tie_note(best)
    if _near:
        lines.append(f"- Warning: {_near}")
    _left = _left_out_note(best)
    if _left:
        lines.append(f"- Warning: {_left}")
    _off = result.get("bond_offsets") or {}
    if _off.get("applied") and _off.get("targets", "offsets") != "offsets":
        _ref = _off.get("reference") or {}
        _sh = ", ".join(f"{b['class']} {b['shift_ma']:+.1f}" for b in (_off.get("bonds") or []))
        # output.cache_dir (D-471): a minimum read from the cache says so.
        _hit = (_ref.get("cache") or {}).get("status") == "hit"
        lines.append(
            f"- Bond targets from the molecule's own {_ref.get('level', 'MP2(fc)/cc-pVTZ')} minimum "
            f"({_ref.get('gradient_calls', '?')} gradients, {float(_ref.get('seconds', 0.0)):.0f} s"
            f"{' when computed; read from the cache' if _hit else ''}): the "
            f"quantum surface was tilted so its minimum has those bond lengths (theory - target per bond, "
            f"mA: {_sh}). Energies reported here are on the tilted surface. "
            "Without `bond_targets: mp2` the level's calibrated class offsets apply, where it has them.")
    elif _off.get("applied"):
        if _off.get("fallback_from"):
            _fb = _off["fallback_from"]
            lines.append(f"- Warning: `bond_targets: {_fb.get('targets')}` was not applied "
                         f"({_fb.get('reason')}); the class offsets below were used instead.")
        _cls = ", ".join(f"{c} {v:+.1f} mA" for c, v in sorted((_off.get("classes_ma") or {}).items()))
        _unc = _off.get("uncovered_classes") or []
        lines.append(
            f"- Bond-class offsets ({_off.get('level')}): the quantum surface was tilted so its "
            f"minimum has the offset-corrected bond lengths ({_cls}"
            + (f"; no offset for {', '.join(_unc)}" if _unc else "") + "). "
            "Energies reported here are on the tilted surface. "
            "Set `bond_offsets: false` to fit on the untilted surface.")
    elif _off.get("reason") and _off.get("setting") != "off":
        if _off.get("fallback_from"):
            _fb = _off["fallback_from"]
            lines.append(f"- Warning: `bond_targets: {_fb.get('targets')}` was not applied "
                         f"({_fb.get('reason')}).")
        lines.append(f"- Bond-class offsets not applied: {_off['reason']}.")
    if score:
        lines.extend(
            [
                f"- Convergence score (measures agreement between starts, the fit to the data and convergence; not how well each coordinate is known): `{float(score.get('score', np.nan)):.1f}`",
                f"- Constrained rank: `{score.get('constrained_rank', 'n/a')}/{score.get('internal_dof', 'n/a')}`",
            ]
        )

    iso_snapshot = best.get("spectral_isotopologues_snapshot", [])
    if iso_snapshot:
        lines.extend(["", generate_rovib_report_section(iso_snapshot)])
    elif result.get("rovib_report_rows"):
        # A rebuilt report: the payload keeps the section's rows, not the
        # isotopologues' correction objects.
        lines.extend(["", generate_rovib_report_section(entries=result["rovib_report_rows"])])

    lines.extend(["", generate_uncertainty_report_section(result)])

    if result.get("kraitchman"):
        lines.extend(["", generate_kraitchman_report_section(result["kraitchman"])])

    torsion_summary = result.get("torsion_summary") or {}
    if torsion_summary:
        lines.extend(["", generate_lam_report_section(torsion_summary)])

    conformer_summary = best.get("conformer_summary") or {}
    if conformer_summary:
        lines.extend(["", generate_conformer_report_section(conformer_summary)])

    lines.extend(["", "## Final Geometry", "", "| atom | element | x (Ang) | y (Ang) | z (Ang) |", "|---:|---|---:|---:|---:|"])
    for i, (elem, xyz) in enumerate(zip(result["elems"], np.asarray(best["coords"], dtype=float))):
        lines.append(f"| {i} | {elem} | {xyz[0]:.8f} | {xyz[1]:.8f} | {xyz[2]:.8f} |")
    lines.extend(["", "## Residuals", "", "| isotopologue | component | target MHz | calculated MHz | residual MHz |", "|---|---:|---:|---:|---:|"])
    for row in result.get("residual_rows", []):
        if _row_kind(row) == "distortion":
            continue
        lines.append(
            f"| {row['isotopologue']} | {row['component']} | {row['target_mhz']:.6f} | "
            f"{row['calculated_mhz']:.6f} | {row['residual_mhz']:.6f} |"
        )
    cd_rows = _distortion_rows_for_report(result)
    if cd_rows:
        lines.extend(["", "### Centrifugal distortion (fitted rows)", "",
                      "Observed against the harmonic prediction at the fitted geometry, in the "
                      "Watson reduction shown (DJ, DJK and DK differ between A and S); sigma is "
                      "the noise the row's weight implies (measurement and the model's error).",
                      "", "| isotopologue | constant | reduction | observed MHz | predicted MHz | "
                      "residual MHz | sigma MHz | z |",
                      "|---|---|---|---:|---:|---:|---:|---:|"])
        for r in cd_rows:
            red = r.get("reduction") or "not recorded"
            src = r.get("reduction_source") or ""
            lines.append(
                f"| {r['isotopologue']} | {r['constant']} | {red}{f' ({src})' if src else ''} | "
                f"{r['observed_mhz']:.6g} | {r['predicted_mhz']:.6g} | {r['residual_mhz']:.6g} | "
                f"{r['sigma_mhz']:.6g} | {r['z']:+.2f} |")
    if result.get("torsion_objective_rows"):
        torsion_rows = result["torsion_objective_rows"]
        is_transition_mode = "J_lo" in torsion_rows[0]
        lines.extend(
            [
                "",
                "## Torsion Objective",
                "",
                f"- Torsion RMS (cm^-1): `{float(result.get('torsion_rms_cm-1', np.nan)):.6f}`",
                "",
            ]
        )
        if is_transition_mode:
            lines.extend(
                [
                    "| J_lo | K_lo | level_lo | J_hi | K_hi | level_hi | Observed (cm^-1) | Predicted (cm^-1) | Residual (cm^-1) |",
                    "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for row in torsion_rows:
                lines.append(
                    f"| {int(row['J_lo'])} | {int(row['K_lo'])} | {int(row['level_lo'])} | "
                    f"{int(row['J_hi'])} | {int(row['K_hi'])} | {int(row['level_hi'])} | "
                    f"{float(row['observed_cm-1']):.6f} | {float(row['predicted_cm-1']):.6f} | "
                    f"{float(row['residual_cm-1']):.6f} |"
                )
        else:
            lines.extend(
                [
                    "| J | K | Level | Observed (cm^-1) | Predicted (cm^-1) | Residual (cm^-1) |",
                    "|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for row in torsion_rows:
                lines.append(
                    f"| {int(row['J'])} | {int(row['K'])} | {int(row['level_index'])} | "
                    f"{float(row['observed_cm-1']):.6f} | {float(row['predicted_cm-1']):.6f} | "
                    f"{float(row['residual_cm-1']):.6f} |"
                )
    lines.extend(["", "## Outputs", "", "- `exports/final_geometry.csv`", "- `exports/residuals.csv`"])
    if artifacts:
        if artifacts.get("kraitchman_csv") is not None:
            lines.append("- `exports/kraitchman_rs.csv`")
        if artifacts.get("rovib_corrections_csv") is not None:
            lines.append("- `exports/rovib_corrections.csv`")
        if artifacts.get("semi_experimental_targets_csv") is not None:
            lines.append("- `exports/semi_experimental_targets.csv`")
        if artifacts.get("rovib_warnings_json") is not None:
            lines.append("- `exports/rovib_warnings.json`")
        if artifacts.get("internal_uncertainty_csv") is not None:
            lines.append("- `exports/internal_uncertainty.csv`")
        if artifacts.get("internal_covariance_csv") is not None:
            lines.append("- `exports/internal_covariance.csv`")
        if artifacts.get("internal_identifiability_csv") is not None:
            lines.append("- `exports/internal_identifiability.csv`")
        if artifacts.get("internal_prior_provenance_csv") is not None:
            lines.append("- `exports/internal_prior_provenance.csv`")
        if artifacts.get("conformer_weights_history_csv") is not None:
            lines.append("- `exports/conformer_weights_history.csv`")
        if artifacts.get("conformer_summary_json") is not None:
            lines.append("- `exports/conformer_summary.json`")
        if artifacts.get("torsion_objective_csv") is not None:
            lines.append("- `exports/torsion_objective.csv`")
    lines.extend(["- `plots/residuals.png`", "- `plots/singular_values.png`", "- `plots/convergence.png`"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _html_distortion_table(result: dict[str, Any]) -> list[str]:
    """The distortion rows as the markdown report shows them: their own
    table, not mixed into the rotational residuals."""
    import html as _html
    cd_rows = _distortion_rows_for_report(result)
    if not cd_rows:
        return []
    body = []
    for r in cd_rows:
        red = r.get("reduction") or "not recorded"
        src = r.get("reduction_source") or ""
        body.append(
            "<tr>"
            f"<td>{_html.escape(str(r['isotopologue']))}</td><td>{_html.escape(str(r['constant']))}</td>"
            f"<td>{_html.escape(red + (f' ({src})' if src else ''))}</td>"
            f"<td>{float(r['observed_mhz']):.6g}</td><td>{float(r['predicted_mhz']):.6g}</td>"
            f"<td>{float(r['residual_mhz']):.6g}</td><td>{float(r['sigma_mhz']):.6g}</td>"
            f"<td>{float(r['z']):+.2f}</td>"
            "</tr>")
    return [
        "<h3>Centrifugal distortion (fitted rows)</h3>",
        "<p class='muted'>Observed against the harmonic prediction at the fitted geometry, in the "
        "Watson reduction shown; sigma is the noise the row's weight implies.</p>",
        "<table><thead><tr><th>isotopologue</th><th>constant</th><th>reduction</th><th>observed MHz</th>"
        "<th>predicted MHz</th><th>residual MHz</th><th>sigma MHz</th><th>z</th></tr></thead><tbody>",
        *body,
        "</tbody></table>",
    ]


def _html_uncertainty_warnings(result: dict[str, Any]) -> list[str]:
    """The posterior's warnings, which report.md prints and the HTML did not
    (the split caveat and the distortion rows' among them)."""
    import html as _html
    meta = result.get("uncertainty_meta") or {}
    warns = [str(w) for w in (meta.get("warnings") or [])]
    if meta.get("error"):
        warns.insert(0, "no uncertainty reported: " + str(meta["error"]))
    if not warns:
        return []
    return ["<h2>Uncertainty warnings</h2>", "<ul>",
            *[f"<li>{_html.escape(w)}</li>" for w in warns], "</ul>"]


def write_html_report(path: Path, result: dict[str, Any], artifacts: dict[str, Any] | None = None) -> None:
    """Write a lightweight publication-friendly HTML report."""
    best = result["best"]
    score = result.get("score", {})
    rows = result.get("residual_rows", [])
    geom_rows = []
    for i, (elem, xyz) in enumerate(zip(result["elems"], np.asarray(best["coords"], dtype=float))):
        geom_rows.append(
            "<tr>"
            f"<td>{i}</td><td>{elem}</td>"
            f"<td>{xyz[0]:.8f}</td><td>{xyz[1]:.8f}</td><td>{xyz[2]:.8f}</td>"
            "</tr>"
        )

    residual_rows_html = []
    for r in rows:
        if _row_kind(r) == "distortion":
            continue
        residual_rows_html.append(
            "<tr>"
            f"<td>{r['isotopologue']}</td><td>{r['component']}</td>"
            f"<td>{float(r['target_mhz']):.6f}</td><td>{float(r['calculated_mhz']):.6f}</td>"
            f"<td>{float(r['residual_mhz']):.6f}</td><td>{float(r.get('sigma_mhz', np.nan)):.6f}</td>"
            "</tr>"
        )

    out_lines = [
        "<!doctype html>",
        "<html lang='en'>",
        "<head>",
        "<meta charset='utf-8'>",
        "<meta name='viewport' content='width=device-width, initial-scale=1'>",
        f"<title>Quantize Report: {result.get('name', 'run')}</title>",
        "<style>",
        "body{font-family:Georgia,'Times New Roman',serif;max-width:1100px;margin:2rem auto;padding:0 1rem;line-height:1.5;color:#111;}",
        "h1,h2{margin:.6rem 0;}",
        ".meta{background:#f7f7f7;border:1px solid #ddd;padding:.8rem;}",
        "table{border-collapse:collapse;width:100%;margin:.8rem 0;}",
        "th,td{border:1px solid #ddd;padding:.35rem .45rem;text-align:left;font-size:.95rem;}",
        "th{background:#f2f2f2;}",
        ".grid{display:grid;grid-template-columns:1fr 1fr;gap:1rem;}",
        ".muted{color:#555;}",
        "</style>",
        "</head>",
        "<body>",
        f"<h1>Quantize Report: {result.get('name', 'run')}</h1>",
        "<div class='meta'>",
        f"<div><strong>Run directory:</strong> {result.get('run_dir', '.')}</div>",
        f"<div><strong>Best start:</strong> {best.get('idx', 'n/a')}</div>",
        f"<div><strong>Spectral RMS:</strong> {float(best.get('freq_rms', np.nan)):.6f} MHz</div>",
        f"<div><strong>Energy at the last quantum point:</strong> {float(best.get('energy', np.nan)):.10g} Eh"
        + (" (on the bond-offset tilted surface)" if (result.get("bond_offsets") or {}).get("applied") else "")
        + "</div>",
        *( [f"<div><strong>Warning:</strong> {html.escape(_outside_group_note(best))}</div>"]
           if _outside_group_note(best) else [] ),
        *( [f"<div><strong>Warning:</strong> {html.escape(_near_tie_note(best))}</div>"]
           if _near_tie_note(best) else [] ),
        *( [f"<div><strong>Warning:</strong> {html.escape(_left_out_note(best))}</div>"]
           if _left_out_note(best) else [] ),
        f"<div><strong>Convergence score:</strong> {float(score.get('score', np.nan)):.1f} (measures agreement between starts, the fit to the data and convergence; not how well each coordinate is known)</div>",
        f"<div><strong>Constrained rank:</strong> {score.get('constrained_rank', 'n/a')}/{score.get('internal_dof', 'n/a')}</div>",
        "</div>",
        "<h2>Final Geometry</h2>",
        "<table><thead><tr><th>atom</th><th>element</th><th>x (Ang)</th><th>y (Ang)</th><th>z (Ang)</th></tr></thead><tbody>",
        *geom_rows,
        "</tbody></table>",
        "<h2>Residuals</h2>",
        "<table><thead><tr><th>isotopologue</th><th>component</th><th>target MHz</th><th>calculated MHz</th><th>residual MHz</th><th>sigma MHz</th></tr></thead><tbody>",
        *residual_rows_html,
        "</tbody></table>",
        *_html_distortion_table(result),
        *_html_uncertainty_warnings(result),
        "<h2>Artifacts</h2>",
        "<ul>",
        "<li>exports/final_geometry.csv</li>",
        "<li>exports/residuals.csv</li>",
        "<li>plots/residuals.png</li>",
        "<li>plots/singular_values.png</li>",
        "<li>plots/convergence.png</li>",
        "<li>plots/predicted_vs_observed.png</li>",
        "<li>plots/normalized_residuals.png</li>",
        "</ul>",
    ]
    out_lines.extend(["</body>", "</html>"])
    path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")


def write_plots(run_dir: Path, result: dict[str, Any]) -> list[Path]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ModuleNotFoundError:
        return []

    paths: list[Path] = []
    plots_dir = run_dir / "plots"
    all_rows = list(result.get("residual_rows", []) or [])
    # The plots in MHz show the rotational rows only: a distortion constant
    # of 37 MHz on the axes of one of 836,000 is a point at the origin. The
    # normalized plot keeps both, since a pull is a pull.
    rows = [r for r in all_rows if _row_kind(r) != "distortion"]
    if rows:
        labels = [f"{r['isotopologue']} {r['component']}" for r in rows]
        values = [float(r["residual_mhz"]) for r in rows]
        fig, ax = plt.subplots(figsize=(max(6, 0.55 * len(labels)), 4))
        ax.axhline(0.0, color="black", linewidth=0.8)
        ax.bar(range(len(values)), values, color="#2f6f9f")
        ax.set_ylabel("Residual (MHz)")
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=45, ha="right")
        fig.tight_layout()
        path = plots_dir / "residuals.png"
        fig.savefig(path, dpi=160)
        plt.close(fig)
        paths.append(path)

    sv = np.asarray(result.get("singular_values", []), dtype=float)
    if sv.size:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.semilogy(np.arange(1, sv.size + 1), sv, marker="o", color="#007c7a")
        ax.set_xlabel("Index")
        ax.set_ylabel("Singular value")
        ax.set_title("Spectral Jacobian Singular Values")
        fig.tight_layout()
        path = plots_dir / "singular_values.png"
        fig.savefig(path, dpi=160)
        plt.close(fig)
        paths.append(path)

    history = result["best"].get("history") or []
    if history:
        it = [int(h.get("iteration", i + 1)) for i, h in enumerate(history)]
        freq = [float(h.get("freq_rms", np.nan)) for h in history]
        step = [float(h.get("step_norm", np.nan)) for h in history]
        fig, ax1 = plt.subplots(figsize=(7, 4))
        ax1.plot(it, freq, marker="o", color="#1d5fd1", label="freq RMS")
        ax1.set_xlabel("Iteration")
        ax1.set_ylabel("Frequency RMS (MHz)")
        ax2 = ax1.twinx()
        ax2.semilogy(it, step, marker="s", color="#c55a11", label="step norm")
        ax2.set_ylabel("Step norm (Ang)")
        fig.tight_layout()
        path = plots_dir / "convergence.png"
        fig.savefig(path, dpi=160)
        plt.close(fig)
        paths.append(path)

    if rows:
        obs = [float(r["target_mhz"]) for r in rows]
        pred = [float(r["calculated_mhz"]) for r in rows]
        lo = min(obs + pred)
        hi = max(obs + pred)
        fig, ax = plt.subplots(figsize=(5.5, 5.5))
        ax.scatter(obs, pred, c="#264653", edgecolors="white", linewidth=0.6, s=55)
        ax.plot([lo, hi], [lo, hi], linestyle="--", color="#e76f51", linewidth=1.1)
        ax.set_xlabel("Observed (MHz)")
        ax.set_ylabel("Predicted (MHz)")
        ax.set_title("Predicted vs Observed")
        fig.tight_layout()
        path = plots_dir / "predicted_vs_observed.png"
        fig.savefig(path, dpi=160)
        plt.close(fig)
        paths.append(path)

        zrows = all_rows
        sigma = [max(float(r.get("sigma_mhz", 1.0)), 1e-12) for r in zrows]
        z = [float(r["residual_mhz"]) / s for r, s in zip(zrows, sigma)]
        labels = [f"{r['isotopologue']} {r['component']}" for r in zrows]
        is_cd = [_row_kind(r) == "distortion" for r in zrows]
        fig, ax = plt.subplots(figsize=(max(6, 0.55 * len(labels)), 4))
        ax.axhline(0.0, color="black", linewidth=0.8)
        ax.axhline(+3.0, color="#b22222", linewidth=0.7, linestyle="--")
        ax.axhline(-3.0, color="#b22222", linewidth=0.7, linestyle="--")
        ax.bar(range(len(z)), z, color=["#c77d2e" if c else "#1f7a8c" for c in is_cd])
        if any(is_cd):
            from matplotlib.patches import Patch
            ax.legend(handles=[Patch(color="#1f7a8c", label="rotational"),
                               Patch(color="#c77d2e", label="distortion")], fontsize=8)
        ax.set_ylabel("Normalized residual (sigma)")
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=45, ha="right")
        fig.tight_layout()
        path = plots_dir / "normalized_residuals.png"
        fig.savefig(path, dpi=160)
        plt.close(fig)
        paths.append(path)
    return paths


def _relative_to(path: Any, root: Path) -> Any:
    """``path`` relative to ``root`` (as a posix path) when it lies inside
    it, else its absolute posix form: a bare relative path from elsewhere
    would be read against the run directory on rebuild."""
    if not path:
        return path
    try:
        p = Path(path).resolve()
    except OSError:
        return str(path)
    try:
        return p.relative_to(Path(root).resolve()).as_posix()
    except ValueError:
        return p.as_posix()


def _rebuilt_path(stored: Any, old_run_dir: Any, run_path: Path) -> tuple[Any, bool]:
    """Where a payload's stored artifact path points in the run directory
    being rebuilt, and whether the file is there. A relative (posix) path is
    read against it; an absolute one under the run directory the payload was
    written in (payloads before relative paths, or another OS's separators)
    is mapped onto it; anything else is kept."""
    if not stored:
        return stored, True
    text = str(stored).replace("\\", "/")
    drive = len(text) > 2 and text[1] == ":" and text[2] == "/"
    is_abs = text.startswith("/") or drive
    if not is_abs:
        target = run_path / text
    else:
        old = str(old_run_dir or "").replace("\\", "/").rstrip("/")
        # Windows paths compare without case (c:/Runs is C:/runs).
        fold = str.lower if drive else (lambda t: t)
        inside = bool(old) and fold(text).startswith(fold(old) + "/")
        target = (run_path / text[len(old) + 1:]) if inside else Path(text)
    return str(target), target.is_file()


def _json_default(v: Any) -> Any:
    """numpy scalars and arrays as plain JSON; anything else as text."""
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, np.ndarray):
        return v.tolist()
    return str(v)


def write_outputs(result: dict[str, Any]) -> dict[str, Path | list[Path]]:
    """Write CSV, Markdown, and plot artifacts for a completed generic run."""
    from runner.reporting import (
        export_conformer_summary_json,
        export_rovib_corrections_csv,
        export_rovib_warnings_json,
        export_semi_experimental_targets_csv,
    )

    run_dir = Path(result.get("run_dir") or ".").resolve()
    exports_dir = run_dir / "exports"
    exports_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "plots").mkdir(exist_ok=True)

    geom_csv = exports_dir / "final_geometry.csv"
    residual_csv = exports_dir / "residuals.csv"
    write_final_geometry_csv(geom_csv, result["elems"], result["best"]["coords"])

    iso_snapshot = result["best"].get("spectral_isotopologues_snapshot", [])
    rows = residual_rows(result["best"]["coords"], iso_snapshot)
    # The distortion rows the fit carried, from its own posterior: the CSV
    # held the rotational rows only, so rows that drove the fit and its
    # chi-square were in no export.
    for r in ((result.get("uncertainty_meta") or {}).get("distortion_rows") or []):
        rows.append({"isotopologue": r["isotopologue"], "component": r["constant"],
                     "target_mhz": r["observed_mhz"], "calculated_mhz": r["predicted_mhz"],
                     "residual_mhz": r["residual_mhz"], "sigma_mhz": r["sigma_mhz"],
                     "kind": "distortion", "reduction": r.get("reduction", ""),
                     "reduction_source": r.get("reduction_source", "")})
    result["residual_rows"] = rows
    result["singular_values"] = singular_values(result["best"]["coords"], iso_snapshot).tolist()
    write_residuals_csv(residual_csv, rows)

    artifacts: dict[str, Any] = {
        "geometry_csv": geom_csv,
        "residuals_csv": residual_csv,
    }

    unc_rows = result.get("uncertainty_rows")
    if unc_rows:
        unc_csv = exports_dir / "parameter_uncertainty.csv"
        write_uncertainty_csv(unc_csv, unc_rows)
        artifacts["uncertainty_csv"] = unc_csv

    # Kraitchman rs analysis + inertial defects (needs full A/B/C per species).
    kraitchman_csv = None
    try:
        kr = kraitchman_run_analysis(result["best"]["coords"], iso_snapshot)
        result["kraitchman"] = kr
        if kr and (kr["rows"] or kr["defects"]):
            kraitchman_csv = exports_dir / "kraitchman_rs.csv"
            write_kraitchman_csv(kraitchman_csv, kr)
            artifacts["kraitchman_csv"] = kraitchman_csv
    except Exception as exc:  # diagnostics must never break the run
        result["kraitchman"] = None
        result.setdefault("warnings", []).append(f"kraitchman: {exc}")

    # Conformer-mixture diagnostics (if present in optimization history).
    hist = list(result.get("best", {}).get("history", []) or [])
    conformer_rows = []
    for h in hist:
        weights = h.get("conformer_weights")
        if weights is None:
            continue
        for j, w in enumerate(list(weights)):
            conformer_rows.append(
                {
                    "iteration": int(h.get("iteration", 0)),
                    "conformer_index": int(j),
                    "weight": float(w),
                    "freq_rms_mhz": float(h.get("freq_rms", np.nan)),
                    "prior_wrms": float(h.get("prior_wrms", np.nan))
                    if h.get("prior_wrms") is not None
                    else np.nan,
                }
            )
    if conformer_rows:
        conf_csv = exports_dir / "conformer_weights_history.csv"
        with conf_csv.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(
                fh,
                fieldnames=["iteration", "conformer_index", "weight", "freq_rms_mhz", "prior_wrms"],
            )
            writer.writeheader()
            for r in conformer_rows:
                writer.writerow(r)
        artifacts["conformer_weights_history_csv"] = conf_csv

    # Ensemble summary (names, sources, energies, generation diagnostics) as built
    # by run_generic. Written independently of the per-iteration weight history,
    # which is only populated when the optimizer refits weights each iteration.
    conformer_summary = dict(result.get("best", {}).get("conformer_summary") or {})
    if conformer_rows:
        final_iter = max(x["iteration"] for x in conformer_rows)
        final = [r for r in conformer_rows if r["iteration"] == final_iter]
        conformer_summary["n_iterations_with_conformer_data"] = len(
            {r["iteration"] for r in conformer_rows}
        )
        conformer_summary["final_weights"] = [
            {"conformer_index": int(r["conformer_index"]), "weight": float(r["weight"])}
            for r in final
        ]
    if conformer_summary:
        artifacts["conformer_summary_json"] = export_conformer_summary_json(
            conformer_summary, exports_dir / "conformer_summary.json"
        )

    # Rovib correction exports (written whenever isotopologue data exists).
    if iso_snapshot:
        rovib_csv = export_rovib_corrections_csv(iso_snapshot, exports_dir / "rovib_corrections.csv")
        semi_csv = export_semi_experimental_targets_csv(iso_snapshot, exports_dir / "semi_experimental_targets.csv")
        warn_json = export_rovib_warnings_json(iso_snapshot, exports_dir / "rovib_warnings.json")
        artifacts["rovib_corrections_csv"] = rovib_csv
        artifacts["semi_experimental_targets_csv"] = semi_csv
        artifacts["rovib_warnings_json"] = warn_json

    # Internal-coordinate uncertainty / identifiability exports.
    #
    # From the fit's own posterior (MolecularOptimizer.internal_coordinate_
    # posterior, computed by the worker that ran the fit). This block used to
    # rebuild one here from the config -- the config's internal-prior widths,
    # no quantum prior, chi-square rescaling -- so the exports described a
    # different objective from the one minimised. The prior-sensitivity
    # export went with it: it re-solved the fit without the quantum term, so
    # it described no fit this engine runs.
    cfg = result.get("cfg", {}) or {}
    posterior = (result.get("best") or {}).get("posterior") or {}
    if posterior.get("names") and "error" not in posterior and iso_snapshot:
        from backend.internal.internal_fit import InternalCoordinateSet, spectral_jacobian_q
        from backend.internal.identifiability import identifiability_table
        from backend.spectral.spectral import SpectralEngine

        def _deg_if_angular(kind, units, value):
            if value is None:
                return value, units
            if kind in {"angle", "dihedral"} and units in {"radian", "rad"}:
                return float(np.degrees(float(value))), "deg"
            if kind == "bond" and units in {"angstrom", "a", "å"}:
                return float(value), "Å"
            return value, units

        provenance = list(posterior.get("internal_prior_provenance") or [])
        prov_map = {str(m.get("name", "")): m for m in provenance}
        unc_rows = result.get("uncertainty_rows") or []
        unc_csv = exports_dir / "internal_uncertainty.csv"
        with unc_csv.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(
                fh,
                fieldnames=[
                    "name", "value", "value_unit", "std_err", "std_err_unit",
                    "ci_lo", "ci_hi", "ci_unit", "prior_dominance", "data_fraction",
                    "prior_source", "prior_target", "prior_target_unit",
                    "prior_sigma", "prior_sigma_unit", "prior_notes",
                ],
                extrasaction="ignore",
            )
            writer.writeheader()
            for r in unc_rows:
                meta = prov_map.get(str(r.get("name", "")), {})
                kind = str(meta.get("kind", ""))
                units = str(meta.get("units", ""))
                target, t_unit = _deg_if_angular(kind, units, meta.get("target_value"))
                sigma, s_unit = _deg_if_angular(kind, units, meta.get("sigma"))
                row = dict(r)
                row.update({
                    "prior_source": meta.get("source", ""),
                    "prior_target": target if meta else "",
                    "prior_target_unit": t_unit if meta else "",
                    "prior_sigma": sigma if meta else "",
                    "prior_sigma_unit": s_unit if meta else "",
                    "prior_notes": meta.get("notes", "") if meta else "",
                })
                writer.writerow(row)
        artifacts["internal_uncertainty_csv"] = unc_csv

        if provenance:
            prior_csv = exports_dir / "internal_prior_provenance.csv"
            with prior_csv.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(
                    fh,
                    fieldnames=[
                        "name", "kind", "atoms", "atom_types", "bond_order", "source",
                        "mode", "target_value", "target_unit", "sigma", "sigma_unit",
                        "confidence", "notes",
                    ],
                )
                writer.writeheader()
                for m in provenance:
                    kind = str(m.get("kind", ""))
                    units = str(m.get("units", ""))
                    target, t_unit = _deg_if_angular(kind, units, m.get("target_value"))
                    sigma, s_unit = _deg_if_angular(kind, units, m.get("sigma"))
                    writer.writerow({
                        "name": m.get("name"),
                        "kind": kind,
                        "atoms": "-".join(str(int(a) + 1) for a in (m.get("atoms") or ())),
                        "atom_types": "-".join(str(a) for a in (m.get("atom_types") or ())),
                        "bond_order": m.get("bond_order"),
                        "source": m.get("source"),
                        "mode": m.get("mode"),
                        "target_value": target,
                        "target_unit": t_unit,
                        "sigma": sigma,
                        "sigma_unit": s_unit,
                        "confidence": m.get("confidence"),
                        "notes": m.get("notes"),
                    })
            artifacts["internal_prior_provenance_csv"] = prior_csv

        names = list(posterior["names"])
        cov = np.asarray(posterior["covariance"], dtype=float)
        cov_csv = exports_dir / "internal_covariance.csv"
        with cov_csv.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["coordinate"] + names)
            for i, row_name in enumerate(names):
                writer.writerow([row_name] + [f"{float(v):.12e}" for v in cov[i]])
        artifacts["internal_covariance_csv"] = cov_csv

        # Identifiability is a property of the data at the fitted geometry; the
        # prior widths it is scored against are the fit's own, or none.
        ic_cfg = cfg.get("internal_coordinates", {}) or {}
        coords_best = np.asarray(result["best"]["coords"], dtype=float)
        # The set the fit used: the config's, or with dihedrals added because
        # bonds and angles missed a direction (the posterior records which).
        _dih = posterior.get("use_dihedrals")
        if _dih is None:
            _dih = ic_cfg.get("use_dihedrals", False) is True
        coord_set = InternalCoordinateSet(
            coords_best, result["elems"], use_dihedrals=bool(_dih))
        B_active = coord_set.active_B_matrix(coords_best)
        _set_names = list(coord_set.active_names())
        # The posterior appends bend rows after the set's own coordinates
        # (near-linear angles), so the set is its leading entries.
        if B_active.shape[0] > 0 and _set_names == names[:len(_set_names)]:
            damping = max(float(ic_cfg.get("damping", 1e-6)), 1e-14)
            Bplus = InternalCoordinateSet.damped_pseudoinverse(B_active, damping)
            # The fit's own weighting where the start recorded it (multistart).
            J_spectral = result["best"].get("spectral_jacobian_at_answer")
            if J_spectral is None or np.ndim(J_spectral) != 2 \
                    or np.shape(J_spectral)[1] != coords_best.size:
                J_spectral, _rw = SpectralEngine(iso_snapshot).stacked(coords_best)
            J_spectral = np.asarray(J_spectral, dtype=float)
            Jq = spectral_jacobian_q(J_spectral, Bplus)
            ic_sigma = posterior.get("internal_prior_sigma")
            id_rows, sv, rank = identifiability_table(
                coord_set, Jq, None if ic_sigma is None else np.asarray(ic_sigma, dtype=float))
            id_csv = exports_dir / "internal_identifiability.csv"
            with id_csv.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=["name", "score", "label", "sv_rank"])
                writer.writeheader()
                for r in id_rows:
                    writer.writerow(r)
            artifacts["internal_identifiability_csv"] = id_csv
            artifacts["internal_rank"] = rank
            artifacts["internal_singular_values"] = [float(x) for x in sv]

    if result.get("torsion_objective_rows"):
        torsion_csv = exports_dir / "torsion_objective.csv"
        torsion_rows = result["torsion_objective_rows"]
        first = torsion_rows[0]
        if "J_lo" in first:
            fieldnames = [
                "J_lo",
                "K_lo",
                "level_lo",
                "J_hi",
                "K_hi",
                "level_hi",
                "observed_cm-1",
                "predicted_cm-1",
                "residual_cm-1",
            ]
        else:
            fieldnames = [
                "J",
                "K",
                "level_index",
                "observed_cm-1",
                "predicted_cm-1",
                "residual_cm-1",
            ]
        with torsion_csv.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(
                fh,
                fieldnames=fieldnames,
            )
            writer.writeheader()
            for r in torsion_rows:
                writer.writerow(r)
        artifacts["torsion_objective_csv"] = torsion_csv

    report_md = run_dir / "report.md"
    write_markdown_report(report_md, result, artifacts=artifacts)
    report_html = run_dir / "report.html"
    write_html_report(report_html, result, artifacts=artifacts)
    plot_paths = write_plots(run_dir, result)
    artifacts["report_md"] = report_md
    artifacts["report_html"] = report_html
    artifacts["plots"] = plot_paths
    report_payload = {
        "name": result.get("name"),
        "run_dir": str(run_dir),
        "elems": result.get("elems", []),
        "best": {
            "idx": result.get("best", {}).get("idx"),
            "freq_rms": result.get("best", {}).get("freq_rms"),
            "energy": result.get("best", {}).get("energy"),
            "coords": np.asarray(result.get("best", {}).get("coords", []), dtype=float).tolist(),
            "history": list(result.get("best", {}).get("history", []) or []),
            # So a rebuilt report keeps the near-tie warning (D-70).
            "multistart_near_ties": list(result.get("best", {}).get("multistart_near_ties") or []),
            # And the warning for modes its corrections leave out (D-421).
            "correction_modes_left_out": dict(result.get("best", {}).get("correction_modes_left_out") or {}),
            # And the warning for an answer outside its fit's point group (B14).
            "outside_group": result.get("best", {}).get("outside_group"),
            "conformer_summary": result.get("best", {}).get("conformer_summary"),
        },
        "score": result.get("score", {}),
        "residual_rows": rows,
        "singular_values": list(result.get("singular_values", [])),
        # A rebuilt report.md lost its whole uncertainty section (and with
        # it the distortion table and the chi-square's row counts): the
        # payload did not carry them.
        "uncertainty_rows": result.get("uncertainty_rows"),
        "uncertainty_meta": result.get("uncertainty_meta"),
        # Relative to the run directory when inside it, so a rebuild of a
        # moved or copied run links its own file, not the original's.
        "uncertainty_covariance_npy": _relative_to(result.get("uncertainty_covariance_npy"), run_dir),
        "cfg": {"coordinate_mode": (result.get("cfg") or {}).get("coordinate_mode", "internal")},
    }
    # The rest of what report.md reads, so a rebuilt report.md is the one
    # written here (it lost the corrections table, the conformer section, the
    # bond-offset line and the outputs list).
    if iso_snapshot:
        from runner.reporting import rovib_report_rows
        report_payload["rovib_report_rows"] = rovib_report_rows(iso_snapshot)
    for _k in ("bond_offsets", "kraitchman", "torsion_summary", "torsion_objective_rows",
               "torsion_rms_cm-1"):
        if result.get(_k) is not None:
            report_payload[_k] = result[_k]
    report_payload["report_artifacts"] = sorted(k for k, v in artifacts.items() if v is not None)
    report_payload_path = run_dir / "report_payload.json"
    report_payload_path.write_text(json.dumps(report_payload, indent=2, default=_json_default),
                                   encoding="utf-8")
    artifacts["report_payload_json"] = report_payload_path
    # Artifact manifest for quick navigation.
    def _jsonify_artifact_value(v: Any) -> Any:
        if isinstance(v, Path):
            return str(v)
        if isinstance(v, (list, tuple)):
            return [str(p) if isinstance(p, Path) else p for p in v]
        if isinstance(v, (str, int, float, bool)) or v is None:
            return v
        return str(v)

    manifest = {
        "written_at": datetime.now(UTC).isoformat(),
        "run_dir": str(run_dir),
        "artifacts": {k: _jsonify_artifact_value(v) for k, v in artifacts.items()},
    }
    manifest_path = run_dir / "artifact_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    artifacts["artifact_manifest_json"] = manifest_path
    return artifacts


def rebuild_report_from_run_dir(run_dir: Path | str) -> dict[str, Any]:
    """Regenerate report + plots from an existing managed run directory."""
    run_path = Path(run_dir).expanduser().resolve()
    payload_path = run_path / "report_payload.json"
    if not payload_path.is_file():
        raise ConfigError(
            f"Cannot rebuild report for '{run_path}': missing report_payload.json. "
            "Run `quantize run <config>` first with artifacts enabled."
        )
    payload = json.loads(payload_path.read_text(encoding="utf-8"))
    required = {"name", "run_dir", "elems", "best", "residual_rows"}
    missing = [k for k in required if k not in payload]
    if missing:
        raise ConfigError(f"Malformed report payload: missing keys {missing}.")

    cov, found = _rebuilt_path(payload.get("uncertainty_covariance_npy"),
                               payload.get("run_dir"), run_path)
    payload["uncertainty_covariance_npy"] = cov
    payload["uncertainty_covariance_missing"] = bool(cov) and not found
    report_md = run_path / "report.md"
    report_html = run_path / "report.html"
    # The outputs report.md listed when it was written (None for an older
    # payload, which does not record them).
    listed = payload.get("report_artifacts")
    write_markdown_report(report_md, payload,
                          artifacts=None if listed is None else {k: True for k in listed})
    write_html_report(report_html, payload, artifacts=None)
    plot_paths = write_plots(run_path, payload)
    return {
        "report_md": report_md,
        "report_html": report_html,
        "plots": plot_paths,
    }
