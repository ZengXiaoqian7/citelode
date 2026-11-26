"""Shared configuration, independent of unmerged A/B implementations.

Order: Python defaults < TOML < environment < explicit CLI overrides. Experiment
groups fill an unspecified section-weight toggle and reject explicit conflicts.
Loading settings never starts a backend or automatically reads .env.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10; conditional dependency in pyproject.toml
    import tomli as tomllib

SCHEMA_VERSION = "0.2"
PROJECT_ROOT = Path(__file__).resolve().parents[1]


class ConfigError(ValueError):
    """Invalid configuration; messages never include secret values."""


@dataclass(frozen=True)
class BackendSettings:
    mode: str
    data_dir: Path
    cache_path: Path
    mailto: Optional[str]
    default_citing_cap: int
    snapshot_dir: Optional[Path] = None
    target_paper_id: Optional[str] = None
    cutoff_date: Optional[str] = None


@dataclass(frozen=True)
class ExperimentGroup:
    name: str
    service: str
    section_weighting: bool
    mode: Optional[str] = None

    def service_kwargs(self) -> dict[str, Any]:
        """Arguments for existing Track B service constructors."""
        if self.service == "baseline":
            return {"mode": self.mode}
        return {"enable_section_weights": self.section_weighting}

    def tool_names(self, service: Any) -> tuple[str, ...]:
        """Validate the service's arm and read its actual tool registry."""
        if self.service == "baseline":
            if getattr(service, "mode", None) != self.mode:
                raise ConfigError(f"Service mode does not match group {self.name}")
        elif (
            getattr(service, "enable_section_weights", None)
            is not self.section_weighting
        ):
            raise ConfigError(f"Service weights do not match group {self.name}")
        registry = getattr(service, "registered_tools", None)
        if not callable(registry):
            raise ConfigError("Service must expose registered_tools()")
        names = tuple(getattr(tool, "name", None) for tool in registry())
        if not names or any(
            not isinstance(name, str) or not name.strip() for name in names
        ):
            raise ConfigError("Registered tools must have non-empty names")
        if len(set(names)) != len(names):
            raise ConfigError("Registered tool names must be unique")
        return names


_GROUPS = {
    group.name: group
    for group in (
        ExperimentGroup("b0", "baseline", False, "b0"),
        ExperimentGroup("b1", "baseline", False, "b1"),
        ExperimentGroup("ours_no_sec_weight", "ours", False),
        ExperimentGroup("ours_full", "ours", True),
    )
}


def experiment_group(name: str) -> ExperimentGroup:
    try:
        return _GROUPS[name]
    except KeyError:
        raise ConfigError(f"Unknown experiment group: {name}") from None


@dataclass(frozen=True)
class RuntimeSettings:
    backend: BackendSettings
    log_dir: Path
    section_weighting: bool
    config_path: Path
    group: Optional[ExperimentGroup] = None
    openalex_api_key: Optional[str] = field(default=None, repr=False)

    def backend_kwargs(self) -> dict[str, Any]:
        """Constructor arguments; no consumer needs to re-read env or TOML."""
        if self.backend.mode == "fixture":
            return {"default_citing_cap": self.backend.default_citing_cap}
        if self.backend.mode == "snapshot":
            return {"snapshot_dir": self.backend.snapshot_dir,
                    "target_paper_id": self.backend.target_paper_id,
                    "cutoff_date": self.backend.cutoff_date}
        if self.backend.mode == "live":
            values: dict[str, Any] = {"cache_path": str(self.backend.cache_path)}
            if self.backend.mailto:
                values["mailto"] = self.backend.mailto
            if self.openalex_api_key:
                values["api_key"] = self.openalex_api_key
            return values
        dataset = (
            "doris" if self.backend.mode in ("doris", "doris-mae") else "litsearch"
        )
        return {"dataset": dataset, "data_dir": str(self.backend.data_dir)}

    def require_openalex_api_key(self) -> str:
        """For consumers whose selected endpoint requires authentication."""
        if not self.openalex_api_key:
            raise ConfigError("OPENALEX_API_KEY is required for this operation")
        return self.openalex_api_key

    def to_manifest(self) -> dict[str, Any]:
        """Safe resolved settings for manifests and validation output."""
        return {
            "schema_version": SCHEMA_VERSION,
            "config_path": str(self.config_path),
            "backend": {
                "mode": self.backend.mode,
                "data_dir": str(self.backend.data_dir),
                "cache_path": str(self.backend.cache_path),
                "mailto": self.backend.mailto,
                "default_citing_cap": self.backend.default_citing_cap,
                "snapshot_dir": str(self.backend.snapshot_dir) if self.backend.snapshot_dir else None,
                "target_paper_id": self.backend.target_paper_id,
                "cutoff_date": self.backend.cutoff_date,
            },
            "tracing": {"directory": str(self.log_dir)},
            "evidence": {"section_weighting": self.section_weighting},
            "group": self.group.name if self.group else None,
            "openalex_api_key_configured": bool(self.openalex_api_key),
        }


_RUNTIME_DEFAULTS = {
    "backend": {
        "mode": "fixture",
        "data_dir": "data",
        "cache_path": "data/cache/live.sqlite3",
        "mailto": "",
        "default_citing_cap": 6,
        "snapshot_dir": "",
        "target_paper_id": "",
        "cutoff_date": "",
    },
    "tracing": {"directory": "logs"},
    "evidence": {"section_weighting": True},
}
_ENV_FIELDS = {
    "CITELODE_BACKEND": "backend.mode",
    "CITELODE_SNAPSHOT_DIR": "backend.snapshot_dir",
    "CITELODE_TARGET_PAPER_ID": "backend.target_paper_id",
    "CITELODE_CUTOFF_DATE": "backend.cutoff_date",
    "CITELODE_DATA_DIR": "backend.data_dir",
    "CITELODE_SQLITE_PATH": "backend.cache_path",
    "CITELODE_OPENALEX_MAILTO": "backend.mailto",
    "CITELODE_FIXTURE_CITING_CAP": "backend.default_citing_cap",
    "CITELODE_LOG_DIR": "tracing.directory",
    "CITELODE_SECTION_WEIGHTING": "evidence.section_weighting",
}
_LEGACY_ENV = {
    "SCHOLAR_CONFIG": "CITELODE_CONFIG",
    "OPENALEX_CONTACT_EMAIL": "CITELODE_OPENALEX_MAILTO",
}


def _environment(environ: Optional[Mapping[str, str]]) -> dict[str, str]:
    values = dict(os.environ if environ is None else environ)
    for old, new in _LEGACY_ENV.items():
        if not values.get(old, "").strip():
            continue
        if values.get(new, "").strip() and values[new].strip() != values[old].strip():
            raise ConfigError(f"Conflicting environment variables: {old} and {new}")
        values[new] = values[old].strip()
        warnings.warn(f"{old} is deprecated; use {new}", FutureWarning, stacklevel=3)
    return values


def _path(value: str | Path, root: Path) -> Path:
    candidate = Path(value).expanduser()
    return (candidate if candidate.is_absolute() else root / candidate).resolve()


def _read_config(path: Path) -> dict[str, Any]:
    try:
        with path.open("rb") as stream:
            document = tomllib.load(stream)
    except OSError as exc:
        raise ConfigError(f"Cannot read configuration: {path}") from exc
    except tomllib.TOMLDecodeError:
        raise ConfigError(f"Invalid TOML in configuration: {path}") from None
    if document.pop("schema_version", None) != SCHEMA_VERSION:
        raise ConfigError(f"Configuration schema_version must be {SCHEMA_VERSION}")
    return document


def _merge_table(
    destination: dict[str, Any],
    source: Mapping[str, Any],
    schema: Mapping[str, Any],
    label: str,
) -> None:
    for key, value in source.items():
        if key not in schema:
            raise ConfigError(f"Unknown configuration key: {label}{key}")
        expected = schema[key]
        if isinstance(expected, dict):
            if not isinstance(value, dict):
                raise ConfigError(f"{label}{key} must be a table")
            _merge_table(destination[key], value, expected, f"{label}{key}.")
        else:
            if type(value) is not type(expected):
                raise ConfigError(f"{label}{key} must be {type(expected).__name__}")
            destination[key] = copy.deepcopy(value)


def _runtime_override(key: str, value: Any) -> dict[str, Any]:
    parts = key.split(".")
    if len(parts) != 2:
        raise ConfigError(f"Unknown configuration override: {key}")
    return {parts[0]: {parts[1]: value}}


def load_settings(
    config_path: Optional[str | Path] = None,
    *,
    environ: Optional[Mapping[str, str]] = None,
    overrides: Optional[Mapping[str, Any]] = None,
    group: Optional[str] = None,
    project_root: Optional[Path] = None,
) -> RuntimeSettings:
    root = (project_root or PROJECT_ROOT).resolve()
    env = _environment(environ)
    selected = config_path or env.get("CITELODE_CONFIG") or "configs/default.toml"
    path = _path(selected, root)
    supplied = _read_config(path)
    values = copy.deepcopy(_RUNTIME_DEFAULTS)
    _merge_table(values, supplied, _RUNTIME_DEFAULTS, "")
    explicit_weight = "section_weighting" in supplied.get("evidence", {})
    for variable, key in _ENV_FIELDS.items():
        raw = env.get(variable, "").strip()
        if not raw:
            continue
        value: Any = raw
        if key == "evidence.section_weighting":
            if raw.lower() not in ("true", "false"):
                raise ConfigError(f"{variable} must be true or false")
            value = raw.lower() == "true"
            explicit_weight = True
        elif key == "backend.default_citing_cap":
            try:
                value = int(raw)
            except ValueError:
                raise ConfigError(f"{variable} must be a positive integer") from None
        _merge_table(values, _runtime_override(key, value), _RUNTIME_DEFAULTS, "")
    for key, value in (overrides or {}).items():
        if value is None:  # argparse defaults must be None for omitted CLI options
            continue
        _merge_table(values, _runtime_override(key, value), _RUNTIME_DEFAULTS, "")
        explicit_weight = explicit_weight or key == "evidence.section_weighting"
    backend = values["backend"]
    backend["mode"] = backend["mode"].strip().lower()
    if backend["mode"] not in (
        "fixture",
        "snapshot",
        "live",
        "bench",
        "litsearch",
        "doris",
        "doris-mae",
    ):
        raise ConfigError(
            "backend.mode must be fixture, live, bench, litsearch, doris or doris-mae"
        )
    if backend["mode"] == "snapshot" and not backend["snapshot_dir"].strip():
        raise ConfigError("snapshot mode requires snapshot_dir")
    if backend["cutoff_date"]:
        from datetime import date
        try:
            date.fromisoformat(backend["cutoff_date"])
        except ValueError:
            raise ConfigError("cutoff_date must be YYYY-MM-DD") from None
    if backend["default_citing_cap"] <= 0:
        raise ConfigError("backend.default_citing_cap must be positive")
    for table, key in (
        (backend, "data_dir"),
        (backend, "cache_path"),
        (values["tracing"], "directory"),
    ):
        if not table[key].strip():
            raise ConfigError(f"{key} must be a non-empty path")
    arm = experiment_group(group) if group is not None else None
    weighting = values["evidence"]["section_weighting"]
    if arm:
        if explicit_weight and weighting != arm.section_weighting:
            raise ConfigError(
                f"Explicit evidence.section_weighting conflicts with group {arm.name}"
            )
        weighting = arm.section_weighting
    return RuntimeSettings(
        backend=BackendSettings(
            mode=backend["mode"],
            snapshot_dir=_path(backend["snapshot_dir"],root) if backend["snapshot_dir"] else None,
            target_paper_id=backend["target_paper_id"] or None,
            cutoff_date=backend["cutoff_date"] or None,
            data_dir=_path(backend["data_dir"], root),
            cache_path=_path(backend["cache_path"], root),
            mailto=backend["mailto"].strip() or None,
            default_citing_cap=backend["default_citing_cap"],
        ),
        log_dir=_path(values["tracing"]["directory"], root),
        section_weighting=weighting,
        config_path=path,
        group=arm,
        openalex_api_key=env.get("OPENALEX_API_KEY", "").strip() or None,
    )


_EVALUATION_DEFAULTS = {
    "groups": list(_GROUPS),
    "controls": {
        "shared_backend": True,
        "shared_retriever": True,
        "shared_cache_policy": True,
        "shared_normalized_passages": True,
        "fixed_model_and_prompt": True,
        "fresh_conversation_per_run": True,
        "artificial_token_cap": False,
    },
    "datasets": {
        "litsearch": {
            "scope": "full_corpus",
            "inline_usage": "document_reranking_not_evidence_ground_truth",
        },
        "doris_mae": {
            "scope": "official_labeled_candidate_pool_per_query",
            "treat_unjudged_as_negative": False,
            "coverage_label": "requirement_aspect",
        },
    },
    "deterministic": {
        "expansion_variants": [
            "no_expansion",
            "one_hop",
            "coupling_no_degree_penalty_ppr_sum",
            "coupling_degree_penalty_ppr_sum",
            "coupling_degree_penalty_sqrt_sum_squared",
        ],
        "section_weight_variants": ["off", "on"],
    },
    "agentic": {
        "litsearch_initial_questions": 25,
        "litsearch_target_max": 30,
        "live_initial_questions": 8,
        "live_target_max": 10,
        "early_live_integration_questions": 5,
        "audit_policy": "full_core_run_then_predeclared_stratified_sampling_if_needed",
    },
}


@dataclass(frozen=True)
class EvaluationSettings:
    groups: tuple[ExperimentGroup, ...]
    controls: Mapping[str, bool]
    datasets: Mapping[str, Mapping[str, Any]]
    deterministic: Mapping[str, Sequence[str]]
    agentic: Mapping[str, Any]
    config_path: Path


def _validate_selection(values: list[Any], allowed: Sequence[str], label: str) -> None:
    if not values or any(
        type(value) is not str or value not in allowed for value in values
    ):
        raise ConfigError(f"{label} must be a non-empty selection of supported names")
    if len(set(values)) != len(values):
        raise ConfigError(f"{label} must not contain duplicate names")


def load_evaluation(
    config_path: Optional[str | Path] = None,
    *,
    environ: Optional[Mapping[str, str]] = None,
    project_root: Optional[Path] = None,
) -> EvaluationSettings:
    root = (project_root or PROJECT_ROOT).resolve()
    env = _environment(environ)
    selected = (
        config_path
        or env.get("CITELODE_EVALUATION_CONFIG")
        or "configs/evaluation.toml"
    )
    path = _path(selected, root)
    values = copy.deepcopy(_EVALUATION_DEFAULTS)
    _merge_table(values, _read_config(path), _EVALUATION_DEFAULTS, "")
    _validate_selection(values["groups"], tuple(_GROUPS), "groups")
    for key in ("controls", "datasets"):
        if values[key] != _EVALUATION_DEFAULTS[key]:
            raise ConfigError(
                f"{key} conflicts with the controlled evaluation protocol"
            )
    for key, allowed in _EVALUATION_DEFAULTS["deterministic"].items():
        _validate_selection(
            values["deterministic"][key], allowed, f"deterministic.{key}"
        )
    agentic = values["agentic"]
    for key, value in agentic.items():
        if key != "audit_policy" and value <= 0:
            raise ConfigError(f"agentic.{key} must be positive")
    for dataset in ("litsearch", "live"):
        if agentic[f"{dataset}_initial_questions"] > agentic[f"{dataset}_target_max"]:
            raise ConfigError(f"agentic.{dataset}_initial_questions exceeds target_max")
    if agentic["audit_policy"] != _EVALUATION_DEFAULTS["agentic"]["audit_policy"]:
        raise ConfigError("agentic.audit_policy is not supported")
    return EvaluationSettings(
        groups=tuple(experiment_group(name) for name in values["groups"]),
        controls=values["controls"],
        datasets=values["datasets"],
        deterministic=values["deterministic"],
        agentic=agentic,
        config_path=path,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate shared configuration; no backend is run."
    )
    parser.add_argument("--snapshot-dir")
    parser.add_argument("--target-paper-id")
    parser.add_argument("--cutoff-date")
    parser.add_argument("--config")
    parser.add_argument("--evaluation-config")
    parser.add_argument("--group", choices=tuple(_GROUPS))
    parser.add_argument("--backend", default=None)
    parser.add_argument("--section-weighting", choices=("on", "off"), default=None)
    args = parser.parse_args(argv)
    try:
        evaluation = load_evaluation(args.evaluation_config)
        if args.group and args.group not in {group.name for group in evaluation.groups}:
            raise ConfigError(
                "Selected group is not enabled in the evaluation configuration"
            )
        settings = load_settings(
            args.config,
            group=args.group,
            overrides={
                "backend.mode": args.backend,
                "backend.snapshot_dir": args.snapshot_dir,
                "backend.target_paper_id": args.target_paper_id,
                "backend.cutoff_date": args.cutoff_date,
                "evidence.section_weighting": (
                    None
                    if args.section_weighting is None
                    else args.section_weighting == "on"
                ),
            },
        )
    except ConfigError as exc:
        parser.error(str(exc))
    print(
        json.dumps(
            {
                "runtime": settings.to_manifest(),
                "evaluation_config_path": str(evaluation.config_path),
                "groups": [group.name for group in evaluation.groups],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
