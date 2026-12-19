"""Chargement de la configuration : YAML + surcharges par variables d'environnement."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

ENV_PREFIX = "FRESQUE_"
DEFAULT_PATHS = ("config.local.yaml", "config.example.yaml")


@dataclass
class CoordinatorConfig:
    host: str = "0.0.0.0"
    port: int = 8420


@dataclass
class WorkerEntry:
    name: str
    url: str
    shared: bool = False
    roles: list[str] = field(default_factory=list)


@dataclass
class Config:
    coordinator: CoordinatorConfig = field(default_factory=CoordinatorConfig)
    models_path: Path = Path("./models")
    # Dossiers supplémentaires, par ex. le dossier `models` d'une installation ComfyUI.
    models_extra_paths: list[Path] = field(default_factory=list)
    outputs_path: Path = Path("./outputs")
    cache_path: Path = Path("./cache")
    workflows_path: Path = Path("./workflows")
    inputs_path: Path = Path("./inputs")  # images envoyées (références)
    training_path: Path = Path("./training")  # projets d'entraînement de LoRA
    workers: list[WorkerEntry] = field(default_factory=list)
    update_check: bool = True  # chercher une nouvelle version sur GitHub


def _apply_env(raw: dict[str, Any], environ: dict[str, str]) -> None:
    """Surcharge les valeurs scalaires de premier niveau de section (FRESQUE_SECTION_CLE)."""
    for section, values in raw.items():
        if not isinstance(values, dict):
            continue
        for key, current in values.items():
            env_key = f"{ENV_PREFIX}{section}_{key}".upper()
            if env_key not in environ:
                continue
            value: Any = environ[env_key]
            if isinstance(current, bool):
                value = value.lower() in ("1", "true", "yes", "on")
            elif isinstance(current, int):
                value = int(value)
            values[key] = value


def load_config(path: str | Path | None = None, environ: dict[str, str] | None = None) -> Config:
    """Charge `path`, sinon config.local.yaml, sinon config.example.yaml, sinon les défauts."""
    environ = dict(os.environ) if environ is None else environ
    candidates = [Path(path)] if path else [Path(p) for p in DEFAULT_PATHS]
    raw: dict[str, Any] = {}
    for candidate in candidates:
        if candidate.is_file():
            raw = yaml.safe_load(candidate.read_text(encoding="utf-8")) or {}
            break
    else:
        if path:
            raise FileNotFoundError(path)

    # Les défauts sont injectés avant les surcharges pour que FRESQUE_* s'applique
    # même aux clés absentes du fichier.
    raw["coordinator"] = {**asdict(CoordinatorConfig()), **(raw.get("coordinator") or {})}
    raw["models"] = {"path": "./models", "extra_paths": [], **(raw.get("models") or {})}
    raw["outputs"] = {"path": "./outputs", **(raw.get("outputs") or {})}
    raw["cache"] = {"path": "./cache", **(raw.get("cache") or {})}
    raw["workflows"] = {"path": "./workflows", **(raw.get("workflows") or {})}
    raw["inputs"] = {"path": "./inputs", **(raw.get("inputs") or {})}
    raw["training"] = {"path": "./training", **(raw.get("training") or {})}
    raw["update"] = {"check": True, **(raw.get("update") or {})}
    _apply_env(raw, environ)

    return Config(
        coordinator=CoordinatorConfig(**raw["coordinator"]),
        models_path=Path(raw["models"].get("path", "./models")),
        models_extra_paths=[Path(p) for p in raw["models"].get("extra_paths") or []],
        outputs_path=Path(raw["outputs"]["path"]),
        cache_path=Path(raw["cache"]["path"]),
        workflows_path=Path(raw["workflows"]["path"]),
        inputs_path=Path(raw["inputs"]["path"]),
        training_path=Path(raw["training"]["path"]),
        workers=[WorkerEntry(**w) for w in raw.get("workers") or []],
        update_check=bool(raw["update"]["check"]),
    )
