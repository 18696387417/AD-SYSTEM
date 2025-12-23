from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional

import yaml


@dataclass
class ModelEntry:
    """
    Configuration for a single anomaly detection model.

    Attributes:
        model_id: Stable identifier used in API requests.
        display_name: Human readable name for UI.
        implementation: The service class key to instantiate (e.g. "pni").
        checkpoint_path: Path to the saved model weights.
        embedding_dir: Directory that contains FAISS indices and aux files.
        device: Optional torch device override ("cuda", "cpu", or CUDA index).
    """

    model_id: str
    display_name: str
    implementation: str
    checkpoint_path: Optional[Path]
    embedding_dir: Optional[Path]
    device: Optional[str] = None
    extra: Dict[str, str] = field(default_factory=dict)


@dataclass
class ApplicationConfig:
    """
    Aggregated application configuration loaded from YAML.
    """

    models: Dict[str, ModelEntry]


def _load_yaml(path: Path) -> Dict:
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def load_app_config(config_path: Path) -> ApplicationConfig:
    """
    Parse a YAML config file into an ApplicationConfig instance.
    """

    raw = _load_yaml(config_path)
    models_section = raw.get("models", {})
    models: Dict[str, ModelEntry] = {}
    base_dir = config_path.parent

    for model_id, entry in models_section.items():
        # Handle optional checkpoint_path and embedding_dir for models like CLIP
        checkpoint_path_str = entry.get("checkpoint_path")
        embedding_dir_str = entry.get("embedding_dir")
        
        checkpoint = None
        if checkpoint_path_str:
            checkpoint = (base_dir / Path(checkpoint_path_str).expanduser()).resolve()
        
        embedding_dir = None
        if embedding_dir_str:
            embedding_dir = (base_dir / Path(embedding_dir_str).expanduser()).resolve()
        
        models[model_id] = ModelEntry(
            model_id=model_id,
            display_name=entry.get("display_name", model_id),
            implementation=entry.get("implementation", "pni"),
            checkpoint_path=checkpoint,
            embedding_dir=embedding_dir,
            device=entry.get("device"),
            extra=entry.get("extra", {}),
        )

    if not models:
        raise ValueError(f"No models defined in config file {config_path}")

    return ApplicationConfig(models=models)


def get_default_config_path() -> Path:
    """
    Provide the default configuration path, respecting APP_CONFIG environment override.
    """

    override = os.getenv("APP_CONFIG")
    if override:
        return Path(override).expanduser()
    return Path(__file__).resolve().parent.parent / "models.yaml"
