from __future__ import annotations

from functools import lru_cache
from typing import Dict, Iterable, List

from fastapi import HTTPException, status

from ..config import ApplicationConfig, ModelEntry, get_default_config_path, load_app_config
from .base import AnomalyDetector
from .pni import PNIDetector
from .adaclip import AdaCLIPDetector


FACTORY_MAP = {
    "pni": PNIDetector,
    "clip": AdaCLIPDetector,  # AdaCLIP detector
}


class ModelRegistry:
    """
    Lazily instantiate anomaly detectors defined in configuration.
    """

    def __init__(self, app_config: ApplicationConfig):
        self.app_config = app_config
        self._instances: Dict[str, AnomalyDetector] = {}

    def _build_detector(self, entry: ModelEntry) -> AnomalyDetector:
        factory = FACTORY_MAP.get(entry.implementation)
        if factory is None:
            raise ValueError(f"Unknown implementation '{entry.implementation}' for model '{entry.model_id}'")
        return factory(
            model_id=entry.model_id,
            display_name=entry.display_name,
            checkpoint_path=entry.checkpoint_path,
            embedding_dir=entry.embedding_dir,
            device=entry.device,
            extra=entry.extra,
        )

    def list_models(self) -> Iterable[ModelEntry]:
        return self.app_config.models.values()

    def get_detector(self, model_id: str) -> AnomalyDetector:
        if model_id not in self.app_config.models:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Model '{model_id}' not found",
            )
        if model_id not in self._instances:
            entry = self.app_config.models[model_id]
            self._instances[model_id] = self._build_detector(entry)
        return self._instances[model_id]


@lru_cache(maxsize=1)
def get_model_registry() -> ModelRegistry:
    config_path = get_default_config_path()
    app_config = load_app_config(config_path)
    return ModelRegistry(app_config)
