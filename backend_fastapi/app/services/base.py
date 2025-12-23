from __future__ import annotations

import abc
from typing import Dict, Protocol


class DetectionResult(Dict[str, object]):
    """
    Typed alias for detection responses.
    """


class AnomalyDetector(Protocol):
    """
    Protocol defining required interface for detectors.
    """

    model_id: str
    display_name: str

    def predict(self, image_bytes: bytes) -> DetectionResult:
        ...


class AnomalyDetectorFactory(abc.ABC):
    """
    Base class for factories that create detector instances.
    """

    @abc.abstractmethod
    def create(self, *, model_id: str, display_name: str, **kwargs) -> AnomalyDetector:
        raise NotImplementedError
