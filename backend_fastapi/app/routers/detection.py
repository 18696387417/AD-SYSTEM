from __future__ import annotations

from typing import Any, Dict

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from fastapi import status

from ..services.registry import ModelRegistry, get_model_registry


router = APIRouter(prefix="/api", tags=["detection"])


def _default_model_id(registry: ModelRegistry) -> str:
    for entry in registry.list_models():
        return entry.model_id
    raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="No models configured")


@router.get("/models")
def list_models(registry: ModelRegistry = Depends(get_model_registry)) -> Dict[str, Any]:
    """
    Return metadata for available anomaly detection models.
    """

    models = [
        {
            "model_id": entry.model_id,
            "display_name": entry.display_name,
            "implementation": entry.implementation,
        }
        for entry in registry.list_models()
    ]
    return {"models": models}


@router.post("/detect")
async def detect_anomaly(
    file: UploadFile = File(...),
    model_id: str | None = None,
    registry: ModelRegistry = Depends(get_model_registry),
):
    """
    Run anomaly detection with the selected model.
    """

    contents = await file.read()
    if not contents:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded file is empty")

    selected_model = model_id or _default_model_id(registry)
    detector = registry.get_detector(selected_model)

    result = detector.predict(contents)
    return result
