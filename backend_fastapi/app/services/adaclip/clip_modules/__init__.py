"""AdaCLIP module initialization."""

from .adaclip import AdaCLIP
from .trainer import AdaCLIP_Trainer
from .custom_clip import create_model_and_transforms

__all__ = ["AdaCLIP", "AdaCLIP_Trainer", "create_model_and_transforms"]
