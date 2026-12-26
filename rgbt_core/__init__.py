"""Core library modules for rgbt-reliability."""

from .gate_supervision import GatedDetectionLoss
from .registration import CoarseRGBTRegistrar, RegistrationResult
from .tracker import UncertaintyAwareRGBTTracker

__all__ = [
    "CoarseRGBTRegistrar",
    "GatedDetectionLoss",
    "RegistrationResult",
    "UncertaintyAwareRGBTTracker",
]
