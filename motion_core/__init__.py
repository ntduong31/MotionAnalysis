"""
Motion Analysis Library - Core Public API

A detector-agnostic, hardware-neutral motion analysis engine for computer vision pipelines.
"""

from .analyzer import MotionAnalyzer
from .verdict import MotionVerdict, MotionClassification
from .config import MotionConfig

__version__ = "1.0.0"
__all__ = [
    "MotionAnalyzer",
    "MotionVerdict", 
    "MotionClassification",
    "MotionConfig",
]
