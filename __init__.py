"""
Motion Analysis Library

A detector-agnostic, hardware-neutral motion analysis engine.
"""

from motion_core import MotionAnalyzer, MotionVerdict, MotionClassification, MotionConfig

__version__ = "1.0.0"
__all__ = [
    "MotionAnalyzer",
    "MotionVerdict",
    "MotionClassification", 
    "MotionConfig",
]
