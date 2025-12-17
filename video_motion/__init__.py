"""
Video Motion Analysis Module

Analyzes camera/video motion patterns: pan, tilt, zoom, forward movement.
Outputs annotated video and motion graphs.
"""

from .analyzer import VideoMotionAnalyzer
from .report import VideoMotionReport, MotionFrame
from .visualizer import VideoMotionVisualizer

__all__ = [
    "VideoMotionAnalyzer",
    "VideoMotionReport",
    "MotionFrame",
    "VideoMotionVisualizer",
]
