"""
Temporal Analyst

Analyzes motion consistency over long time windows.
Detects micro-discontinuities and curvature changes.
"""

from dataclasses import dataclass, field
from collections import deque
from typing import List, Tuple
import numpy as np

import sys
sys.path.append('..')
from track.long_track import LongTrack


@dataclass
class TemporalAnalysis:
    """Result of temporal analysis for a track."""
    track_id: int
    trajectory_length: int = 0
    curvature_changes: List[float] = field(default_factory=list)
    size_variation: List[float] = field(default_factory=list)
    size_zoom_correlation: float = 0.0
    micro_discontinuity_count: int = 0
    temporal_anomaly_score: float = 0.0
    
    def to_dict(self) -> dict:
        return {
            "trajectory_length": self.trajectory_length,
            "size_zoom_correlation": round(self.size_zoom_correlation, 3),
            "micro_discontinuity_count": self.micro_discontinuity_count,
            "temporal_anomaly_score": round(self.temporal_anomaly_score, 3),
        }


class TemporalAnalyst:
    """
    Temporal Analyst (Agent 4).
    
    Analyzes motion consistency over long time windows to detect
    anomalies that indicate independent motion.
    
    Theory:
    - Static objects: smooth trajectories, size changes match zoom
    - Moving objects: may have curvature changes, size independent of zoom
    
    Args:
        window_size: Analysis window in frames
        verbose: Enable debug logging
    """
    
    def __init__(self, window_size: int = 60, verbose: bool = False):
        self.window_size = window_size
        self.verbose = verbose
        
        # Camera zoom history
        self.zoom_history: deque = deque(maxlen=window_size)
    
    def update_zoom(self, zoom_factor: float):
        """
        Update camera zoom factor.
        
        Args:
            zoom_factor: Estimated zoom from camera motion
        """
        self.zoom_history.append(zoom_factor)
    
    def analyze_track(self, track: LongTrack) -> TemporalAnalysis:
        """
        Analyze temporal consistency of a track.
        
        Args:
            track: LongTrack with history
        
        Returns:
            TemporalAnalysis with anomaly score
        """
        analysis = TemporalAnalysis(track_id=track.track_id)
        analysis.trajectory_length = track.length
        
        if track.length < 10:
            return analysis
        
        centers = list(track.center_history)[-self.window_size:]
        sizes = list(track.size_history)[-self.window_size:]
        
        # 1. Curvature analysis
        curvatures = self._compute_curvature(centers)
        analysis.curvature_changes = curvatures
        
        # 2. Size variation analysis
        size_vars = []
        for i in range(1, len(sizes)):
            prev_area = sizes[i-1][1] * sizes[i-1][2]
            curr_area = sizes[i][1] * sizes[i][2]
            if prev_area > 0:
                var = abs(curr_area - prev_area) / prev_area
                size_vars.append(var)
        
        analysis.size_variation = size_vars
        
        # 3. Size-zoom correlation
        if len(sizes) > 5 and len(self.zoom_history) > 5:
            size_ratios = []
            for i in range(1, min(len(sizes), len(self.zoom_history))):
                prev_area = sizes[i-1][1] * sizes[i-1][2]
                curr_area = sizes[i][1] * sizes[i][2]
                if prev_area > 0:
                    size_ratios.append(curr_area / prev_area)
            
            zoom_ratios = list(self.zoom_history)[:len(size_ratios)]
            
            if len(size_ratios) > 3 and len(zoom_ratios) > 3:
                corr = np.corrcoef(size_ratios, zoom_ratios)[0, 1]
                if not np.isnan(corr):
                    analysis.size_zoom_correlation = float(corr)
        
        # 4. Micro-discontinuity detection
        if len(curvatures) > 3:
            mean_curv = np.mean(curvatures)
            std_curv = np.std(curvatures)
            if std_curv > 0:
                discontinuities = sum(
                    1 for c in curvatures if abs(c - mean_curv) > 2 * std_curv
                )
                analysis.micro_discontinuity_count = discontinuities
        
        # 5. Compute temporal anomaly score
        disc_score = min(1.0, analysis.micro_discontinuity_count / 5.0)
        corr_score = 1.0 - max(0, analysis.size_zoom_correlation)
        
        analysis.temporal_anomaly_score = 0.5 * disc_score + 0.5 * corr_score
        
        return analysis
    
    def _compute_curvature(self, centers: List[Tuple[int, float, float]]) -> List[float]:
        """Compute trajectory curvature."""
        curvatures = []
        
        if len(centers) < 3:
            return curvatures
        
        for i in range(1, len(centers) - 1):
            p1 = np.array([centers[i-1][1], centers[i-1][2]])
            p2 = np.array([centers[i][1], centers[i][2]])
            p3 = np.array([centers[i+1][1], centers[i+1][2]])
            
            v1 = p2 - p1
            v2 = p3 - p2
            
            cross = v1[0] * v2[1] - v1[1] * v2[0]
            dot = np.dot(v1, v2)
            
            angle = np.arctan2(cross, dot)
            curvatures.append(abs(angle))
        
        return curvatures
    
    def reset(self):
        """Reset analyst state."""
        self.zoom_history.clear()
