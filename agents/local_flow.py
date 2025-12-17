"""
Local Flow & Shape Analyst

Analyzes optical flow patterns inside vs outside bounding boxes.
Core discriminator between moving objects and static background.
"""

from dataclasses import dataclass
from typing import Tuple, Optional
import numpy as np

import sys
sys.path.append('..')
from track.long_track import LongTrack


@dataclass
class LocalFlowAnalysis:
    """Result of local flow analysis for a track."""
    track_id: int
    bbox_flow_magnitude: float = 0.0
    neighbor_flow_magnitude: float = 0.0
    flow_magnitude_ratio: float = 1.0
    flow_direction_diff: float = 0.0
    internal_motion_energy: float = 0.0
    flow_anomaly_score: float = 0.0
    
    def to_dict(self) -> dict:
        return {
            "bbox_flow_magnitude": round(self.bbox_flow_magnitude, 3),
            "neighbor_flow_magnitude": round(self.neighbor_flow_magnitude, 3),
            "flow_magnitude_ratio": round(self.flow_magnitude_ratio, 3),
            "flow_direction_diff": round(self.flow_direction_diff, 2),
            "internal_motion_energy": round(self.internal_motion_energy, 3),
            "flow_anomaly_score": round(self.flow_anomaly_score, 3),
        }


class LocalFlowAnalyst:
    """
    Local Flow & Shape Analyst (Agent 5).
    
    Analyzes optical flow patterns to distinguish moving objects from background.
    
    Theory:
    - Static objects: flow inside bbox matches flow in surrounding area
    - Moving objects: flow inside bbox differs from surroundings
    
    Key metrics:
    - Flow magnitude ratio: |F_inside| / |F_outside|
    - Flow direction difference: angle between F_inside and F_outside
    - Internal motion energy: variance of flow inside bbox
    
    Args:
        flow_neighborhood: Pixel margin for neighbor analysis
        verbose: Enable debug logging
    """
    
    def __init__(self, flow_neighborhood: int = 30, verbose: bool = False):
        self.flow_neighborhood = flow_neighborhood
        self.verbose = verbose
    
    def analyze_track(
        self, 
        track: LongTrack, 
        flow: Optional[np.ndarray],
        img_shape: Tuple[int, int]
    ) -> LocalFlowAnalysis:
        """
        Analyze optical flow in and around track's bounding box.
        
        Args:
            track: LongTrack with current bbox
            flow: Optical flow field [H, W, 2]
            img_shape: (height, width) of the frame
        
        Returns:
            LocalFlowAnalysis with anomaly score
        """
        analysis = LocalFlowAnalysis(track_id=track.track_id)
        
        if flow is None or track.length < 2:
            return analysis
        
        bbox = track.get_last_bbox()
        if bbox is None:
            return analysis
        
        h, w = img_shape
        x1, y1, x2, y2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
        
        # Clamp to image bounds
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        
        if x2 <= x1 or y2 <= y1:
            return analysis
        
        # 1. Flow inside bbox
        flow_inside = flow[y1:y2, x1:x2]
        if flow_inside.size > 0:
            mag_inside = np.sqrt(flow_inside[..., 0]**2 + flow_inside[..., 1]**2)
            analysis.bbox_flow_magnitude = float(np.mean(mag_inside))
            mean_flow_inside = np.mean(flow_inside, axis=(0, 1))
        else:
            return analysis
        
        # 2. Flow in neighborhood (expanded region)
        nb = self.flow_neighborhood
        nx1, ny1 = max(0, x1 - nb), max(0, y1 - nb)
        nx2, ny2 = min(w, x2 + nb), min(h, y2 + nb)
        
        flow_neighborhood = flow[ny1:ny2, nx1:nx2]
        
        # Mask out the bbox region
        mask = np.ones((ny2 - ny1, nx2 - nx1), dtype=bool)
        rel_x1, rel_y1 = x1 - nx1, y1 - ny1
        rel_x2, rel_y2 = x2 - nx1, y2 - ny1
        rel_x1 = max(0, min(mask.shape[1], rel_x1))
        rel_y1 = max(0, min(mask.shape[0], rel_y1))
        rel_x2 = max(0, min(mask.shape[1], rel_x2))
        rel_y2 = max(0, min(mask.shape[0], rel_y2))
        mask[rel_y1:rel_y2, rel_x1:rel_x2] = False
        
        if np.sum(mask) > 0 and flow_neighborhood.shape[0] > 0:
            flow_x = flow_neighborhood[..., 0][mask]
            flow_y = flow_neighborhood[..., 1][mask]
            mag_outside = np.sqrt(flow_x**2 + flow_y**2)
            analysis.neighbor_flow_magnitude = float(np.mean(mag_outside)) if len(mag_outside) > 0 else 0.0
            
            if len(flow_x) > 0:
                mean_flow_outside = np.array([np.mean(flow_x), np.mean(flow_y)])
            else:
                mean_flow_outside = np.array([0.0, 0.0])
            
            # 3. Flow magnitude ratio
            if analysis.neighbor_flow_magnitude > 0.1:
                analysis.flow_magnitude_ratio = (
                    analysis.bbox_flow_magnitude / analysis.neighbor_flow_magnitude
                )
            
            # 4. Flow direction difference
            if np.linalg.norm(mean_flow_inside) > 0.1 and np.linalg.norm(mean_flow_outside) > 0.1:
                cos_angle = np.dot(mean_flow_inside, mean_flow_outside) / (
                    np.linalg.norm(mean_flow_inside) * np.linalg.norm(mean_flow_outside)
                )
                cos_angle = np.clip(cos_angle, -1, 1)
                analysis.flow_direction_diff = float(np.degrees(np.arccos(cos_angle)))
        
        # 5. Internal motion energy (variance of flow inside bbox)
        if flow_inside.size > 0:
            flow_var = np.var(flow_inside)
            analysis.internal_motion_energy = float(flow_var)
        
        # 6. Compute flow anomaly score
        ratio_score = abs(analysis.flow_magnitude_ratio - 1.0)
        dir_score = min(1.0, analysis.flow_direction_diff / 45.0)
        energy_score = min(1.0, analysis.internal_motion_energy / 10.0)
        
        analysis.flow_anomaly_score = 0.4 * ratio_score + 0.4 * dir_score + 0.2 * energy_score
        
        return analysis
