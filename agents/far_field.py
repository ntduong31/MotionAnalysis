"""
Far-Field Geometry Analyst

Uses distant background (sky, horizon) as a reference for camera rotation.
Objects at infinity only experience rotation + zoom, no parallax.
"""

from dataclasses import dataclass, field
from collections import deque
from typing import List, Optional, Tuple
import numpy as np
import cv2

import sys
sys.path.append('..')
from track.long_track import LongTrack


@dataclass
class FarFieldAnalysis:
    """Result of far-field analysis for a track."""
    track_id: int
    far_field_available: bool = False
    far_field_residuals: List[float] = field(default_factory=list)
    cumulative_drift: float = 0.0
    far_field_consistency: float = 0.0
    
    def to_dict(self) -> dict:
        return {
            "far_field_available": self.far_field_available,
            "cumulative_drift": round(self.cumulative_drift, 2),
            "far_field_consistency": round(self.far_field_consistency, 3),
        }


class FarFieldAnalyst:
    """
    Far-Field Geometry Analyst (Agent 3).
    
    Uses the far-field region (sky, distant horizon) as a rotation reference.
    Far-field features only experience rotation + zoom from camera motion,
    with no parallax effects.
    
    Theory:
    - Static objects: trajectory perfectly predicted by far-field homography
    - Moving objects: drift away from far-field prediction
    
    Args:
        sky_ratio: Fraction of frame height to use as far-field (0.2 = top 20%)
        verbose: Enable debug logging
    """
    
    def __init__(self, sky_ratio: float = 0.2, verbose: bool = False):
        self.sky_ratio = sky_ratio
        self.verbose = verbose
        
        # Feature detector
        self.orb = cv2.ORB_create(nfeatures=500)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        
        self.prev_gray: Optional[np.ndarray] = None
        
        # Far-field homography history
        self.ff_homography_history: deque = deque(maxlen=60)
    
    def _extract_far_field_region(self, gray: np.ndarray) -> np.ndarray:
        """Extract far-field region (top portion of frame)."""
        h = gray.shape[0]
        sky_height = int(h * self.sky_ratio)
        return gray[:sky_height, :]
    
    def _estimate_far_field_homography(
        self, 
        prev_gray: np.ndarray, 
        curr_gray: np.ndarray
    ) -> Optional[np.ndarray]:
        """Estimate homography from far-field region only."""
        prev_ff = self._extract_far_field_region(prev_gray)
        curr_ff = self._extract_far_field_region(curr_gray)
        
        kp1, des1 = self.orb.detectAndCompute(prev_ff, None)
        kp2, des2 = self.orb.detectAndCompute(curr_ff, None)
        
        if des1 is None or des2 is None or len(kp1) < 8 or len(kp2) < 8:
            return None
        
        try:
            matches = self.bf.match(des1, des2)
        except cv2.error:
            return None
        
        if len(matches) < 8:
            return None
        
        matches = sorted(matches, key=lambda x: x.distance)[:50]
        
        pts1 = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
        pts2 = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
        
        H, mask = cv2.findHomography(pts1, pts2, cv2.RANSAC, 3.0)
        
        return H
    
    def update(self, gray: np.ndarray, frame_id: int):
        """
        Update far-field analysis with new frame.
        
        Args:
            gray: Grayscale frame
            frame_id: Current frame number
        """
        if self.prev_gray is not None:
            H = self._estimate_far_field_homography(self.prev_gray, gray)
            if H is not None:
                self.ff_homography_history.append((frame_id, H))
        
        self.prev_gray = gray.copy()
    
    def analyze_track(self, track: LongTrack) -> FarFieldAnalysis:
        """
        Check if track matches far-field motion model.
        
        Static objects will have zero drift from far-field prediction.
        Moving objects will accumulate drift over time.
        
        Args:
            track: LongTrack with center history
        
        Returns:
            FarFieldAnalysis with consistency score
        """
        analysis = FarFieldAnalysis(track_id=track.track_id)
        
        if len(self.ff_homography_history) < 5 or track.length < 5:
            analysis.far_field_available = False
            return analysis
        
        analysis.far_field_available = True
        
        centers = list(track.center_history)[-30:]
        
        cumulative_drift = 0.0
        residuals = []
        
        for i in range(1, len(centers)):
            prev_fid, prev_cx, prev_cy = centers[i-1]
            curr_fid, curr_cx, curr_cy = centers[i]
            
            # Find far-field H for this frame
            H = None
            for fid, h in self.ff_homography_history:
                if fid == curr_fid:
                    H = h
                    break
            
            if H is not None:
                # Predict position using far-field H
                pt = np.array([[prev_cx, prev_cy, 1.0]]).T
                pt_pred = H @ pt
                if pt_pred[2, 0] != 0:
                    pred_cx = pt_pred[0, 0] / pt_pred[2, 0]
                    pred_cy = pt_pred[1, 0] / pt_pred[2, 0]
                    
                    res = np.sqrt((curr_cx - pred_cx)**2 + (curr_cy - pred_cy)**2)
                    residuals.append(res)
                    cumulative_drift += res
        
        if residuals:
            analysis.far_field_residuals = residuals
            analysis.cumulative_drift = cumulative_drift
            
            mean_res = np.mean(residuals)
            analysis.far_field_consistency = 1.0 / (1.0 + mean_res / 10.0)
        
        return analysis
    
    def reset(self):
        """Reset analyst state."""
        self.prev_gray = None
        self.ff_homography_history.clear()
