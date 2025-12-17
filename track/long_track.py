"""
LongTrack - Track History Storage

Generic track representation for storing motion history.
Not coupled to any specific tracker implementation.
"""

from dataclasses import dataclass, field
from collections import deque
from typing import Optional, Tuple, List
import numpy as np


@dataclass
class LongTrack:
    """
    Long-term track history for motion analysis.
    
    Stores position, velocity, and acceleration history for temporal analysis.
    This is a generic representation that can be populated from any tracker.
    
    Attributes:
        track_id: Unique identifier for this track
        bbox_history: Deque of (frame_id, bbox) tuples
        center_history: Deque of (frame_id, cx, cy) tuples
        size_history: Deque of (frame_id, width, height) tuples
        velocity_history: Deque of (frame_id, vx, vy) tuples
        acceleration_history: Deque of (frame_id, ax, ay) tuples
        hits: Number of successful associations
        time_since_update: Frames since last update
    """
    track_id: int
    bbox_history: deque = field(default_factory=lambda: deque(maxlen=120))
    center_history: deque = field(default_factory=lambda: deque(maxlen=120))
    size_history: deque = field(default_factory=lambda: deque(maxlen=120))
    velocity_history: deque = field(default_factory=lambda: deque(maxlen=60))
    acceleration_history: deque = field(default_factory=lambda: deque(maxlen=60))
    
    hits: int = 0
    time_since_update: int = 0
    
    def add_detection(self, frame_id: int, bbox: np.ndarray):
        """
        Add a new detection to this track's history.
        
        Args:
            frame_id: Current frame number
            bbox: Bounding box [x1, y1, x2, y2]
        """
        cx = (bbox[0] + bbox[2]) / 2
        cy = (bbox[1] + bbox[3]) / 2
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]
        
        self.bbox_history.append((frame_id, bbox.copy()))
        self.center_history.append((frame_id, cx, cy))
        self.size_history.append((frame_id, w, h))
        
        # Compute velocity if we have history
        if len(self.center_history) >= 2:
            prev = self.center_history[-2]
            curr = self.center_history[-1]
            vx = curr[1] - prev[1]
            vy = curr[2] - prev[2]
            self.velocity_history.append((frame_id, vx, vy))
            
            # Compute acceleration if we have velocity history
            if len(self.velocity_history) >= 2:
                pv = self.velocity_history[-2]
                cv = self.velocity_history[-1]
                ax = cv[1] - pv[1]
                ay = cv[2] - pv[2]
                self.acceleration_history.append((frame_id, ax, ay))
        
        self.hits += 1
        self.time_since_update = 0
    
    @property
    def length(self) -> int:
        """Number of detections in this track's history."""
        return len(self.bbox_history)
    
    def get_last_bbox(self) -> Optional[np.ndarray]:
        """Get the most recent bounding box."""
        if self.bbox_history:
            return self.bbox_history[-1][1]
        return None
    
    def get_last_center(self) -> Optional[Tuple[float, float]]:
        """Get the most recent center position."""
        if self.center_history:
            entry = self.center_history[-1]
            return (entry[1], entry[2])
        return None
    
    def get_velocity_history(self, n: int = 30) -> List[Tuple[float, float]]:
        """Get last N velocity vectors."""
        return [(v[1], v[2]) for v in list(self.velocity_history)[-n:]]
    
    def mark_missed(self):
        """Mark this track as not updated in current frame."""
        self.time_since_update += 1
