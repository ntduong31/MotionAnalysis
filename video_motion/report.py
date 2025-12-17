"""
Video Motion Report Data Structures

Holds all motion data for a video.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
import numpy as np


@dataclass
class MotionFrame:
    """
    Motion data for a single frame.
    
    Attributes:
        frame_id: Frame number (0-indexed)
        timestamp: Time in seconds
        
        Pan: Horizontal camera rotation (left = negative, right = positive)
        pan_deg: Pan angle in degrees
        pan_speed: Pan speed in degrees/second
        
        Tilt: Vertical camera rotation (down = negative, up = positive)
        tilt_deg: Tilt angle in degrees
        tilt_speed: Tilt speed in degrees/second
        
        Zoom: Camera zoom (in = positive, out = negative)
        zoom_factor: Cumulative zoom factor (1.0 = no change)
        zoom_speed: Zoom rate per second
        
        Forward: Camera forward/backward movement (forward = positive)
        forward_motion: Estimated forward motion (normalized)
        
        Translation: Raw pixel translation
        translation_x: Horizontal translation (pixels)
        translation_y: Vertical translation (pixels)
        
        Quality:
        confidence: Motion estimation confidence [0, 1]
        num_features: Number of features used for estimation
    """
    frame_id: int
    timestamp: float = 0.0
    
    # Pan (left/right rotation)
    pan_deg: float = 0.0
    pan_speed: float = 0.0
    
    # Tilt (up/down rotation)
    tilt_deg: float = 0.0
    tilt_speed: float = 0.0
    
    # Zoom
    zoom_factor: float = 1.0
    zoom_speed: float = 0.0
    
    # Forward/backward
    forward_motion: float = 0.0
    
    # Raw translation (pixels)
    translation_x: float = 0.0
    translation_y: float = 0.0
    
    # Quality indicators
    confidence: float = 1.0
    num_features: int = 0
    
    # Rotation (for tilt detection)
    rotation_deg: float = 0.0
    
    def to_dict(self) -> Dict:
        return {
            "frame_id": self.frame_id,
            "timestamp": round(self.timestamp, 3),
            "pan_deg": round(self.pan_deg, 2),
            "pan_speed": round(self.pan_speed, 2),
            "tilt_deg": round(self.tilt_deg, 2),
            "tilt_speed": round(self.tilt_speed, 2),
            "zoom_factor": round(self.zoom_factor, 4),
            "zoom_speed": round(self.zoom_speed, 4),
            "forward_motion": round(self.forward_motion, 3),
            "rotation_deg": round(self.rotation_deg, 2),
            "confidence": round(self.confidence, 2),
        }


@dataclass
class VideoMotionReport:
    """
    Complete motion analysis report for a video.
    
    Attributes:
        video_path: Source video path
        fps: Video frame rate
        total_frames: Total number of frames
        duration: Video duration in seconds
        resolution: (width, height)
        
        frames: List of per-frame motion data
        
        Summary statistics:
        total_pan: Cumulative pan angle
        total_tilt: Cumulative tilt angle
        total_zoom: Final zoom factor
        dominant_motion: Primary motion type detected
    """
    video_path: str = ""
    fps: float = 30.0
    total_frames: int = 0
    duration: float = 0.0
    resolution: Tuple[int, int] = (0, 0)
    
    # Per-frame data
    frames: List[MotionFrame] = field(default_factory=list)
    
    # Summary statistics
    total_pan: float = 0.0
    total_tilt: float = 0.0
    total_zoom: float = 1.0
    avg_forward: float = 0.0
    
    dominant_motion: str = "STATIC"  # PAN, TILT, ZOOM, FORWARD, MIXED, STATIC
    motion_intensity: float = 0.0  # 0 = static, 1 = very dynamic
    
    def add_frame(self, frame: MotionFrame):
        """Add a frame to the report."""
        self.frames.append(frame)
    
    def compute_summary(self):
        """Compute summary statistics from frame data."""
        if not self.frames:
            return
        
        self.total_frames = len(self.frames)
        self.duration = self.total_frames / self.fps if self.fps > 0 else 0
        
        # Cumulative values
        self.total_pan = sum(f.pan_deg for f in self.frames)
        self.total_tilt = sum(f.tilt_deg for f in self.frames)
        
        # Final zoom
        self.total_zoom = 1.0
        for f in self.frames:
            self.total_zoom *= f.zoom_factor
        
        # Average forward motion
        self.avg_forward = np.mean([f.forward_motion for f in self.frames])
        
        # Determine dominant motion
        abs_pan = abs(self.total_pan)
        abs_tilt = abs(self.total_tilt)
        abs_zoom = abs(self.total_zoom - 1.0)
        abs_forward = abs(self.avg_forward)
        
        max_motion = max(abs_pan, abs_tilt, abs_zoom * 100, abs_forward * 100)
        
        if max_motion < 5:  # Threshold for "static"
            self.dominant_motion = "STATIC"
        elif abs_pan == max_motion:
            self.dominant_motion = "PAN_RIGHT" if self.total_pan > 0 else "PAN_LEFT"
        elif abs_tilt == max_motion:
            self.dominant_motion = "TILT_UP" if self.total_tilt > 0 else "TILT_DOWN"
        elif abs_zoom * 100 == max_motion:
            self.dominant_motion = "ZOOM_IN" if self.total_zoom > 1 else "ZOOM_OUT"
        else:
            self.dominant_motion = "FORWARD" if self.avg_forward > 0 else "BACKWARD"
        
        # Motion intensity (normalized)
        self.motion_intensity = min(1.0, max_motion / 100.0)
    
    def get_time_series(self) -> Dict[str, List[float]]:
        """Get time series data for plotting."""
        return {
            "timestamp": [f.timestamp for f in self.frames],
            "pan": [f.pan_deg for f in self.frames],
            "tilt": [f.tilt_deg for f in self.frames],
            "zoom": [f.zoom_factor for f in self.frames],
            "forward": [f.forward_motion for f in self.frames],
            "rotation": [f.rotation_deg for f in self.frames],
        }
    
    def to_dict(self) -> Dict:
        return {
            "video_path": self.video_path,
            "fps": self.fps,
            "total_frames": self.total_frames,
            "duration": round(self.duration, 2),
            "resolution": self.resolution,
            "total_pan": round(self.total_pan, 2),
            "total_tilt": round(self.total_tilt, 2),
            "total_zoom": round(self.total_zoom, 4),
            "avg_forward": round(self.avg_forward, 3),
            "dominant_motion": self.dominant_motion,
            "motion_intensity": round(self.motion_intensity, 2),
        }
