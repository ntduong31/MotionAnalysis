"""
Ego-Motion & Inertial Analyst

Analyzes the relationship between object motion and camera motion.
Detects objects that may be moving in sync with the camera.
"""

from dataclasses import dataclass, field
from collections import deque
from typing import Tuple, List, Optional
import numpy as np

import sys
sys.path.append('..')
from track.long_track import LongTrack


@dataclass
class InertialAnalysis:
    """Result of inertial analysis for a track."""
    track_id: int
    camera_velocity_correlation: float = 0.0
    acceleration_deviation: float = 0.0
    jerk_deviation: float = 0.0
    inertial_anomaly_score: float = 0.0
    
    def to_dict(self) -> dict:
        return {
            "camera_velocity_correlation": round(self.camera_velocity_correlation, 3),
            "acceleration_deviation": round(self.acceleration_deviation, 3),
            "jerk_deviation": round(self.jerk_deviation, 3),
            "inertial_anomaly_score": round(self.inertial_anomaly_score, 3),
        }


class EgoMotionAnalyst:
    """
    Ego-Motion & Inertial Analyst (Agent 2).
    
    Analyzes long-term inertial patterns to detect objects moving independently
    from the camera.
    
    Theory:
    - Static objects: velocity perfectly correlates with camera motion
    - Moving objects: have independent acceleration/jerk from self-propulsion
    
    Even if an object matches camera velocity temporarily (e.g., parallel flight),
    its acceleration signature will differ due to having its own power source.
    
    Args:
        window_size: Number of frames for analysis window
        verbose: Enable debug logging
    """
    
    def __init__(self, window_size: int = 30, verbose: bool = False):
        self.window_size = window_size
        self.verbose = verbose
        
        # Camera motion history
        self.camera_velocity_history: deque = deque(maxlen=window_size)
        self.camera_acceleration_history: deque = deque(maxlen=window_size)
        self.camera_jerk_history: deque = deque(maxlen=window_size)
        
        self.prev_translation: Optional[Tuple[float, float]] = None
        self.prev_velocity: Optional[Tuple[float, float]] = None
    
    def update_camera_motion(self, translation: Tuple[float, float]):
        """
        Update camera motion from homography translation.
        
        Args:
            translation: (tx, ty) translation vector from camera motion estimation
        """
        if self.prev_translation is not None:
            vx = translation[0]
            vy = translation[1]
            self.camera_velocity_history.append((vx, vy))
            
            if self.prev_velocity is not None and len(self.camera_velocity_history) >= 2:
                ax = vx - self.prev_velocity[0]
                ay = vy - self.prev_velocity[1]
                self.camera_acceleration_history.append((ax, ay))
                
                if len(self.camera_acceleration_history) >= 2:
                    pa = self.camera_acceleration_history[-2]
                    jx = ax - pa[0]
                    jy = ay - pa[1]
                    jerk_mag = np.sqrt(jx**2 + jy**2)
                    self.camera_jerk_history.append(jerk_mag)
            
            self.prev_velocity = (vx, vy)
        
        self.prev_translation = translation
    
    def analyze_track(self, track: LongTrack) -> InertialAnalysis:
        """
        Analyze inertial properties of a track vs camera motion.
        
        Args:
            track: LongTrack with velocity/acceleration history
        
        Returns:
            InertialAnalysis with anomaly score
        """
        analysis = InertialAnalysis(track_id=track.track_id)
        
        if len(track.velocity_history) < 5:
            return analysis
        
        # 1. Velocity correlation with camera
        track_velocities = list(track.velocity_history)[-self.window_size:]
        camera_velocities = list(self.camera_velocity_history)[-len(track_velocities):]
        
        if len(camera_velocities) >= 5 and len(track_velocities) >= 5:
            track_v_mags = [np.sqrt(v[1]**2 + v[2]**2) for v in track_velocities]
            cam_v_mags = [np.sqrt(v[0]**2 + v[1]**2) for v in camera_velocities[:len(track_v_mags)]]
            
            if len(track_v_mags) == len(cam_v_mags) and len(track_v_mags) > 2:
                correlation = np.corrcoef(track_v_mags, cam_v_mags)[0, 1]
                if not np.isnan(correlation):
                    analysis.camera_velocity_correlation = float(correlation)
        
        # 2. Acceleration deviation
        if len(track.acceleration_history) >= 3:
            track_accels = list(track.acceleration_history)[-20:]
            camera_accels = list(self.camera_acceleration_history)[-len(track_accels):]
            
            if len(camera_accels) >= 3:
                deviations = []
                min_len = min(len(track_accels), len(camera_accels))
                for i in range(min_len):
                    ta = track_accels[i]
                    ca = camera_accels[i]
                    dev = np.sqrt((ta[1] - ca[0])**2 + (ta[2] - ca[1])**2)
                    deviations.append(dev)
                
                if deviations:
                    analysis.acceleration_deviation = float(np.mean(deviations))
        
        # 3. Jerk analysis
        if len(track.acceleration_history) >= 4:
            accels = list(track.acceleration_history)[-10:]
            jerks = []
            for i in range(1, len(accels)):
                jx = accels[i][1] - accels[i-1][1]
                jy = accels[i][2] - accels[i-1][2]
                jerks.append(np.sqrt(jx**2 + jy**2))
            
            if jerks:
                analysis.jerk_deviation = float(np.mean(jerks))
        
        # 4. Compute anomaly score
        accel_score = min(1.0, analysis.acceleration_deviation / 10.0)
        jerk_score = min(1.0, analysis.jerk_deviation / 5.0)
        
        if analysis.camera_velocity_correlation > 0.8 and accel_score > 0.3:
            # High velocity correlation but different acceleration = likely moving
            analysis.inertial_anomaly_score = 0.5 + 0.5 * accel_score
        else:
            analysis.inertial_anomaly_score = (
                0.4 * accel_score + 
                0.4 * jerk_score + 
                0.2 * (1 - abs(analysis.camera_velocity_correlation))
            )
        
        return analysis
    
    def reset(self):
        """Reset analyst state."""
        self.camera_velocity_history.clear()
        self.camera_acceleration_history.clear()
        self.camera_jerk_history.clear()
        self.prev_translation = None
        self.prev_velocity = None
