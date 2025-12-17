"""
MotionAnalyzer - High-Level Public API

The main entry point for the motion analysis library.
Detector-agnostic and hardware-neutral.
"""

from typing import List, Dict, Optional, Tuple
import numpy as np
import cv2

from .config import MotionConfig
from .verdict import MotionVerdict, MotionClassification

# Import agents
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.ego_motion import EgoMotionAnalyst, InertialAnalysis
from agents.far_field import FarFieldAnalyst, FarFieldAnalysis
from agents.temporal import TemporalAnalyst, TemporalAnalysis
from agents.local_flow import LocalFlowAnalyst, LocalFlowAnalysis
from agents.verifier import MotionVerifier

from flow.gpu_torch import GPUTorchFlow, is_cuda_available
from flow.cpu_farneback import CPUFarnebackFlow
from camera.homography import CameraMotionEstimator
from track.long_track import LongTrack


class MotionAnalyzer:
    """
    High-Level Motion Analysis API.
    
    A detector-agnostic motion analysis engine that classifies objects as
    MOVING (independent motion) or STATIC (following camera motion).
    
    This is the main entry point for the library. It orchestrates the 6-agent
    system and handles all internal state management.
    
    Example:
        ```python
        from motion_core import MotionAnalyzer, MotionConfig
        
        # Create analyzer (auto-detects GPU)
        analyzer = MotionAnalyzer(MotionConfig(verbose=True))
        
        # Process frames with detections from ANY detector
        for frame in video:
            bboxes = your_detector.detect(frame)  # [x1, y1, x2, y2] format
            verdicts = analyzer.process_frame(frame, bboxes)
            
            for v in verdicts:
                if v.is_moving:
                    print(f"Object at {v.bbox} is MOVING (conf: {v.confidence:.2f})")
        ```
    
    Args:
        config: MotionConfig with all settings (uses defaults if None)
    """
    
    def __init__(self, config: Optional[MotionConfig] = None):
        self.config = config or MotionConfig()
        
        # Initialize flow backend
        self._init_flow_backend()
        
        # Initialize agents
        self.ego_motion = EgoMotionAnalyst(verbose=self.config.verbose)
        self.far_field = FarFieldAnalyst(
            sky_ratio=self.config.far_field_ratio,
            verbose=self.config.verbose
        )
        self.temporal = TemporalAnalyst(verbose=self.config.verbose)
        self.local_flow = LocalFlowAnalyst(verbose=self.config.verbose)
        self.verifier = MotionVerifier(
            min_evidence=self.config.min_evidence,
            moving_threshold=self.config.moving_threshold,
            static_threshold=self.config.static_threshold,
            weights=self.config.weights,
            verbose=self.config.verbose
        )
        
        # Camera motion estimator
        self.camera = CameraMotionEstimator(
            residual_threshold=self.config.residual_threshold
        )
        
        # Track management
        self.tracks: Dict[int, LongTrack] = {}
        self.next_track_id = 0
        
        # Frame state
        self.frame_id = 0
        self.prev_gray: Optional[np.ndarray] = None
        self.prev_bboxes: Optional[np.ndarray] = None
        
        if self.config.verbose:
            print(f"[MotionAnalyzer] Initialized with {self.flow_backend.name}")
            if self.flow_backend.is_gpu_enabled():
                print(f"[MotionAnalyzer] GPU Optical Flow enabled 🚀")
    
    def _init_flow_backend(self):
        """Initialize optical flow backend based on config."""
        backend = self.config.flow_backend
        use_gpu = self.config.use_gpu
        
        # Auto-detect
        if backend == "auto":
            if use_gpu is None:
                use_gpu = is_cuda_available()
            
            if use_gpu:
                self.flow_backend = GPUTorchFlow(
                    use_gpu=True,
                    scale=self.config.flow_scale,
                    device=self.config.device
                )
            else:
                self.flow_backend = CPUFarnebackFlow(
                    scale=self.config.flow_scale
                )
        elif backend == "gpu_torch":
            self.flow_backend = GPUTorchFlow(
                use_gpu=True,
                scale=self.config.flow_scale,
                device=self.config.device
            )
        else:
            self.flow_backend = CPUFarnebackFlow(
                scale=self.config.flow_scale
            )
    
    def process_frame(
        self,
        frame: np.ndarray,
        bboxes: np.ndarray,
        track_ids: Optional[np.ndarray] = None
    ) -> List[MotionVerdict]:
        """
        Process a single frame and classify motion of all detections.
        
        Args:
            frame: BGR or grayscale frame
            bboxes: Detections as Nx4 array of [x1, y1, x2, y2]
            track_ids: Optional Nx1 array of track IDs from external tracker.
                       If not provided, internal tracking is used.
        
        Returns:
            List of MotionVerdict, one per input bbox
        """
        # Convert to grayscale if needed
        if len(frame.shape) == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            gray = frame
        
        h, w = gray.shape
        self.frame_id += 1
        
        # Ensure bboxes is 2D
        if bboxes is None or len(bboxes) == 0:
            bboxes = np.zeros((0, 4))
        bboxes = np.atleast_2d(bboxes)
        
        verdicts = []
        
        # 1. Estimate camera motion
        camera_motion = self.camera.update(gray)
        
        # 2. Update agents with camera motion
        if camera_motion is not None:
            self.ego_motion.update_camera_motion(camera_motion.translation)
            self.temporal.update_zoom(camera_motion.zoom)
        
        # 3. Update far-field (periodically)
        if self.frame_id % self.config.skip_far_field_rate == 0:
            self.far_field.update(gray, self.frame_id)
        
        # 4. Compute optical flow
        flow = None
        if self.prev_gray is not None:
            flow = self.flow_backend.compute_flow(self.prev_gray, gray)
        
        # 5. Update/create tracks for each bbox
        if track_ids is None:
            track_ids = self._associate_bboxes(bboxes)
        
        for i, bbox in enumerate(bboxes):
            tid = int(track_ids[i]) if track_ids is not None and i < len(track_ids) else i
            
            # Get or create track
            if tid not in self.tracks:
                self.tracks[tid] = LongTrack(track_id=tid)
            
            track = self.tracks[tid]
            track.add_detection(self.frame_id, bbox)
            
            # Analyze if track is long enough
            if track.length >= self.config.min_track_length:
                verdict = self._analyze_track(track, flow, (h, w), camera_motion)
            else:
                # Not enough history, return UNCERTAIN
                verdict = MotionVerdict(
                    bbox=bbox,
                    classification=MotionClassification.UNCERTAIN,
                    confidence=0.0,
                    track_id=tid,
                    reasoning=f"Track too short ({track.length} frames)"
                )
            
            verdicts.append(verdict)
        
        # 6. Update state
        self.prev_gray = gray.copy()
        self.prev_bboxes = bboxes.copy() if len(bboxes) > 0 else None
        
        return verdicts
    
    def _analyze_track(
        self,
        track: LongTrack,
        flow: Optional[np.ndarray],
        img_shape: Tuple[int, int],
        camera_motion
    ) -> MotionVerdict:
        """Run full 6-agent analysis on a track."""
        
        # Run agents
        inertial = self.ego_motion.analyze_track(track)
        far_field = self.far_field.analyze_track(track)
        temporal = self.temporal.analyze_track(track)
        local = self.local_flow.analyze_track(track, flow, img_shape)
        
        # Compute short-term residual if camera motion available
        short_term = 0.0
        if camera_motion is not None and camera_motion.homography is not None:
            if track.length >= 2 and self.prev_bboxes is not None:
                # Find previous bbox for this track
                prev_bbox = None
                for pb in self.prev_bboxes:
                    # Simple IoU check
                    curr_bbox = track.get_last_bbox()
                    if curr_bbox is not None:
                        iou = self._compute_iou(pb, curr_bbox)
                        if iou > 0.3:
                            prev_bbox = pb
                            break
                
                if prev_bbox is not None:
                    short_term = self.camera.compute_residual(
                        camera_motion.homography, prev_bbox, track.get_last_bbox()
                    )
        
        # Aggregate via verifier
        verdict = self.verifier.verify(
            track, inertial, far_field, temporal, local, short_term
        )
        
        return verdict
    
    def _associate_bboxes(self, bboxes: np.ndarray) -> np.ndarray:
        """Simple IoU-based bbox association for internal tracking."""
        if self.prev_bboxes is None or len(self.prev_bboxes) == 0:
            # All new tracks
            ids = np.arange(len(bboxes)) + self.next_track_id
            self.next_track_id += len(bboxes)
            return ids
        
        ids = np.full(len(bboxes), -1, dtype=int)
        
        # Simple greedy matching based on IoU
        for i, curr_bbox in enumerate(bboxes):
            best_iou = 0.3  # Minimum threshold
            best_id = -1
            
            for tid, track in self.tracks.items():
                prev_bbox = track.get_last_bbox()
                if prev_bbox is not None:
                    iou = self._compute_iou(prev_bbox, curr_bbox)
                    if iou > best_iou:
                        best_iou = iou
                        best_id = tid
            
            if best_id >= 0:
                ids[i] = best_id
            else:
                ids[i] = self.next_track_id
                self.next_track_id += 1
        
        return ids
    
    def _compute_iou(self, bbox1: np.ndarray, bbox2: np.ndarray) -> float:
        """Compute IoU between two bboxes."""
        x1 = max(bbox1[0], bbox2[0])
        y1 = max(bbox1[1], bbox2[1])
        x2 = min(bbox1[2], bbox2[2])
        y2 = min(bbox1[3], bbox2[3])
        
        if x2 <= x1 or y2 <= y1:
            return 0.0
        
        inter = (x2 - x1) * (y2 - y1)
        area1 = (bbox1[2] - bbox1[0]) * (bbox1[3] - bbox1[1])
        area2 = (bbox2[2] - bbox2[0]) * (bbox2[3] - bbox2[1])
        union = area1 + area2 - inter
        
        return inter / union if union > 0 else 0.0
    
    def reset(self):
        """Reset all analyzer state."""
        self.tracks.clear()
        self.next_track_id = 0
        self.frame_id = 0
        self.prev_gray = None
        self.prev_bboxes = None
        
        self.ego_motion.reset()
        self.far_field.reset()
        self.temporal.reset()
        self.camera.reset()
    
    @property
    def is_gpu_enabled(self) -> bool:
        """Check if GPU acceleration is active."""
        return self.flow_backend.is_gpu_enabled()
