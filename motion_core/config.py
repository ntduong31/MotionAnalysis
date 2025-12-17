"""
Motion Analysis Configuration

Centralized configuration for the motion analysis pipeline.
"""

from dataclasses import dataclass, field
from typing import Optional, Literal


@dataclass
class MotionConfig:
    """
    Configuration for the Motion Analyzer.
    
    Hardware Settings:
        use_gpu: Enable GPU acceleration for optical flow (auto-detect if None)
        device: Specific device for GPU ("cuda", "cuda:0", etc.)
    
    Flow Settings:
        flow_scale: Resolution scale for optical flow (0.25 = 4x smaller, faster)
        flow_backend: "auto", "gpu_torch", "cpu_farneback"
    
    Agent Settings:
        min_evidence: Minimum agent votes to classify as MOVING (default: 2/5)
        moving_threshold: Score threshold for MOVING vote (default: 0.5)
        static_threshold: Score threshold for STATIC vote (default: 0.3)
    
    Track Settings:
        min_track_length: Minimum track history for analysis (default: 5 frames)
        track_history_size: Maximum track history length (default: 120 frames)
    
    Camera Settings:
        far_field_ratio: Fraction of frame height for far-field analysis (default: 0.2 = top 20%)
        residual_threshold: Pixel threshold for static classification (default: 30.0)
    
    Performance Settings:
        skip_far_field_rate: Run far-field every N frames (default: 3)
        enable_parallel_agents: Run agents in parallel (default: True)
        verbose: Enable debug logging
    """
    
    # Hardware
    use_gpu: Optional[bool] = None  # Auto-detect if None
    device: str = "cuda"
    
    # Flow
    flow_scale: float = 0.25
    flow_backend: Literal["auto", "gpu_torch", "cpu_farneback"] = "auto"
    
    # Agents
    min_evidence: int = 2
    moving_threshold: float = 0.5
    static_threshold: float = 0.3
    
    # Evidence weights
    weights: dict = field(default_factory=lambda: {
        "inertial": 0.25,
        "far_field": 0.20,
        "temporal": 0.20,
        "flow": 0.25,
        "short_term": 0.10,
    })
    
    # Tracks
    min_track_length: int = 5
    track_history_size: int = 120
    
    # Camera
    far_field_ratio: float = 0.2
    residual_threshold: float = 30.0
    
    # Performance
    skip_far_field_rate: int = 3
    enable_parallel_agents: bool = True
    verbose: bool = False
    
    def __post_init__(self):
        """Validate configuration."""
        assert 0.0 < self.flow_scale <= 1.0, "flow_scale must be in (0.0, 1.0]"
        assert self.min_evidence >= 1, "min_evidence must be >= 1"
        assert 0.0 < self.far_field_ratio < 1.0, "far_field_ratio must be in (0.0, 1.0)"
