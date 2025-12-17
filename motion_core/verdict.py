"""
Motion Verdict and Classification

Output structures for motion analysis results.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional
import numpy as np


class MotionClassification(Enum):
    """
    Classification result for an object's motion state.
    
    - MOVING: Object has independent motion (e.g., flying drone, walking person)
    - STATIC: Object is stationary in 3D world (following camera motion exactly)
    - UNCERTAIN: Insufficient evidence to classify
    """
    MOVING = "MOVING"
    STATIC = "STATIC"
    UNCERTAIN = "UNCERTAIN"


@dataclass
class MotionVerdict:
    """
    Final motion analysis verdict for a single detection.
    
    Attributes:
        bbox: Bounding box [x1, y1, x2, y2]
        classification: Motion classification result
        confidence: Overall confidence score [0.0, 1.0]
        evidence: Per-agent scores for transparency
        reasoning: Human-readable explanation
        track_id: Associated track ID (if tracking enabled)
    """
    bbox: np.ndarray
    classification: MotionClassification = MotionClassification.UNCERTAIN
    confidence: float = 0.0
    
    # Per-agent evidence scores
    evidence: Dict[str, float] = field(default_factory=lambda: {
        "inertial": 0.0,
        "far_field": 0.0,
        "temporal": 0.0,
        "flow": 0.0,
        "short_term": 0.0,
    })
    
    # Voting results
    moving_evidence_count: int = 0
    static_evidence_count: int = 0
    
    # Explanation
    reasoning: str = ""
    warnings: List[str] = field(default_factory=list)
    
    # Optional track association
    track_id: Optional[int] = None
    
    def to_dict(self) -> Dict:
        """Convert to dictionary for serialization."""
        return {
            "bbox": self.bbox.tolist() if self.bbox is not None else None,
            "classification": self.classification.value,
            "confidence": round(self.confidence, 3),
            "evidence": {k: round(v, 3) for k, v in self.evidence.items()},
            "moving_count": self.moving_evidence_count,
            "static_count": self.static_evidence_count,
            "reasoning": self.reasoning,
            "warnings": self.warnings,
            "track_id": self.track_id,
        }
    
    @property
    def is_moving(self) -> bool:
        """Convenience property to check if object is classified as MOVING."""
        return self.classification == MotionClassification.MOVING
    
    @property
    def is_static(self) -> bool:
        """Convenience property to check if object is classified as STATIC."""
        return self.classification == MotionClassification.STATIC
