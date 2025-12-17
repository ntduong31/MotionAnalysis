"""
Motion Verifier (The Judge)

Aggregates evidence from all agents to make final motion classification.
Uses weighted voting with configurable thresholds.
"""

from typing import Optional
import numpy as np

import sys
sys.path.append('..')
from track.long_track import LongTrack
from motion_core.verdict import MotionVerdict, MotionClassification

from .ego_motion import InertialAnalysis
from .far_field import FarFieldAnalysis
from .temporal import TemporalAnalysis
from .local_flow import LocalFlowAnalysis


class MotionVerifier:
    """
    Final Verifier / The Judge (Agent 6).
    
    Aggregates all evidence to produce a final motion classification.
    Uses weighted voting where each agent contributes a score.
    
    Voting Rules:
    - Each agent produces a score [0, 1]
    - Scores > moving_threshold vote MOVING
    - Scores < static_threshold vote STATIC
    - Classification requires min_evidence agreeing votes
    
    Args:
        min_evidence: Minimum votes for classification (default: 2/5)
        moving_threshold: Score to vote MOVING (default: 0.5)
        static_threshold: Score to vote STATIC (default: 0.3)
        weights: Per-agent importance weights
        verbose: Enable debug logging
    """
    
    def __init__(
        self,
        min_evidence: int = 2,
        moving_threshold: float = 0.5,
        static_threshold: float = 0.3,
        weights: Optional[dict] = None,
        verbose: bool = False
    ):
        self.min_evidence = min_evidence
        self.moving_threshold = moving_threshold
        self.static_threshold = static_threshold
        self.verbose = verbose
        
        self.weights = weights or {
            'inertial': 0.25,
            'far_field': 0.20,
            'temporal': 0.20,
            'flow': 0.25,
            'short_term': 0.10,
        }
    
    def verify(
        self,
        track: LongTrack,
        inertial: InertialAnalysis,
        far_field: FarFieldAnalysis,
        temporal: TemporalAnalysis,
        flow: LocalFlowAnalysis,
        short_term_residual: float = 0.0
    ) -> MotionVerdict:
        """
        Aggregate evidence and produce final verdict.
        
        Args:
            track: LongTrack being analyzed
            inertial: Ego-motion analysis result
            far_field: Far-field analysis result
            temporal: Temporal analysis result
            flow: Local flow analysis result
            short_term_residual: Optional short-term residual from camera estimator
        
        Returns:
            MotionVerdict with classification and confidence
        """
        verdict = MotionVerdict(
            bbox=track.get_last_bbox(),
            track_id=track.track_id
        )
        
        warnings = []
        reasoning_parts = []
        
        # Store individual scores
        verdict.evidence["inertial"] = inertial.inertial_anomaly_score
        verdict.evidence["temporal"] = temporal.temporal_anomaly_score
        verdict.evidence["flow"] = flow.flow_anomaly_score
        
        # Far-field score (invert consistency: low consistency = likely moving)
        if far_field.far_field_available:
            verdict.evidence["far_field"] = 1.0 - far_field.far_field_consistency
        else:
            verdict.evidence["far_field"] = 0.5  # neutral
            warnings.append("no_far_field")
        
        # Short-term score (normalized residual)
        verdict.evidence["short_term"] = min(1.0, short_term_residual / 30.0)
        
        # Count evidence for each direction
        moving_count = 0
        static_count = 0
        
        inertial_score = verdict.evidence["inertial"]
        if inertial_score > self.moving_threshold:
            moving_count += 1
            reasoning_parts.append(f"Inertial: {inertial_score:.2f}")
        elif inertial_score < self.static_threshold:
            static_count += 1
        
        temporal_score = verdict.evidence["temporal"]
        if temporal_score > self.moving_threshold:
            moving_count += 1
            reasoning_parts.append(f"Temporal: {temporal_score:.2f}")
        elif temporal_score < self.static_threshold:
            static_count += 1
        
        flow_score = verdict.evidence["flow"]
        if flow_score > self.moving_threshold:
            moving_count += 1
            reasoning_parts.append(f"Flow: {flow_score:.2f}")
        elif flow_score < self.static_threshold:
            static_count += 1
        
        if far_field.far_field_available:
            ff_score = verdict.evidence["far_field"]
            if ff_score > self.moving_threshold:
                moving_count += 1
                reasoning_parts.append(f"FarField drift: {far_field.cumulative_drift:.1f}")
            elif ff_score < self.static_threshold:
                static_count += 1
        
        verdict.moving_evidence_count = moving_count
        verdict.static_evidence_count = static_count
        
        # Classification decision
        if moving_count >= self.min_evidence:
            verdict.classification = MotionClassification.MOVING
            reasoning_parts.append(f"[{moving_count} votes MOVING]")
        elif static_count >= 3 and moving_count == 0:
            verdict.classification = MotionClassification.STATIC
            reasoning_parts.append(f"[{static_count} votes STATIC]")
        else:
            verdict.classification = MotionClassification.UNCERTAIN
            reasoning_parts.append(f"[Inconclusive: M={moving_count}, S={static_count}]")
            warnings.append("inconclusive")
        
        # Compute confidence
        weighted_sum = sum(
            self.weights.get(k, 0.1) * v for k, v in verdict.evidence.items()
        )
        
        # Confidence based on evidence agreement
        evidence_agreement = max(moving_count, static_count) / 4.0
        verdict.confidence = 0.5 * weighted_sum + 0.5 * evidence_agreement
        
        # Reduce confidence for warnings
        verdict.confidence *= (0.9 ** len(warnings))
        verdict.confidence = max(0.0, min(1.0, verdict.confidence))
        
        verdict.warnings = warnings
        verdict.reasoning = " | ".join(reasoning_parts)
        
        return verdict
