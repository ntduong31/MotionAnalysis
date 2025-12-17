"""
Simple Integration Example

This example shows how to integrate the motion analysis library
with any object detector to classify objects as MOVING or STATIC.
"""

import numpy as np
import cv2
import sys
import os

# Add parent to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from motion_core import MotionAnalyzer, MotionConfig, MotionClassification


def simulate_detections(frame_id: int, img_shape) -> np.ndarray:
    """
    Simulate detections from a detector.
    In real usage, replace this with your actual detector.
    
    Returns:
        Nx4 array of [x1, y1, x2, y2] bounding boxes
    """
    h, w = img_shape[:2]
    
    # Simulated static object (stays in same relative position)
    static_box = np.array([100, 100, 150, 150])
    
    # Simulated moving object (moves across frame)
    moving_x = 200 + frame_id * 5
    moving_box = np.array([moving_x, 200, moving_x + 50, 250])
    
    return np.array([static_box, moving_box])


def main():
    # Create analyzer with config
    config = MotionConfig(
        use_gpu=True,       # Set to False for CPU-only
        flow_scale=0.25,    # Lower = faster but less accurate
        min_evidence=2,     # 2 out of 5 agents must agree
        verbose=True,
    )
    
    analyzer = MotionAnalyzer(config)
    print(f"GPU enabled: {analyzer.is_gpu_enabled}")
    
    # Simulate video processing
    print("\nProcessing simulated frames...")
    print("-" * 60)
    
    for frame_id in range(20):
        # Create dummy frame (in real usage, read from video)
        frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        
        # Get detections (from your detector)
        bboxes = simulate_detections(frame_id, frame.shape)
        
        # Analyze motion
        verdicts = analyzer.process_frame(frame, bboxes)
        
        # Print results
        if frame_id >= 5:  # Only print after warm-up
            print(f"\nFrame {frame_id}:")
            for i, v in enumerate(verdicts):
                status = "🟢 MOVING" if v.is_moving else (
                    "🔴 STATIC" if v.is_static else "🟡 UNCERTAIN"
                )
                print(f"  Box {i}: {status} (conf: {v.confidence:.2f})")
                if v.reasoning:
                    print(f"         Reason: {v.reasoning}")
    
    print("\n" + "=" * 60)
    print("Done! In this simulation:")
    print("  - Box 0 (static) should be classified as STATIC/UNCERTAIN")
    print("  - Box 1 (moving) should eventually be classified as MOVING")


if __name__ == "__main__":
    main()
