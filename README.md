<div align="center">

# 🌀 Motion Analysis Library

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Optional-ee4c2c?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)](https://opencv.org/)
[![License](https://img.shields.io/badge/License-MIT-success?style=for-the-badge)](LICENSE)

**A detector-agnostic, hardware-neutral motion analysis engine for computer vision pipelines.**

*Separate what **moves** from what's **static** in video — regardless of your detector.*

[**English**](README.md) | [**Tiếng Việt**](./docs/README_VI.md)

</div>

---

## 📋 Table of Contents

1. [What is This?](#-what-is-this)
2. [Key Features](#-key-features)
3. [Use Cases](#-use-cases)
4. [Architecture Overview](#-architecture-overview)
5. [The 6-Agent System (Deep Dive)](#-the-6-agent-motion-analysis-system-deep-dive)
6. [Video Motion Analysis Module](#-video-motion-analysis-module)
7. [Quick Start](#-quick-start)
8. [Configuration Reference](#-configuration-reference)
9. [API Reference](#-api-reference)
10. [Performance Benchmarks](#-performance-benchmarks)
11. [Project Structure](#-project-structure)
12. [Integration Guide](#-integration-guide)
13. [Troubleshooting](#-troubleshooting)

---

## 🔭 What is This?

This library provides **two powerful motion analysis engines**:

### 1. Object Motion Classification
Classifies detected objects as:
- 🟢 **MOVING**: Independent motion (drones, cars, people walking)
- 🔴 **STATIC**: Stationary in the world (following camera motion exactly)
- 🟡 **UNCERTAIN**: Not enough evidence to classify

### 2. Video/Camera Motion Analysis
Quantifies camera movement:
- **Pan**: Horizontal rotation (left/right)
- **Tilt**: Vertical rotation (up/down)
- **Zoom**: In/out zoom factor
- **Forward**: Forward/backward movement (dolly)

---

## ✨ Key Features

| Feature | Description |
|---------|-------------|
| **Detector-Agnostic** | Works with ANY detector (YOLO, CenterNet, Faster R-CNN, etc.) |
| **Hardware-Neutral** | Auto-detects GPU, gracefully falls back to CPU |
| **6-Agent Committee** | Multiple specialized analysts vote on motion classification |
| **GPU Optical Flow** | PyTorch CUDA-accelerated dense optical flow |
| **Video Analysis** | Full video motion profiling with visualization |
| **Confidence Scores** | Every verdict includes confidence and reasoning |
| **Zero Dependencies on Detection** | Pure motion analysis, no detector code |

---

## 💡 Use Cases

| Application | How This Library Helps |
|-------------|----------------------|
| **Drone/UAV Detection** | Filter out birds, leaves, and background clutter from real drones |
| **Vehicle Tracking** | Separate parked cars from moving traffic |
| **Surveillance** | Detect independently moving anomalies in CCTV footage |
| **Robotics** | Distinguish dynamic obstacles from static environment |
| **Sports Analytics** | Track moving players vs static equipment |
| **Stabilization** | Measure camera shake for post-processing |

---

## 🏗 Architecture Overview

```text
┌─────────────────────────────────────────────────────────────────────────┐
│                              YOUR APPLICATION                           │
│   ┌─────────────┐                                   ┌─────────────────┐ │
│   │  Detector   │──┬───[ bboxes ]────────────────>──│   Your Logic    │ │
│   │ (YOLO/etc.) │  │                                │  (Filter/Track) │ │
│   └─────────────┘  │                                └────────▲────────┘ │
│                    │                                         │          │
│                    │    ┌────────────────────────────────────┘          │
│                    │    │                                               │
│                    ▼    │                                               │
│   ┌─────────────────────┴───────────────────────────────────────────┐   │
│   │                    MOTION ANALYSIS LIBRARY                      │   │
│   │  ┌──────────────────────────────────────────────────────────┐   │   │
│   │  │             MotionAnalyzer.process_frame()               │   │   │
│   │  │                                                          │   │   │
│   │  │  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐    │   │   │
│   │  │  │    Camera    │  │   Optical    │  │    Track     │    │   │   │
│   │  │  │    Motion    │  │    Flow      │  │   Manager    │    │   │   │
│   │  │  │  Estimator   │  │  (GPU/CPU)   │  │              │    │   │   │
│   │  │  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘    │   │   │
│   │  │         │                 │                 │            │   │   │
│   │  │         ▼                 ▼                 ▼            │   │   │
│   │  │  ┌───────────────────────────────────────────────────┐   │   │   │
│   │  │  │              6-AGENT ANALYSIS SYSTEM              │   │   │   │
│   │  │  │  ┌─────────┐ ┌─────────┐ ┌─────────┐ ┌─────────┐  │   │   │   │
│   │  │  │  │  Ego-   │ │ Far-    │ │Temporal │ │ Local   │  │   │   │   │
│   │  │  │  │ Motion  │ │ Field   │ │         │ │  Flow   │  │   │   │   │
│   │  │  │  └────┬────┘ └────┬────┘ └────┬────┘ └────┬────┘  │   │   │   │
│   │  │  │       │           │           │           │       │   │   │   │
│   │  │  │       └───────────┴─────┬─────┴───────────┘       │   │   │   │
│   │  │  │                         ▼                         │   │   │   │
│   │  │  │                  ┌───────────┐                    │   │   │   │
│   │  │  │                  │  VERIFIER │                    │   │   │   │
│   │  │  │                  │  (Judge)  │                    │   │   │   │
│   │  │  │                  └─────┬─────┘                    │   │   │   │
│   │  │  └────────────────────────┼──────────────────────────┘   │   │   │
│   │  │                           ▼                              │   │   │
│   │  │                   [ MotionVerdict ]                      │   │   │
│   │  │                  { classification,                       │   │   │
│   │  │                    confidence,                           │   │   │
│   │  │                    evidence,                             │   │   │
│   │  │                    reasoning }                           │   │   │
│   │  └──────────────────────────────────────────────────────────┘   │   │
│   └─────────────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 🧠 The 6-Agent Motion Analysis System (Deep Dive)

Unlike traditional "background subtraction" methods, this library uses a **committee of 6 specialized agents** that each analyze different motion signals. The final classification is determined by **weighted voting**.

### Agent 1: 📋 Planner (Orchestrator)

**Role**: Manages analysis lifecycle and resource allocation.

**Logic**:
- Decides *when* to trigger expensive analysis (only for tracks > `min_track_length` frames)
- Allocates GPU resources for flow computation
- Gathers and routes data to other agents

**Why it matters**: Prevents wasting computation on noise or very short tracks.

---

### Agent 2: 📷 Ego-Motion & Inertial Analyst

**Role**: Distinguishes "Camera Movement" from "Object Movement" using physics.

**Input**:
- Object velocity/acceleration history
- Camera velocity/acceleration (from homography)

**Method**:
1. **Velocity Correlation**: Computes Pearson correlation between object velocity and camera velocity
   - If `correlation > 0.8`, object is likely STATIC (moving with camera)
   - Independent objects have uncorrelated velocity patterns

2. **Acceleration Deviation**: Compares object acceleration with camera acceleration
   - Static objects: `a_object ≈ a_camera`
   - Moving objects: Have their own propulsion, so `a_object ≠ a_camera`

3. **Jerk Analysis**: Measures rate of acceleration change
   - Self-propelled objects exhibit characteristic jerk patterns

**Output**:
```python
InertialAnalysis(
    camera_velocity_correlation=0.85,  # High = likely static
    acceleration_deviation=2.3,         # High = likely moving
    jerk_deviation=0.8,
    inertial_anomaly_score=0.65        # Final score [0, 1]
)
```

**Why it matters**: Even if an object temporarily matches camera velocity (e.g., parallel flight), its acceleration will differ because it has its own power source.

---

### Agent 3: 🔭 Far-Field Geometry Analyst

**Role**: Uses the "sky" (distant background) as a pure rotation reference.

**Theory**:
- Objects at infinity only experience **rotation + zoom** from camera motion, no parallax
- If we can predict where a static object *should* be based on far-field motion, we can detect drift

**Method**:
1. Extract ORB features from top 20% of frame (simulated sky/horizon)
2. Compute homography using *only* far-field features
3. For each tracked object:
   - Predict position using far-field homography
   - Compare with actual position
   - `drift = |predicted - actual|`

**Output**:
```python
FarFieldAnalysis(
    far_field_available=True,
    cumulative_drift=45.2,      # Pixels of drift from prediction
    far_field_consistency=0.3   # Low = object is moving independently
)
```

**Why it matters**: This provides a "ground truth" reference that's independent of foreground objects.

---

### Agent 4: ⏳ Temporal Analyst

**Role**: Analyzes trajectory physics over long time windows.

**Method**:
1. **Micro-Discontinuity Detection**
   - Jittery trajectories often indicate tracking noise on static objects (leaves, reflections)
   - Real moving objects have smooth, purposeful trajectories due to inertia

2. **Curvature Analysis**
   - Computes trajectory curvature at each point
   - Static objects have curvature matching camera motion
   - Flying objects can have independent turns

3. **Size-Zoom Correlation**
   - If object size changes exactly with camera zoom → STATIC
   - If size changes independently → MOVING (approaching/receding)

**Output**:
```python
TemporalAnalysis(
    trajectory_length=45,
    size_zoom_correlation=0.92,    # High = likely static
    micro_discontinuity_count=12,  # High = likely tracking noise
    temporal_anomaly_score=0.4
)
```

**Why it matters**: Physics-based constraints catch cases that frame-by-frame analysis misses.

---

### Agent 5: 🌊 Local Flow & Shape Analyst

**Role**: The heavy lifter — compares optical flow patterns inside vs outside bounding boxes.

**Method**:
1. Compute dense optical flow (GPU-accelerated if available)
2. For each bounding box:
   - Extract flow vectors inside bbox: `F_in`
   - Extract flow vectors in surrounding neighborhood: `F_out`

3. **Flow Magnitude Ratio**:
   ```
   R = mean(|F_in|) / mean(|F_out|)
   ```
   - If `R ≈ 1.0` → Object flow matches background → STATIC
   - If `R ≠ 1.0` → Object has different flow → might be MOVING

4. **Flow Direction Difference**:
   ```
   θ = angle(mean(F_in), mean(F_out))
   ```
   - If `θ > 20°` → Object moving in different direction → MOVING

5. **Internal Motion Energy**: Variance of flow inside bbox
   - High variance might indicate internal motion (propeller, walking legs)

**Output**:
```python
LocalFlowAnalysis(
    bbox_flow_magnitude=5.2,
    neighbor_flow_magnitude=4.8,
    flow_magnitude_ratio=1.08,
    flow_direction_diff=8.5,       # degrees
    internal_motion_energy=2.3,
    flow_anomaly_score=0.35
)
```

**Why it matters**: Optical flow is the most direct measurement of pixel-level motion.

---

### Agent 6: ⚖️ Motion Verifier (The Judge)

**Role**: Aggregates all evidence to make the final classification decision.

**Method: Weighted Voting**

Each agent produces a score in `[0, 1]`. The Verifier:

1. **Collects scores**:
   ```
   inertial_score     = 0.65
   far_field_score    = 0.70  (1 - consistency)
   temporal_score     = 0.40
   flow_score         = 0.35
   short_term_score   = 0.55
   ```

2. **Votes**:
   - Score > `moving_threshold` (0.5) → Vote MOVING
   - Score < `static_threshold` (0.3) → Vote STATIC
   - Otherwise → No vote

3. **Consensus**:
   - `moving_count >= min_evidence` (2) → Classify MOVING
   - `static_count >= 3 AND moving_count == 0` → Classify STATIC
   - Otherwise → UNCERTAIN

4. **Confidence Calculation**:
   ```python
   weighted_sum = Σ(weight_i * score_i)
   agreement = max(moving_votes, static_votes) / 4
   confidence = 0.5 * weighted_sum + 0.5 * agreement
   ```

**Default Weights**:
| Agent | Weight |
|-------|--------|
| Inertial | 25% |
| Far-Field | 20% |
| Temporal | 20% |
| Flow | 25% |
| Short-Term | 10% |

**Output**:
```python
MotionVerdict(
    classification=MotionClassification.MOVING,
    confidence=0.78,
    evidence={
        "inertial": 0.65,
        "far_field": 0.70,
        "temporal": 0.40,
        "flow": 0.35,
        "short_term": 0.55
    },
    moving_evidence_count=2,
    static_evidence_count=1,
    reasoning="Inertial: 0.65 | FarField drift: 45.2 | [2 votes MOVING]"
)
```

---

## 🎬 Video Motion Analysis Module

Separate from object classification, this module analyzes **overall camera motion**.

### Detected Motion Types

| Type | Detection Method |
|------|------------------|
| **Pan** | Horizontal translation → degrees (assuming ~60° FOV) |
| **Tilt** | Vertical translation → degrees |
| **Zoom** | Scale factor from homography decomposition |
| **Forward** | Uniform expansion from center = forward motion |
| **Roll** | Rotation angle from homography |

### Usage

```python
from video_motion import VideoMotionAnalyzer, VideoMotionVisualizer

# Analyze
analyzer = VideoMotionAnalyzer(scale=0.5, verbose=True)
report = analyzer.analyze_video("input.mp4")

# Print results
print(f"Total Pan: {report.total_pan:.1f}°")
print(f"Dominant: {report.dominant_motion}")  # e.g., "PAN_LEFT", "ZOOM_IN"

# Generate outputs
viz = VideoMotionVisualizer()
viz.generate_video("input.mp4", report, "output_annotated.mp4")
viz.generate_charts(report, "motion_charts.png")
viz.generate_summary_image(report, "summary.png")
```

### Outputs

1. **Annotated Video**: Real-time overlay of pan/tilt/zoom with trajectory
2. **Motion Charts**: 4-subplot PNG (pan, tilt, zoom, forward over time)
3. **Summary Image**: Key metrics and dominant motion type

---

## 🚀 Quick Start

### Installation

```bash
# Clone
git clone https://github.com/your-org/motion-analysis-lib.git
cd motion-analysis-lib

# Install
pip install -r requirements.txt

# Or install as package
pip install -e .
```

### Basic Object Motion Classification

```python
from motion_core import MotionAnalyzer, MotionConfig

# Initialize (auto-detects GPU)
analyzer = MotionAnalyzer(MotionConfig(verbose=True))

# Your detection loop
for frame in video_frames:
    # Get detections from YOUR detector
    bboxes = your_detector.detect(frame)  # Nx4: [x1, y1, x2, y2]
    
    # Analyze motion
    verdicts = analyzer.process_frame(frame, bboxes)
    
    for v in verdicts:
        if v.is_moving:
            print(f"MOVING at {v.bbox} (conf: {v.confidence:.2f})")
            print(f"  Reason: {v.reasoning}")
```

### With External Tracker

```python
# If using ByteTrack, SORT, etc.
track_ids = your_tracker.update(bboxes)
verdicts = analyzer.process_frame(frame, bboxes, track_ids=track_ids)
```

---

## ⚙️ Configuration Reference

```python
from motion_core import MotionConfig

config = MotionConfig(
    # === Hardware ===
    use_gpu=True,           # None = auto-detect
    device="cuda:0",        # GPU device string
    
    # === Optical Flow ===
    flow_scale=0.25,        # Resolution scale (0.25 = 4x smaller, faster)
    flow_backend="auto",    # "auto", "gpu_torch", "cpu_farneback"
    
    # === Classification Thresholds ===
    min_evidence=2,         # Votes needed for MOVING (out of 5)
    moving_threshold=0.5,   # Score to vote MOVING
    static_threshold=0.3,   # Score to vote STATIC
    
    # === Agent Weights ===
    weights={
        "inertial": 0.25,
        "far_field": 0.20,
        "temporal": 0.20,
        "flow": 0.25,
        "short_term": 0.10,
    },
    
    # === Track Settings ===
    min_track_length=5,     # Frames before analysis (warm-up)
    track_history_size=120, # Max history length
    
    # === Camera Settings ===
    far_field_ratio=0.2,    # Top 20% for far-field
    residual_threshold=30.0,# Pixels for static classification
    
    # === Performance ===
    skip_far_field_rate=3,  # Run far-field every N frames
    enable_parallel_agents=True,
    
    # === Debug ===
    verbose=True,
)
```

---

## 📚 API Reference

### `MotionAnalyzer`

Main entry point for object motion classification.

```python
class MotionAnalyzer:
    def __init__(self, config: MotionConfig = None)
    
    def process_frame(
        self,
        frame: np.ndarray,           # BGR or grayscale
        bboxes: np.ndarray,          # Nx4: [x1, y1, x2, y2]
        track_ids: np.ndarray = None # Optional external track IDs
    ) -> List[MotionVerdict]
    
    def reset(self)
    
    @property
    def is_gpu_enabled(self) -> bool
```

### `MotionVerdict`

Result for a single detection.

```python
@dataclass
class MotionVerdict:
    bbox: np.ndarray
    classification: MotionClassification  # MOVING, STATIC, UNCERTAIN
    confidence: float                      # [0, 1]
    evidence: Dict[str, float]             # Per-agent scores
    moving_evidence_count: int
    static_evidence_count: int
    reasoning: str
    warnings: List[str]
    track_id: int
    
    @property
    def is_moving(self) -> bool
    
    @property
    def is_static(self) -> bool
```

### `VideoMotionAnalyzer`

Analyzes camera motion in video.

```python
class VideoMotionAnalyzer:
    def __init__(self, max_features=1000, scale=0.5, verbose=False)
    
    def analyze_video(self, video_path: str) -> VideoMotionReport
    
    def process_frame(self, frame: np.ndarray, fps: float) -> MotionFrame
```

---

## 📊 Performance Benchmarks

### Object Motion Classification

| Hardware | Resolution | FPS | Flow Backend |
|----------|------------|-----|--------------|
| RTX 4070 SUPER | 1920x1080 | 44+ | GPU PyTorch |
| RTX 3060 | 1920x1080 | 35+ | GPU PyTorch |
| RTX 2080 Ti | 1920x1080 | 38+ | GPU PyTorch |
| Intel i9-12900K | 1920x1080 | 12 | CPU Farneback |
| Apple M1 Pro | 1920x1080 | 18 | CPU Farneback |

### Video Motion Analysis

| Video | Duration | Analysis Time | Output Generation |
|-------|----------|---------------|-------------------|
| 1080p @ 30fps | 10s | ~3s | ~8s (with video) |
| 4K @ 30fps | 10s | ~8s | ~15s (with video) |

---

## 📁 Project Structure

```
motion_analysis_lib/
├── motion_core/               # 🎯 PUBLIC API
│   ├── __init__.py            # Exports: MotionAnalyzer, MotionVerdict, etc.
│   ├── analyzer.py            # MotionAnalyzer (main entry point)
│   ├── config.py              # MotionConfig dataclass
│   └── verdict.py             # MotionVerdict, MotionClassification
│
├── agents/                    # 🧠 6-AGENT SYSTEM (internal)
│   ├── ego_motion.py          # Agent 2: Inertial analysis
│   ├── far_field.py           # Agent 3: Far-field geometry
│   ├── temporal.py            # Agent 4: Temporal consistency
│   ├── local_flow.py          # Agent 5: Flow patterns
│   └── verifier.py            # Agent 6: Final judge
│
├── flow/                      # ⚡ OPTICAL FLOW BACKENDS
│   ├── base.py                # FlowBackend ABC
│   ├── gpu_torch.py           # PyTorch CUDA flow
│   └── cpu_farneback.py       # OpenCV CPU flow
│
├── camera/                    # 📷 CAMERA MOTION
│   ├── homography.py          # Homography estimation
│   └── feature_matcher.py     # FLANN matching
│
├── track/                     # 📍 TRACK MANAGEMENT
│   └── long_track.py          # LongTrack (history storage)
│
├── video_motion/              # 🎬 VIDEO ANALYSIS MODULE
│   ├── analyzer.py            # VideoMotionAnalyzer
│   ├── report.py              # VideoMotionReport, MotionFrame
│   ├── visualizer.py          # Video/chart generation
│   └── README.md              # Module documentation
│
├── examples/                  # 📖 EXAMPLES
│   ├── simple_integration.py
│   └── analyze_video_motion.py
│
├── README.md                  # This file
├── README_VI.md               # Vietnamese version
├── requirements.txt
├── setup.py
└── LICENSE
```

---

## 🔌 Integration Guide

### Replacing Existing Motion Analysis

```python
# BEFORE (your old code)
# from your_project.motion import OldMotionAnalyzer
# old_analyzer = OldMotionAnalyzer(...)
# results = old_analyzer.process(frame, detections)

# AFTER (using this library)
from motion_core import MotionAnalyzer, MotionConfig

analyzer = MotionAnalyzer(MotionConfig(use_gpu=True))

for frame in video:
    detections = your_detector.detect(frame)
    verdicts = analyzer.process_frame(frame, detections[:, :4])
    
    # Map back to your format
    for i, v in enumerate(verdicts):
        detections[i].is_moving = v.is_moving
        detections[i].motion_confidence = v.confidence
```

### Using with Different Detectors

```python
# YOLO
results = yolo_model(frame)
bboxes = results[0].boxes.xyxy.cpu().numpy()

# CenterNet
heatmap, wh, offset = centernet(frame)
bboxes = decode_centernet(heatmap, wh, offset)

# Faster R-CNN
outputs = faster_rcnn(frame)
bboxes = outputs[0]['boxes'].cpu().numpy()

# All work the same way
verdicts = analyzer.process_frame(frame, bboxes)
```

---

## 🔧 Troubleshooting

### GPU Not Detected

```python
from flow.gpu_torch import is_cuda_available
print(f"CUDA available: {is_cuda_available()}")

# Force CPU if needed
config = MotionConfig(use_gpu=False, flow_backend="cpu_farneback")
```

### Too Many False Positives (MOVING)

```python
# Increase evidence threshold
config = MotionConfig(
    min_evidence=3,         # Require 3/5 agents instead of 2/5
    moving_threshold=0.6,   # Higher bar for MOVING vote
)
```

### Too Many False Negatives (STATIC)

```python
# Lower thresholds
config = MotionConfig(
    min_evidence=2,
    moving_threshold=0.4,   # Lower bar for MOVING vote
    static_threshold=0.4,   # Higher bar for STATIC vote
)
```

### Memory Issues

```python
# Reduce flow resolution
config = MotionConfig(
    flow_scale=0.125,       # 8x smaller
    track_history_size=60,  # Shorter history
)
```

---

## 📜 License

MIT License. See [LICENSE](LICENSE) for details.

---

<div align="center">
<i>Built for reusability. No detector assumptions. No application coupling.</i>
</div>
