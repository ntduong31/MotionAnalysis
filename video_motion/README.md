<div align="center">

# 🎬 Video Motion Analysis Module

**Analyze camera/video motion: Pan, Tilt, Zoom, and Forward movement.**

</div>

---

## Overview

This module analyzes overall camera motion in a video file and outputs:

1. **Annotated Video** - With real-time motion parameters overlay
2. **Motion Charts** - Graphs showing pan, tilt, zoom over time
3. **Summary Report** - Key metrics and dominant motion type

---

## Motion Types Detected

| Motion | Description | Example |
|--------|-------------|---------|
| **Pan** | Horizontal rotation (left/right) | Camera turning sideways |
| **Tilt** | Vertical rotation (up/down) | Camera looking up/down |
| **Zoom** | In/out zoom | Camera zooming into subject |
| **Forward** | Forward/backward movement | Camera moving towards subject |
| **Roll** | Camera rotation | Camera tilting sideways |

---

## Usage

### Basic Analysis

```python
from video_motion import VideoMotionAnalyzer, VideoMotionVisualizer

# Analyze video
analyzer = VideoMotionAnalyzer(verbose=True)
report = analyzer.analyze_video("input.mp4")

# Print summary
print(f"Dominant motion: {report.dominant_motion}")
print(f"Total pan: {report.total_pan:.1f}°")
print(f"Total tilt: {report.total_tilt:.1f}°")
print(f"Final zoom: {report.total_zoom:.4f}x")
```

### Generate Outputs

```python
# Create visualizer
viz = VideoMotionVisualizer()

# Generate annotated video
viz.generate_video("input.mp4", report, "output_annotated.mp4")

# Generate motion charts
viz.generate_charts(report, "motion_charts.png")

# Generate summary image
viz.generate_summary_image(report, "motion_summary.png")
```

---

## Output Examples

### Annotated Video
- Real-time pan/tilt/zoom values
- Camera trajectory visualization
- Live motion graph at bottom

### Motion Charts
- 4 subplots: Pan, Tilt, Zoom, Forward over time
- Filled area for visibility
- Zero-line reference

### Summary Image
- Total motion values
- Dominant motion type
- Motion intensity bar

---

## API Reference

### `VideoMotionAnalyzer`

```python
VideoMotionAnalyzer(
    max_features=1000,  # ORB features for tracking
    scale=0.5,          # Processing scale (0.5 = half res)
    verbose=False
)
```

**Methods:**
- `analyze_video(path) -> VideoMotionReport`
- `process_frame(frame, fps) -> MotionFrame`

### `VideoMotionReport`

Contains all motion data:
- `frames`: List of per-frame `MotionFrame`
- `total_pan`, `total_tilt`, `total_zoom`
- `dominant_motion`: PAN_LEFT, PAN_RIGHT, TILT_UP, TILT_DOWN, ZOOM_IN, ZOOM_OUT, etc.
- `get_time_series()`: For plotting

### `VideoMotionVisualizer`

```python
VideoMotionVisualizer(
    font_scale=0.7,
    show_graph=True,    # Live graph on video
    graph_height=150
)
```

**Methods:**
- `generate_video(input, report, output)`
- `generate_charts(report, output)`
- `generate_summary_image(report, output)`

---

## Command Line (via example)

```bash
cd examples
python analyze_video_motion.py --input video.mp4 --output ./results/
```

Outputs:
- `results/video_annotated.mp4`
- `results/motion_charts.png`
- `results/motion_summary.png`

---

## Dependencies

- `numpy`
- `opencv-python`
- `matplotlib` (optional, for charts)
