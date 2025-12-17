#!/usr/bin/env python3
"""
Test script for Video Motion Analysis module.

Analyzes the demo video and generates all outputs.
"""

import os
import sys

# Add paths for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from video_motion import VideoMotionAnalyzer, VideoMotionVisualizer


def main():
    # Test video
    video_path = "/AI/Test/source/uav_cut.mp4"
    
    # Output directory
    output_dir = "/AI/Test/demo/motion/motion_analysis_lib/video_motion/test_output"
    os.makedirs(output_dir, exist_ok=True)
    
    print("=" * 70)
    print("🎬 Video Motion Analysis Test")
    print("=" * 70)
    print(f"Input: {video_path}")
    print(f"Output: {output_dir}")
    print()
    
    # Check if video exists
    if not os.path.exists(video_path):
        print(f"❌ Error: Video not found: {video_path}")
        return
    
    # 1. Analyze video
    print("[1/4] Analyzing video motion...")
    analyzer = VideoMotionAnalyzer(scale=0.5, verbose=True)
    report = analyzer.analyze_video(video_path)
    
    print()
    print("=" * 70)
    print("📊 Analysis Results")
    print("=" * 70)
    print(f"   Video: {os.path.basename(report.video_path)}")
    print(f"   Resolution: {report.resolution[0]}x{report.resolution[1]}")
    print(f"   Duration: {report.duration:.1f}s ({report.total_frames} frames @ {report.fps:.1f} FPS)")
    print()
    print(f"   📐 Total Pan:      {report.total_pan:+.2f}°")
    print(f"   📐 Total Tilt:     {report.total_tilt:+.2f}°")
    print(f"   🔍 Final Zoom:     {report.total_zoom:.4f}x")
    print(f"   ➡️  Avg Forward:    {report.avg_forward:+.4f}")
    print()
    print(f"   🎯 Dominant Motion: {report.dominant_motion}")
    print(f"   💪 Intensity:       {report.motion_intensity:.0%}")
    print()
    
    # 2. Generate visualizations
    viz = VideoMotionVisualizer()
    
    # Charts
    print("[2/4] Generating motion charts...")
    chart_path = os.path.join(output_dir, "motion_charts.png")
    viz.generate_charts(report, chart_path)
    print(f"   ✅ Charts saved: {chart_path}")
    
    # Summary
    print("[3/4] Generating summary image...")
    summary_path = os.path.join(output_dir, "motion_summary.png")
    viz.generate_summary_image(report, summary_path)
    print(f"   ✅ Summary saved: {summary_path}")
    
    # Annotated video
    print("[4/4] Generating annotated video...")
    video_out_path = os.path.join(output_dir, "uav_cut_annotated.mp4")
    viz.generate_video(video_path, report, video_out_path)
    print(f"   ✅ Video saved: {video_out_path}")
    
    print()
    print("=" * 70)
    print("✅ Test Complete!")
    print("=" * 70)
    print(f"📂 All outputs in: {output_dir}")
    print()
    
    # Show some frame samples
    print("📝 Sample Frames:")
    for i in [0, len(report.frames)//4, len(report.frames)//2, len(report.frames)*3//4, len(report.frames)-1]:
        if i < len(report.frames):
            f = report.frames[i]
            print(f"   Frame {f.frame_id:4d}: Pan={f.pan_deg:+.2f}° Tilt={f.tilt_deg:+.2f}° Zoom={f.zoom_factor:.4f}")


if __name__ == "__main__":
    main()
