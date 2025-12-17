#!/usr/bin/env python3
"""
Video Motion Analysis Example

Analyzes camera motion in a video and generates:
- Annotated video with motion overlays
- Motion charts (pan, tilt, zoom, forward)
- Summary image with key metrics

Usage:
    python analyze_video_motion.py --input video.mp4 --output ./results/
"""

import argparse
import os
import sys

# Add parent to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from video_motion import VideoMotionAnalyzer, VideoMotionVisualizer


def main():
    parser = argparse.ArgumentParser(
        description='Analyze video camera motion',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument('--input', '-i', required=True, help='Input video path')
    parser.add_argument('--output', '-o', default='./motion_output', help='Output directory')
    parser.add_argument('--scale', '-s', type=float, default=0.5, help='Processing scale (0.5 = half res)')
    parser.add_argument('--no-video', action='store_true', help='Skip video generation')
    parser.add_argument('--verbose', '-v', action='store_true', help='Verbose output')
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output, exist_ok=True)
    
    # Get input filename without extension
    input_name = os.path.splitext(os.path.basename(args.input))[0]
    
    print("=" * 60)
    print("🎬 Video Motion Analyzer")
    print("=" * 60)
    print(f"Input: {args.input}")
    print(f"Output: {args.output}")
    print()
    
    # 1. Analyze video
    print("[1/4] Analyzing video motion...")
    analyzer = VideoMotionAnalyzer(scale=args.scale, verbose=args.verbose)
    report = analyzer.analyze_video(args.input)
    
    print()
    print("📊 Analysis Results:")
    print(f"   Duration: {report.duration:.1f}s ({report.total_frames} frames)")
    print(f"   Resolution: {report.resolution[0]}x{report.resolution[1]}")
    print(f"   Total Pan: {report.total_pan:+.1f}°")
    print(f"   Total Tilt: {report.total_tilt:+.1f}°")
    print(f"   Final Zoom: {report.total_zoom:.4f}x")
    print(f"   Avg Forward: {report.avg_forward:+.3f}")
    print(f"   Dominant Motion: {report.dominant_motion}")
    print(f"   Intensity: {report.motion_intensity:.0%}")
    print()
    
    # Create visualizer
    viz = VideoMotionVisualizer()
    
    # 2. Generate charts
    print("[2/4] Generating motion charts...")
    chart_path = os.path.join(args.output, f"{input_name}_charts.png")
    viz.generate_charts(report, chart_path)
    
    # 3. Generate summary
    print("[3/4] Generating summary image...")
    summary_path = os.path.join(args.output, f"{input_name}_summary.png")
    viz.generate_summary_image(report, summary_path)
    
    # 4. Generate annotated video
    if not args.no_video:
        print("[4/4] Generating annotated video (this may take a while)...")
        video_path = os.path.join(args.output, f"{input_name}_annotated.mp4")
        viz.generate_video(args.input, report, video_path)
    else:
        print("[4/4] Skipping video generation (--no-video)")
    
    print()
    print("=" * 60)
    print("✅ Done! Output files:")
    print(f"   📊 Charts: {chart_path}")
    print(f"   📋 Summary: {summary_path}")
    if not args.no_video:
        print(f"   🎬 Video: {video_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
