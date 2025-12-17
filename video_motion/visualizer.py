"""
Video Motion Visualizer

Generates annotated output video and motion charts.
"""

from typing import Optional, Tuple, List
import numpy as np
import cv2
import os

from .report import VideoMotionReport, MotionFrame


class VideoMotionVisualizer:
    """
    Visualizes video motion analysis results.
    
    Generates:
    - Annotated video with motion parameters overlay
    - Motion graphs/charts (pan, tilt, zoom, forward over time)
    - Summary image with key metrics
    
    Example:
        ```python
        from video_motion import VideoMotionAnalyzer, VideoMotionVisualizer
        
        analyzer = VideoMotionAnalyzer()
        report = analyzer.analyze_video("input.mp4")
        
        viz = VideoMotionVisualizer()
        viz.generate_video("input.mp4", report, "output_annotated.mp4")
        viz.generate_charts(report, "motion_charts.png")
        ```
    
    Args:
        font_scale: Font size for overlays
        show_graph: Show live graph on video
    """
    
    def __init__(
        self,
        font_scale: float = 0.7,
        show_graph: bool = True,
        graph_height: int = 150
    ):
        self.font_scale = font_scale
        self.show_graph = show_graph
        self.graph_height = graph_height
        
        # Colors (BGR)
        self.colors = {
            "pan": (0, 165, 255),      # Orange
            "tilt": (0, 255, 0),       # Green
            "zoom": (255, 0, 0),       # Blue
            "forward": (255, 0, 255),  # Magenta
            "bg": (40, 40, 40),        # Dark gray
            "text": (255, 255, 255),   # White
        }
    
    def generate_video(
        self,
        input_path: str,
        report: VideoMotionReport,
        output_path: str,
        show_trajectory: bool = True
    ):
        """
        Generate annotated video with motion overlays.
        
        Args:
            input_path: Source video path
            report: VideoMotionReport from analyzer
            output_path: Output video path
            show_trajectory: Show camera trajectory visualization
        """
        cap = cv2.VideoCapture(input_path)
        
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {input_path}")
        
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # Output video (add space for graph if enabled)
        out_height = height + self.graph_height if self.show_graph else height
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, out_height))
        
        # Trajectory history
        trajectory = []
        origin = (width // 2, height // 2)
        
        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            if frame_idx < len(report.frames):
                motion = report.frames[frame_idx]
                
                # Draw overlay on frame
                self._draw_motion_overlay(frame, motion, report)
                
                # Update and draw trajectory
                if show_trajectory:
                    trajectory.append((motion.translation_x, motion.translation_y))
                    self._draw_trajectory(frame, trajectory, origin)
                
                # Add graph panel if enabled
                if self.show_graph:
                    graph = self._create_graph_panel(
                        width, self.graph_height,
                        report.frames[:frame_idx + 1],
                        frame_idx
                    )
                    frame = np.vstack([frame, graph])
            
            out.write(frame)
            frame_idx += 1
        
        cap.release()
        out.release()
        
        print(f"[VideoMotionVisualizer] Saved annotated video: {output_path}")
    
    def _draw_motion_overlay(
        self, 
        frame: np.ndarray, 
        motion: MotionFrame,
        report: VideoMotionReport
    ):
        """Draw motion parameters on frame."""
        h, w = frame.shape[:2]
        
        # Semi-transparent overlay box
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (350, 220), self.colors["bg"], -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        # Title
        cv2.putText(frame, "Camera Motion Analysis", (20, 35),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, self.colors["text"], 2)
        
        y = 65
        line_height = 28
        
        # Pan
        pan_dir = "→ RIGHT" if motion.pan_deg > 0.5 else ("← LEFT" if motion.pan_deg < -0.5 else "—")
        cv2.putText(frame, f"Pan: {motion.pan_deg:+.2f}° ({pan_dir})", (20, y),
                   cv2.FONT_HERSHEY_SIMPLEX, self.font_scale, self.colors["pan"], 2)
        y += line_height
        
        # Tilt
        tilt_dir = "↑ UP" if motion.tilt_deg > 0.5 else ("↓ DOWN" if motion.tilt_deg < -0.5 else "—")
        cv2.putText(frame, f"Tilt: {motion.tilt_deg:+.2f}° ({tilt_dir})", (20, y),
                   cv2.FONT_HERSHEY_SIMPLEX, self.font_scale, self.colors["tilt"], 2)
        y += line_height
        
        # Zoom
        zoom_dir = "🔍 IN" if motion.zoom_factor > 1.001 else ("🔍 OUT" if motion.zoom_factor < 0.999 else "—")
        cv2.putText(frame, f"Zoom: {motion.zoom_factor:.4f}x ({zoom_dir})", (20, y),
                   cv2.FONT_HERSHEY_SIMPLEX, self.font_scale, self.colors["zoom"], 2)
        y += line_height
        
        # Forward
        fwd_dir = "→ FWD" if motion.forward_motion > 0.1 else ("← BACK" if motion.forward_motion < -0.1 else "—")
        cv2.putText(frame, f"Forward: {motion.forward_motion:+.3f} ({fwd_dir})", (20, y),
                   cv2.FONT_HERSHEY_SIMPLEX, self.font_scale, self.colors["forward"], 2)
        y += line_height
        
        # Rotation
        cv2.putText(frame, f"Roll: {motion.rotation_deg:+.2f}°", (20, y),
                   cv2.FONT_HERSHEY_SIMPLEX, self.font_scale, (200, 200, 200), 2)
        y += line_height
        
        # Frame info
        cv2.putText(frame, f"Frame: {motion.frame_id} | Time: {motion.timestamp:.2f}s", (20, y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)
        
        # Dominant motion badge
        cv2.putText(frame, f"Dominant: {report.dominant_motion}", (w - 200, 35),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    
    def _draw_trajectory(
        self, 
        frame: np.ndarray, 
        trajectory: List[Tuple[float, float]],
        origin: Tuple[int, int]
    ):
        """Draw camera trajectory on frame."""
        if len(trajectory) < 2:
            return
        
        h, w = frame.shape[:2]
        
        # Draw origin marker
        cv2.drawMarker(frame, origin, (0, 255, 0), cv2.MARKER_CROSS, 20, 2)
        
        # Compute trajectory positions
        scale = 2.0  # Scale up for visibility
        points = []
        cur_x, cur_y = float(origin[0]), float(origin[1])
        
        for tx, ty in trajectory[-100:]:  # Last 100 points
            cur_x += tx * scale
            cur_y += ty * scale
            cur_x = max(0, min(w - 1, cur_x))
            cur_y = max(0, min(h - 1, cur_y))
            points.append((int(cur_x), int(cur_y)))
        
        # Draw trajectory line
        if len(points) >= 2:
            for i in range(1, len(points)):
                # Fade older points
                alpha = i / len(points)
                color = (int(255 * alpha), int(100 * alpha), 0)
                cv2.line(frame, points[i-1], points[i], color, 2)
        
        # Current position
        if points:
            cv2.circle(frame, points[-1], 8, (0, 0, 255), -1)
    
    def _create_graph_panel(
        self,
        width: int,
        height: int,
        frames: List[MotionFrame],
        current_idx: int
    ) -> np.ndarray:
        """Create live graph panel showing motion over time."""
        panel = np.ones((height, width, 3), dtype=np.uint8) * 30
        
        if len(frames) < 2:
            return panel
        
        # Margins
        margin = 40
        plot_w = width - 2 * margin
        plot_h = height - 2 * margin
        
        # Axis
        cv2.line(panel, (margin, height - margin), (width - margin, height - margin), 
                (100, 100, 100), 1)
        cv2.line(panel, (margin, margin), (margin, height - margin), 
                (100, 100, 100), 1)
        
        # Y-axis labels
        cv2.putText(panel, "+", (5, margin + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)
        cv2.putText(panel, "0", (5, height // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)
        cv2.putText(panel, "-", (5, height - margin - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)
        
        # Plot each metric
        metrics = [
            ("pan", [f.pan_deg for f in frames], self.colors["pan"]),
            ("tilt", [f.tilt_deg for f in frames], self.colors["tilt"]),
            ("zoom", [(f.zoom_factor - 1) * 100 for f in frames], self.colors["zoom"]),
        ]
        
        for name, values, color in metrics:
            if not values:
                continue
            
            # Normalize to plot area
            max_val = max(abs(min(values)), abs(max(values)), 1.0)
            
            points = []
            for i, v in enumerate(values):
                x = margin + int((i / max(1, len(values) - 1)) * plot_w)
                y = height // 2 - int((v / max_val) * (plot_h // 2 - 5))
                y = max(margin, min(height - margin, y))
                points.append((x, y))
            
            # Draw line
            for i in range(1, len(points)):
                cv2.line(panel, points[i-1], points[i], color, 1)
        
        # Legend
        legend_x = width - 180
        cv2.putText(panel, "Pan", (legend_x, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.4, self.colors["pan"], 1)
        cv2.putText(panel, "Tilt", (legend_x + 50, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.4, self.colors["tilt"], 1)
        cv2.putText(panel, "Zoom", (legend_x + 100, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.4, self.colors["zoom"], 1)
        
        return panel
    
    def generate_charts(
        self,
        report: VideoMotionReport,
        output_path: str,
        figsize: Tuple[int, int] = (1200, 800)
    ):
        """
        Generate motion charts as an image.
        
        Args:
            report: VideoMotionReport from analyzer
            output_path: Output image path
            figsize: Figure size (width, height) in pixels
        """
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
        except ImportError:
            print("[Warning] matplotlib not available, generating simple chart")
            self._generate_simple_chart(report, output_path, figsize)
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(figsize[0]/100, figsize[1]/100))
        fig.suptitle(f'Video Motion Analysis: {os.path.basename(report.video_path)}', 
                    fontsize=14, fontweight='bold')
        
        data = report.get_time_series()
        t = data["timestamp"]
        
        # Pan
        axes[0, 0].plot(t, data["pan"], color='#FFA500', linewidth=1)
        axes[0, 0].fill_between(t, data["pan"], alpha=0.3, color='#FFA500')
        axes[0, 0].set_title('Pan (Horizontal Rotation)')
        axes[0, 0].set_xlabel('Time (s)')
        axes[0, 0].set_ylabel('Degrees')
        axes[0, 0].axhline(y=0, color='gray', linestyle='--', alpha=0.5)
        axes[0, 0].grid(True, alpha=0.3)
        
        # Tilt
        axes[0, 1].plot(t, data["tilt"], color='#00FF00', linewidth=1)
        axes[0, 1].fill_between(t, data["tilt"], alpha=0.3, color='#00FF00')
        axes[0, 1].set_title('Tilt (Vertical Rotation)')
        axes[0, 1].set_xlabel('Time (s)')
        axes[0, 1].set_ylabel('Degrees')
        axes[0, 1].axhline(y=0, color='gray', linestyle='--', alpha=0.5)
        axes[0, 1].grid(True, alpha=0.3)
        
        # Zoom
        axes[1, 0].plot(t, data["zoom"], color='#0000FF', linewidth=1)
        axes[1, 0].set_title('Zoom Factor')
        axes[1, 0].set_xlabel('Time (s)')
        axes[1, 0].set_ylabel('Factor (1.0 = no change)')
        axes[1, 0].axhline(y=1.0, color='gray', linestyle='--', alpha=0.5)
        axes[1, 0].grid(True, alpha=0.3)
        
        # Forward
        axes[1, 1].plot(t, data["forward"], color='#FF00FF', linewidth=1)
        axes[1, 1].fill_between(t, data["forward"], alpha=0.3, color='#FF00FF')
        axes[1, 1].set_title('Forward/Backward Motion')
        axes[1, 1].set_xlabel('Time (s)')
        axes[1, 1].set_ylabel('Normalized')
        axes[1, 1].axhline(y=0, color='gray', linestyle='--', alpha=0.5)
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=100, bbox_inches='tight')
        plt.close()
        
        print(f"[VideoMotionVisualizer] Saved charts: {output_path}")
    
    def _generate_simple_chart(
        self,
        report: VideoMotionReport,
        output_path: str,
        figsize: Tuple[int, int]
    ):
        """Generate simple chart using OpenCV (fallback if matplotlib unavailable)."""
        w, h = figsize
        img = np.ones((h, w, 3), dtype=np.uint8) * 255
        
        # Title
        cv2.putText(img, f"Video Motion Analysis: {os.path.basename(report.video_path)}", 
                   (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
        
        # Summary stats
        y = 100
        cv2.putText(img, f"Total Pan: {report.total_pan:.1f} deg", (50, y), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 100, 200), 2)
        y += 40
        cv2.putText(img, f"Total Tilt: {report.total_tilt:.1f} deg", (50, y), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 0), 2)
        y += 40
        cv2.putText(img, f"Final Zoom: {report.total_zoom:.3f}x", (50, y), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 0, 0), 2)
        y += 40
        cv2.putText(img, f"Dominant: {report.dominant_motion}", (50, y), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (100, 0, 100), 2)
        
        cv2.imwrite(output_path, img)
        print(f"[VideoMotionVisualizer] Saved simple chart: {output_path}")
    
    def generate_summary_image(
        self,
        report: VideoMotionReport,
        output_path: str
    ):
        """Generate a summary image with key metrics."""
        w, h = 800, 400
        img = np.zeros((h, w, 3), dtype=np.uint8)
        img[:] = (40, 40, 40)
        
        # Title
        cv2.putText(img, "Video Motion Summary", (20, 50), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)
        cv2.putText(img, os.path.basename(report.video_path), (20, 85), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (150, 150, 150), 1)
        
        # Stats
        y = 140
        stats = [
            (f"Duration: {report.duration:.1f}s | Frames: {report.total_frames}", (200, 200, 200)),
            (f"Total Pan: {report.total_pan:+.1f}°", self.colors["pan"]),
            (f"Total Tilt: {report.total_tilt:+.1f}°", self.colors["tilt"]),
            (f"Final Zoom: {report.total_zoom:.3f}x", self.colors["zoom"]),
            (f"Avg Forward: {report.avg_forward:+.3f}", self.colors["forward"]),
        ]
        
        for text, color in stats:
            cv2.putText(img, text, (40, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            y += 45
        
        # Dominant motion (large)
        cv2.putText(img, "DOMINANT:", (450, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (150, 150, 150), 1)
        cv2.putText(img, report.dominant_motion, (450, 230), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
        
        # Intensity bar
        bar_x, bar_y, bar_w, bar_h = 450, 280, 300, 30
        cv2.rectangle(img, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (80, 80, 80), -1)
        fill_w = int(bar_w * report.motion_intensity)
        cv2.rectangle(img, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), (0, 200, 0), -1)
        cv2.putText(img, f"Intensity: {report.motion_intensity:.0%}", (bar_x, bar_y - 10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)
        
        cv2.imwrite(output_path, img)
        print(f"[VideoMotionVisualizer] Saved summary: {output_path}")
