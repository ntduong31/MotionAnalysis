"""
Video Motion Analyzer

Analyzes camera/video motion patterns: pan, tilt, zoom, forward movement.
"""

from typing import Optional, Tuple
import numpy as np
import cv2

from .report import VideoMotionReport, MotionFrame


class VideoMotionAnalyzer:
    """
    Analyzes video/camera motion patterns.
    
    Detects and quantifies:
    - **Pan**: Horizontal camera rotation (left/right)
    - **Tilt**: Vertical camera rotation (up/down)
    - **Zoom**: Camera zoom in/out
    - **Forward**: Forward/backward movement (dolly)
    - **Rotation**: Camera roll
    
    Uses feature-based homography estimation with optical flow refinement.
    
    Example:
        ```python
        from video_motion import VideoMotionAnalyzer
        
        analyzer = VideoMotionAnalyzer()
        report = analyzer.analyze_video("input.mp4")
        
        print(f"Dominant motion: {report.dominant_motion}")
        print(f"Total pan: {report.total_pan}°")
        ```
    
    Args:
        max_features: Maximum ORB features to detect
        scale: Processing scale (0.5 = half resolution, faster)
    """
    
    def __init__(
        self,
        max_features: int = 1000,
        scale: float = 0.5,
        verbose: bool = False
    ):
        self.max_features = max_features
        self.scale = scale
        self.verbose = verbose
        
        # Feature detector
        self.orb = cv2.ORB_create(nfeatures=max_features)
        
        # FLANN matcher for binary descriptors
        FLANN_INDEX_LSH = 6
        index_params = dict(
            algorithm=FLANN_INDEX_LSH,
            table_number=6,
            key_size=12,
            multi_probe_level=1
        )
        search_params = dict(checks=50)
        self.flann = cv2.FlannBasedMatcher(index_params, search_params)
        
        # State
        self.prev_gray: Optional[np.ndarray] = None
        self.prev_kp = None
        self.prev_des = None
        self.frame_id = 0
        
        # Cumulative values
        self.cumulative_pan = 0.0
        self.cumulative_tilt = 0.0
        self.cumulative_zoom = 1.0
    
    def analyze_video(self, video_path: str) -> VideoMotionReport:
        """
        Analyze entire video and generate motion report.
        
        Args:
            video_path: Path to video file
        
        Returns:
            VideoMotionReport with all motion data
        """
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
        
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        report = VideoMotionReport(
            video_path=video_path,
            fps=fps,
            total_frames=total_frames,
            resolution=(width, height)
        )
        
        if self.verbose:
            print(f"[VideoMotionAnalyzer] Analyzing {video_path}")
            print(f"  Resolution: {width}x{height}, FPS: {fps}, Frames: {total_frames}")
        
        self.reset()
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            motion_frame = self.process_frame(frame, fps)
            report.add_frame(motion_frame)
            
            if self.verbose and self.frame_id % 100 == 0:
                print(f"  Processing frame {self.frame_id}/{total_frames}")
        
        cap.release()
        
        report.compute_summary()
        
        if self.verbose:
            print(f"  Analysis complete. Dominant: {report.dominant_motion}")
        
        return report
    
    def process_frame(self, frame: np.ndarray, fps: float = 30.0) -> MotionFrame:
        """
        Process a single frame and return motion data.
        
        Args:
            frame: BGR frame
            fps: Frame rate for speed calculations
        
        Returns:
            MotionFrame with motion parameters
        """
        # Convert and scale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if self.scale != 1.0:
            gray = cv2.resize(gray, None, fx=self.scale, fy=self.scale, 
                             interpolation=cv2.INTER_AREA)
        
        h, w = gray.shape
        
        motion = MotionFrame(
            frame_id=self.frame_id,
            timestamp=self.frame_id / fps
        )
        
        if self.prev_gray is not None:
            # Estimate homography
            H, num_features, confidence = self._estimate_homography(self.prev_gray, gray)
            motion.num_features = num_features
            motion.confidence = confidence
            
            if H is not None:
                # Decompose homography
                self._decompose_motion(H, (h, w), motion, fps)
        
        # Update state
        self.prev_gray = gray.copy()
        kp, des = self.orb.detectAndCompute(gray, None)
        self.prev_kp = kp
        self.prev_des = des
        self.frame_id += 1
        
        return motion
    
    def _estimate_homography(
        self, 
        prev: np.ndarray, 
        curr: np.ndarray
    ) -> Tuple[Optional[np.ndarray], int, float]:
        """Estimate homography between two frames."""
        # Detect features
        kp1, des1 = self.prev_kp, self.prev_des
        if des1 is None:
            kp1, des1 = self.orb.detectAndCompute(prev, None)
        
        kp2, des2 = self.orb.detectAndCompute(curr, None)
        
        if des1 is None or des2 is None or len(kp1) < 10 or len(kp2) < 10:
            return None, 0, 0.0
        
        # Match
        try:
            matches = self.flann.knnMatch(des1, des2, k=2)
        except cv2.error:
            return None, 0, 0.0
        
        # Lowe's ratio test
        good = []
        for match in matches:
            if len(match) == 2:
                m, n = match
                if m.distance < 0.7 * n.distance:
                    good.append(m)
        
        if len(good) < 10:
            return None, len(good), 0.0
        
        # Extract points
        pts1 = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        pts2 = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        
        # RANSAC homography
        H, mask = cv2.findHomography(pts1, pts2, cv2.RANSAC, 3.0)
        
        if mask is not None:
            inliers = np.sum(mask)
            confidence = inliers / len(mask) if len(mask) > 0 else 0.0
        else:
            confidence = 0.0
        
        return H, len(good), confidence
    
    def _decompose_motion(
        self, 
        H: np.ndarray, 
        img_shape: Tuple[int, int],
        motion: MotionFrame,
        fps: float
    ):
        """
        Decompose homography into pan, tilt, zoom, forward motion.
        """
        h, w = img_shape
        cx, cy = w / 2, h / 2
        
        # 1. Rotation (roll) from upper-left 2x2
        rotation_rad = np.arctan2(H[1, 0], H[0, 0])
        motion.rotation_deg = np.degrees(rotation_rad)
        
        # 2. Zoom from scale
        sx = np.sqrt(H[0, 0]**2 + H[1, 0]**2)
        sy = np.sqrt(H[0, 1]**2 + H[1, 1]**2)
        zoom = (sx + sy) / 2
        motion.zoom_factor = zoom
        motion.zoom_speed = (zoom - 1.0) * fps
        
        self.cumulative_zoom *= zoom
        
        # 3. Translation at center (pan/tilt)
        pt = np.array([[cx, cy, 1.0]]).T
        pt_new = H @ pt
        if pt_new[2, 0] != 0:
            new_cx = pt_new[0, 0] / pt_new[2, 0]
            new_cy = pt_new[1, 0] / pt_new[2, 0]
            
            tx = new_cx - cx
            ty = new_cy - cy
            
            motion.translation_x = tx / self.scale
            motion.translation_y = ty / self.scale
            
            # Convert translation to degrees (approximate FOV-based)
            # Assuming ~60° horizontal FOV
            fov_h = 60.0
            deg_per_pixel = fov_h / (w / self.scale)
            
            # Pan = horizontal translation (positive = right)
            pan_deg = -tx * deg_per_pixel / self.scale
            motion.pan_deg = pan_deg
            motion.pan_speed = pan_deg * fps
            self.cumulative_pan += pan_deg
            
            # Tilt = vertical translation (positive = up)
            tilt_deg = ty * deg_per_pixel / self.scale
            motion.tilt_deg = tilt_deg
            motion.tilt_speed = tilt_deg * fps
            self.cumulative_tilt += tilt_deg
        
        # 4. Forward motion (estimated from zoom + perspective)
        # Positive zoom with centered expansion = forward
        forward = 0.0
        if abs(zoom - 1.0) > 0.001:
            # Check if zoom is uniform (forward) or perspective (turn)
            corners = np.array([
                [0, 0], [w, 0], [w, h], [0, h]
            ], dtype=np.float32).reshape(-1, 1, 2)
            
            corners_new = cv2.perspectiveTransform(corners, H).reshape(-1, 2)
            
            # Forward motion creates uniform expansion from center
            dists_old = np.linalg.norm(corners.reshape(-1, 2) - [cx, cy], axis=1)
            dists_new = np.linalg.norm(corners_new - [cx, cy], axis=1)
            
            expansion = np.mean(dists_new / dists_old) if np.all(dists_old > 0) else 1.0
            forward = (expansion - 1.0) * 10  # Normalized
        
        motion.forward_motion = forward
    
    def reset(self):
        """Reset analyzer state."""
        self.prev_gray = None
        self.prev_kp = None
        self.prev_des = None
        self.frame_id = 0
        self.cumulative_pan = 0.0
        self.cumulative_tilt = 0.0
        self.cumulative_zoom = 1.0
