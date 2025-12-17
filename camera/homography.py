"""
Camera Motion Estimation

Homography-based camera motion analysis using feature matching.
"""

from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict
import numpy as np
import cv2


@dataclass
class CameraMotion:
    """Camera motion decomposition result."""
    rotation: float = 0.0  # degrees
    zoom: float = 1.0
    translation: Tuple[float, float] = (0.0, 0.0)
    homography: Optional[np.ndarray] = None
    
    def to_dict(self) -> Dict:
        return {
            "rotation": round(self.rotation, 2),
            "zoom": round(self.zoom, 4),
            "translation": (round(self.translation[0], 2), round(self.translation[1], 2)),
        }


class CameraMotionEstimator:
    """
    Camera motion estimator using homography.
    
    Estimates global camera motion (rotation, zoom, translation) between frames
    using ORB feature matching and RANSAC homography estimation.
    
    Args:
        residual_threshold: Pixel threshold for static classification
        max_features: Maximum ORB features to detect
    """
    
    def __init__(
        self,
        residual_threshold: float = 30.0,
        max_features: int = 800
    ):
        self.residual_threshold = residual_threshold
        
        # Feature detector
        self.orb = cv2.ORB_create(nfeatures=max_features)
        
        # Initialize FLANN matcher for binary descriptors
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
    
    def estimate_homography(
        self, 
        prev_gray: np.ndarray, 
        curr_gray: np.ndarray
    ) -> Optional[np.ndarray]:
        """
        Estimate homography between two frames.
        
        Args:
            prev_gray: Previous grayscale frame
            curr_gray: Current grayscale frame
        
        Returns:
            3x3 Homography matrix or None if estimation failed
        """
        # Detect features
        kp1, des1 = self.orb.detectAndCompute(prev_gray, None)
        kp2, des2 = self.orb.detectAndCompute(curr_gray, None)
        
        if des1 is None or des2 is None or len(kp1) < 10 or len(kp2) < 10:
            return None
        
        # Match using FLANN with Lowe's ratio test
        try:
            matches = self.flann.knnMatch(des1, des2, k=2)
        except cv2.error:
            return None
        
        # Apply ratio test
        good_matches = []
        for match in matches:
            if len(match) == 2:
                m, n = match
                if m.distance < 0.75 * n.distance:
                    good_matches.append(m)
        
        if len(good_matches) < 10:
            return None
        
        # Extract matched points
        pts1 = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        pts2 = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        
        # Estimate homography with RANSAC
        H, mask = cv2.findHomography(pts1, pts2, cv2.RANSAC, 3.0)
        
        return H
    
    def decompose_homography(self, H: np.ndarray, img_shape: Tuple[int, int]) -> CameraMotion:
        """
        Decompose homography into rotation, zoom, and translation.
        
        Args:
            H: 3x3 Homography matrix
            img_shape: (height, width) of the image
        
        Returns:
            CameraMotion with decomposed components
        """
        motion = CameraMotion(homography=H)
        
        if H is None:
            return motion
        
        h, w = img_shape
        
        # Rotation: angle of upper-left 2x2 submatrix
        motion.rotation = np.degrees(np.arctan2(H[1, 0], H[0, 0]))
        
        # Zoom: average scale from upper-left 2x2
        sx = np.sqrt(H[0, 0]**2 + H[1, 0]**2)
        sy = np.sqrt(H[0, 1]**2 + H[1, 1]**2)
        motion.zoom = (sx + sy) / 2
        
        # Translation at image center
        cx, cy = w / 2, h / 2
        pt = np.array([[cx, cy, 1.0]]).T
        pt_new = H @ pt
        if pt_new[2, 0] != 0:
            new_cx = pt_new[0, 0] / pt_new[2, 0]
            new_cy = pt_new[1, 0] / pt_new[2, 0]
            motion.translation = (new_cx - cx, new_cy - cy)
        
        return motion
    
    def predict_point(self, H: np.ndarray, point: Tuple[float, float]) -> Tuple[float, float]:
        """
        Predict new position of a point after camera motion.
        
        Args:
            H: Homography matrix
            point: (x, y) original position
        
        Returns:
            (x', y') predicted position
        """
        if H is None:
            return point
        
        pt = np.array([[point[0], point[1], 1.0]]).T
        pt_new = H @ pt
        if pt_new[2, 0] != 0:
            return (pt_new[0, 0] / pt_new[2, 0], pt_new[1, 0] / pt_new[2, 0])
        return point
    
    def compute_residual(
        self, 
        H: np.ndarray, 
        prev_bbox: np.ndarray, 
        curr_bbox: np.ndarray
    ) -> float:
        """
        Compute motion residual for a bounding box.
        
        Static objects have near-zero residual (motion matches camera).
        Moving objects have high residual.
        
        Args:
            H: Homography matrix
            prev_bbox: Previous bbox [x1, y1, x2, y2]
            curr_bbox: Current bbox [x1, y1, x2, y2]
        
        Returns:
            Residual in pixels
        """
        if H is None:
            return 0.0
        
        # Center of previous bbox
        prev_cx = (prev_bbox[0] + prev_bbox[2]) / 2
        prev_cy = (prev_bbox[1] + prev_bbox[3]) / 2
        
        # Predicted center
        pred_cx, pred_cy = self.predict_point(H, (prev_cx, prev_cy))
        
        # Actual center
        curr_cx = (curr_bbox[0] + curr_bbox[2]) / 2
        curr_cy = (curr_bbox[1] + curr_bbox[3]) / 2
        
        # Residual
        return np.sqrt((curr_cx - pred_cx)**2 + (curr_cy - pred_cy)**2)
    
    def update(self, gray: np.ndarray) -> Optional[CameraMotion]:
        """
        Update with new frame and return camera motion.
        
        Args:
            gray: Current grayscale frame
        
        Returns:
            CameraMotion or None if first frame
        """
        if self.prev_gray is None:
            self.prev_gray = gray.copy()
            return None
        
        H = self.estimate_homography(self.prev_gray, gray)
        motion = self.decompose_homography(H, gray.shape)
        
        self.prev_gray = gray.copy()
        
        return motion
    
    def reset(self):
        """Reset estimator state."""
        self.prev_gray = None
        self.prev_kp = None
        self.prev_des = None
