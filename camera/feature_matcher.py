"""
Feature Matcher

FLANN-based feature matching with Lowe's ratio test.
"""

from typing import Tuple, List, Optional
import numpy as np
import cv2


class FeatureMatcher:
    """
    FLANN-based feature matcher with Lowe's ratio test.
    
    Optimized for speed compared to brute-force matching.
    Uses adaptive feature detection based on image complexity.
    
    Args:
        max_features: Maximum ORB features to detect
        ratio_threshold: Lowe's ratio test threshold (0.75 recommended)
    """
    
    def __init__(
        self,
        max_features: int = 800,
        ratio_threshold: float = 0.75
    ):
        self.max_features = max_features
        self.ratio_threshold = ratio_threshold
        
        # ORB detector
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
    
    def detect_and_compute(self, gray: np.ndarray):
        """
        Detect keypoints and compute descriptors.
        
        Args:
            gray: Grayscale image
        
        Returns:
            keypoints, descriptors
        """
        return self.orb.detectAndCompute(gray, None)
    
    def match(
        self,
        kp1, des1,
        kp2, des2
    ) -> Tuple[List, np.ndarray, np.ndarray]:
        """
        Match descriptors using FLANN with Lowe's ratio test.
        
        Args:
            kp1, des1: Keypoints and descriptors from image 1
            kp2, des2: Keypoints and descriptors from image 2
        
        Returns:
            matches: List of good matches
            pts1: Source points [N, 2]
            pts2: Destination points [N, 2]
        """
        if des1 is None or des2 is None:
            return [], np.array([]), np.array([])
        
        try:
            matches = self.flann.knnMatch(des1, des2, k=2)
        except cv2.error:
            return [], np.array([]), np.array([])
        
        # Apply Lowe's ratio test
        good_matches = []
        for match in matches:
            if len(match) == 2:
                m, n = match
                if m.distance < self.ratio_threshold * n.distance:
                    good_matches.append(m)
        
        if len(good_matches) == 0:
            return [], np.array([]), np.array([])
        
        pts1 = np.float32([kp1[m.queryIdx].pt for m in good_matches])
        pts2 = np.float32([kp2[m.trainIdx].pt for m in good_matches])
        
        return good_matches, pts1, pts2
    
    def detect_adaptive(self, image: np.ndarray):
        """
        Adaptive feature detection based on image complexity.
        
        Uses image entropy to determine optimal feature count.
        
        Args:
            image: Grayscale image
        
        Returns:
            keypoints, descriptors
        """
        # Compute image entropy as complexity measure
        hist = cv2.calcHist([image], [0], None, [256], [0, 256])
        hist = hist / hist.sum()
        entropy = -np.sum(hist[hist > 0] * np.log2(hist[hist > 0]))
        
        # Scale features based on complexity (higher entropy = more features)
        scale = min(1.5, max(0.5, entropy / 7.0))
        n_features = int(self.max_features * scale)
        
        # Create temporary detector
        orb = cv2.ORB_create(nfeatures=n_features)
        return orb.detectAndCompute(image, None)
