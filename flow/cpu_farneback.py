"""
CPU Farneback Optical Flow Backend

Multi-scale CPU-based optical flow using OpenCV's Farneback algorithm.
Optimized for speed with downscaling and parallel tile processing.
"""

import numpy as np
import cv2
from concurrent.futures import ThreadPoolExecutor
from typing import Optional, List, Tuple

from .base import FlowBackend


class CPUFarnebackFlow(FlowBackend):
    """
    CPU-based optical flow using Farneback algorithm.
    
    Optimizations:
    - Multi-scale processing (compute at lower resolution, scale up)
    - Optional parallel tile processing for large images
    - Configurable pyramid parameters
    
    Args:
        scale: Resolution scale factor (0.25 = compute at 1/4 resolution)
        num_workers: Thread pool size for parallel processing
        pyr_scale: Farneback pyramid scale
        levels: Number of pyramid levels
        winsize: Averaging window size
        iterations: Algorithm iterations per level
    """
    
    def __init__(
        self,
        scale: float = 0.25,
        num_workers: int = 4,
        pyr_scale: float = 0.5,
        levels: int = 3,
        winsize: int = 15,
        iterations: int = 3,
    ):
        self.scale = scale
        self.num_workers = num_workers
        self.pyr_scale = pyr_scale
        self.levels = levels
        self.winsize = winsize
        self.iterations = iterations
        
        self._executor = ThreadPoolExecutor(max_workers=num_workers)
    
    def compute_flow(self, prev_gray: np.ndarray, curr_gray: np.ndarray) -> np.ndarray:
        """
        Compute optical flow with multi-scale optimization.
        
        Args:
            prev_gray: Previous grayscale frame [H, W]
            curr_gray: Current grayscale frame [H, W]
        
        Returns:
            flow: Optical flow [H, W, 2]
        """
        h, w = prev_gray.shape
        
        # Downscale if needed
        if self.scale < 1.0:
            new_h = int(h * self.scale)
            new_w = int(w * self.scale)
            prev_small = cv2.resize(prev_gray, (new_w, new_h), interpolation=cv2.INTER_AREA)
            curr_small = cv2.resize(curr_gray, (new_w, new_h), interpolation=cv2.INTER_AREA)
        else:
            prev_small = prev_gray
            curr_small = curr_gray
        
        # Compute flow at lower resolution
        flow_small = cv2.calcOpticalFlowFarneback(
            prev_small, curr_small, None,
            pyr_scale=self.pyr_scale,
            levels=self.levels,
            winsize=self.winsize,
            iterations=self.iterations,
            poly_n=5,
            poly_sigma=1.2,
            flags=0
        )
        
        # Scale up flow and adjust magnitude
        if self.scale < 1.0:
            flow = cv2.resize(flow_small, (w, h), interpolation=cv2.INTER_LINEAR)
            flow = flow / self.scale  # Adjust flow magnitude
        else:
            flow = flow_small
        
        return flow
    
    def compute_flow_parallel(
        self, 
        prev_gray: np.ndarray, 
        curr_gray: np.ndarray,
        num_tiles: int = 4
    ) -> np.ndarray:
        """
        Compute optical flow with parallel tile processing.
        
        Useful for very large images (4K+) where single-threaded
        processing becomes a bottleneck.
        
        Args:
            prev_gray: Previous grayscale frame
            curr_gray: Current grayscale frame
            num_tiles: Number of tiles (2x2 = 4, 3x3 = 9)
        
        Returns:
            flow: Merged optical flow
        """
        h, w = prev_gray.shape
        tiles_per_side = int(np.sqrt(num_tiles))
        tile_h = h // tiles_per_side
        tile_w = w // tiles_per_side
        
        def compute_tile(coords):
            y1, y2, x1, x2 = coords
            prev_tile = prev_gray[y1:y2, x1:x2]
            curr_tile = curr_gray[y1:y2, x1:x2]
            tile_flow = cv2.calcOpticalFlowFarneback(
                prev_tile, curr_tile, None,
                pyr_scale=self.pyr_scale,
                levels=self.levels,
                winsize=self.winsize,
                iterations=self.iterations,
                poly_n=5, poly_sigma=1.2, flags=0
            )
            return (coords, tile_flow)
        
        # Generate tile coordinates
        tile_coords = []
        for i in range(tiles_per_side):
            for j in range(tiles_per_side):
                y1 = i * tile_h
                y2 = (i + 1) * tile_h if i < tiles_per_side - 1 else h
                x1 = j * tile_w
                x2 = (j + 1) * tile_w if j < tiles_per_side - 1 else w
                tile_coords.append((y1, y2, x1, x2))
        
        # Process in parallel
        results = list(self._executor.map(compute_tile, tile_coords))
        
        # Merge tiles
        flow = np.zeros((h, w, 2), dtype=np.float32)
        for coords, tile_flow in results:
            y1, y2, x1, x2 = coords
            flow[y1:y2, x1:x2] = tile_flow
        
        return flow
    
    def is_gpu_enabled(self) -> bool:
        return False
    
    def __del__(self):
        self._executor.shutdown(wait=False)
