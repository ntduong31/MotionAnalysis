"""
GPU Optical Flow Backend using PyTorch CUDA

High-performance optical flow computation on NVIDIA GPUs.
Falls back to CPU if CUDA is not available.
"""

import numpy as np
import cv2
from typing import Optional

from .base import FlowBackend

# Check PyTorch CUDA availability
_torch_cuda_available = False
_torch = None
try:
    import torch
    _torch = torch
    _torch_cuda_available = torch.cuda.is_available()
except ImportError:
    pass


def is_cuda_available() -> bool:
    """Check if CUDA is available for GPU acceleration."""
    return _torch_cuda_available


class GPUTorchFlow(FlowBackend):
    """
    GPU-accelerated Optical Flow using PyTorch CUDA.
    
    Uses a Lucas-Kanade style gradient-based approach optimized for GPU.
    Falls back to CPU Farneback if CUDA is not available.
    
    Args:
        use_gpu: Enable GPU acceleration (auto-detect if True)
        scale: Resolution scale for downsampling (0.25 = 4x smaller)
        device: PyTorch device ("cuda", "cuda:0", etc.)
    
    Performance:
        - GPU (RTX 4070): ~2ms for 1080p
        - CPU fallback: ~15-20ms for 1080p
    """
    
    def __init__(
        self,
        use_gpu: bool = True,
        scale: float = 0.25,
        device: Optional[str] = None
    ):
        self.scale = scale
        self.use_gpu = use_gpu and _torch_cuda_available
        
        if self.use_gpu and _torch is not None:
            self.device = device or "cuda"
            # Warm up GPU
            try:
                _ = _torch.zeros(1, device=self.device)
            except Exception:
                self.use_gpu = False
                self.device = "cpu"
        else:
            self.device = "cpu"
            self.use_gpu = False
        
        # Pre-allocate Sobel kernels for gradient computation
        if self.use_gpu and _torch is not None:
            self._sobel_x = _torch.tensor(
                [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], 
                dtype=_torch.float32, device=self.device
            ).view(1, 1, 3, 3)
            self._sobel_y = _torch.tensor(
                [[-1, -2, -1], [0, 0, 0], [1, 2, 1]], 
                dtype=_torch.float32, device=self.device
            ).view(1, 1, 3, 3)
    
    def compute_flow(self, prev_gray: np.ndarray, curr_gray: np.ndarray) -> np.ndarray:
        """
        Compute optical flow (GPU or CPU fallback).
        
        Args:
            prev_gray: Previous grayscale frame [H, W]
            curr_gray: Current grayscale frame [H, W]
        
        Returns:
            flow: Optical flow [H, W, 2]
        """
        if self.use_gpu:
            return self._compute_flow_gpu(prev_gray, curr_gray)
        else:
            return self._compute_flow_cpu(prev_gray, curr_gray)
    
    def _compute_flow_gpu(self, prev: np.ndarray, curr: np.ndarray) -> np.ndarray:
        """Compute flow on GPU using PyTorch."""
        h_orig, w_orig = prev.shape
        
        # Downscale
        if self.scale < 1.0:
            h_new = int(h_orig * self.scale)
            w_new = int(w_orig * self.scale)
            prev_small = cv2.resize(prev, (w_new, h_new), interpolation=cv2.INTER_AREA)
            curr_small = cv2.resize(curr, (w_new, h_new), interpolation=cv2.INTER_AREA)
        else:
            prev_small = prev
            curr_small = curr
            h_new, w_new = h_orig, w_orig
        
        # Convert to tensors
        prev_t = _torch.from_numpy(prev_small.astype(np.float32) / 255.0)
        curr_t = _torch.from_numpy(curr_small.astype(np.float32) / 255.0)
        prev_t = prev_t.unsqueeze(0).unsqueeze(0).to(self.device)  # [1, 1, H, W]
        curr_t = curr_t.unsqueeze(0).unsqueeze(0).to(self.device)
        
        # Compute spatial gradients
        Ix = _torch.nn.functional.conv2d(prev_t, self._sobel_x, padding=1)
        Iy = _torch.nn.functional.conv2d(prev_t, self._sobel_y, padding=1)
        
        # Temporal gradient
        It = curr_t - prev_t
        
        # Solve Lucas-Kanade in local windows
        window_size = 5
        kernel = _torch.ones(1, 1, window_size, window_size, device=self.device)
        kernel = kernel / (window_size * window_size)
        
        Ix2 = _torch.nn.functional.conv2d(Ix * Ix, kernel, padding=window_size // 2)
        Iy2 = _torch.nn.functional.conv2d(Iy * Iy, kernel, padding=window_size // 2)
        IxIy = _torch.nn.functional.conv2d(Ix * Iy, kernel, padding=window_size // 2)
        IxIt = _torch.nn.functional.conv2d(Ix * It, kernel, padding=window_size // 2)
        IyIt = _torch.nn.functional.conv2d(Iy * It, kernel, padding=window_size // 2)
        
        # Solve 2x2 system
        det = Ix2 * Iy2 - IxIy * IxIy
        det = _torch.clamp(det, min=1e-6)  # Avoid division by zero
        
        u = -(Iy2 * IxIt - IxIy * IyIt) / det
        v = -(Ix2 * IyIt - IxIy * IxIt) / det
        
        # Stack and convert back
        flow_small = _torch.stack([u.squeeze(), v.squeeze()], dim=-1)
        flow_small = flow_small.cpu().numpy()
        
        # Scale up flow
        if self.scale < 1.0:
            flow = cv2.resize(flow_small, (w_orig, h_orig), interpolation=cv2.INTER_LINEAR)
            flow = flow / self.scale
        else:
            flow = flow_small
        
        return flow.astype(np.float32)
    
    def _compute_flow_cpu(self, prev: np.ndarray, curr: np.ndarray) -> np.ndarray:
        """CPU fallback using OpenCV Farneback."""
        h, w = prev.shape
        
        if self.scale < 1.0:
            new_h = int(h * self.scale)
            new_w = int(w * self.scale)
            prev_small = cv2.resize(prev, (new_w, new_h), interpolation=cv2.INTER_AREA)
            curr_small = cv2.resize(curr, (new_w, new_h), interpolation=cv2.INTER_AREA)
        else:
            prev_small = prev
            curr_small = curr
        
        flow_small = cv2.calcOpticalFlowFarneback(
            prev_small, curr_small, None,
            pyr_scale=0.5, levels=3, winsize=15,
            iterations=3, poly_n=5, poly_sigma=1.2, flags=0
        )
        
        if self.scale < 1.0:
            flow = cv2.resize(flow_small, (w, h), interpolation=cv2.INTER_LINEAR)
            flow = flow / self.scale
        else:
            flow = flow_small
        
        return flow
    
    def is_gpu_enabled(self) -> bool:
        return self.use_gpu
    
    @property
    def device_info(self) -> str:
        """Get GPU device information."""
        if self.use_gpu and _torch is not None:
            try:
                name = _torch.cuda.get_device_name(0)
                mem = _torch.cuda.get_device_properties(0).total_memory / 1e9
                return f"{name} ({mem:.1f} GB)"
            except Exception:
                pass
        return "CPU"
