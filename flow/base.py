"""
Flow Backend Abstract Base Class

Defines the interface for optical flow computation backends.
"""

from abc import ABC, abstractmethod
import numpy as np


class FlowBackend(ABC):
    """
    Abstract base class for optical flow backends.
    
    All flow backends must implement the `compute_flow` method.
    This allows the library to swap between CPU/GPU implementations transparently.
    """
    
    @abstractmethod
    def compute_flow(self, prev_gray: np.ndarray, curr_gray: np.ndarray) -> np.ndarray:
        """
        Compute dense optical flow between two grayscale frames.
        
        Args:
            prev_gray: Previous frame (grayscale, uint8, shape [H, W])
            curr_gray: Current frame (grayscale, uint8, shape [H, W])
        
        Returns:
            flow: Optical flow field, shape [H, W, 2] where flow[..., 0] is dx
                  and flow[..., 1] is dy (in pixels)
        """
        pass
    
    @abstractmethod
    def is_gpu_enabled(self) -> bool:
        """Check if this backend uses GPU acceleration."""
        pass
    
    @property
    def name(self) -> str:
        """Backend name for logging."""
        return self.__class__.__name__
