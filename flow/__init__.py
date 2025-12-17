"""
Optical Flow Backends

Pluggable backends for optical flow computation.
"""

from .base import FlowBackend
from .cpu_farneback import CPUFarnebackFlow
from .gpu_torch import GPUTorchFlow

__all__ = [
    "FlowBackend",
    "CPUFarnebackFlow",
    "GPUTorchFlow",
]
