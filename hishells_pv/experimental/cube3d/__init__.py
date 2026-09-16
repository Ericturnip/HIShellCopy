"""Compact 3D cube benchmark architecture (training intentionally absent)."""

from .config import CubePatchSpec
from .model import CompactUNet3D

__all__ = ["CompactUNet3D", "CubePatchSpec"]
