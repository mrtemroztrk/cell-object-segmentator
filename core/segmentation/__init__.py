"""
Segmentation engine package.
Contains abstract base definitions, Cellpose and Omnipose engine wrappers, and factory.
"""

from .base import BaseSegmenter
from .factory import SegmenterFactory

__all__ = ["BaseSegmenter", "SegmenterFactory"]
