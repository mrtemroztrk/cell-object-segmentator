"""
Abstract Base Segmenter Definition.
Defines unified interface for all segmentation engines (Cellpose, Omnipose, etc.).
"""

from abc import ABC, abstractmethod
import numpy as np
from typing import Dict, Any, Tuple


class BaseSegmenter(ABC):
    """
    Abstract Base Class for deep-learning segmentation models.
    Guarantees consistent output format across Cellpose and Omnipose engines.
    """

    def __init__(self, model_type: str = "cyto3", use_gpu: bool = True):
        self.model_type = model_type
        self.use_gpu = use_gpu

    @abstractmethod
    def segment(
        self,
        image: np.ndarray,
        diameter: float = 30.0,
        flow_threshold: float = 0.4,
        cellprob_threshold: float = -1.0,
        tile_size: int = 512,
        channels: Tuple[int, int] = (0, 0)
    ) -> Dict[str, Any]:
        """
        Executes model segmentation on an input image array.

        Returns dict containing:
        - 'masks': np.ndarray (H, W) uint32 integer mask where each cell has unique ID
        - 'flows': RGB flow visualization array or list of flows
        - 'styles': Style vector or representation
        - 'diams': Estimated diameter
        - 'num_cells': Count of detected cell instances
        """
        pass
