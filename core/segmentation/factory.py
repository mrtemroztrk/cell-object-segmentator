"""
Segmenter Factory Module.
Provides centralized factory method to create and switch between Cellpose and Omnipose engines.
"""

import logging
from typing import Dict, Type
from .base import BaseSegmenter
from .cellpose_engine import CellposeSegmenter
from .omnipose_engine import OmniposeSegmenter

logger = logging.getLogger("CellObjectDetect.Factory")


class SegmenterFactory:
    """
    Factory class for instantiating segmentation models.
    Supports easy switching between 'cellpose' and 'omnipose' models.
    """

    _cache: Dict[str, BaseSegmenter] = {}

    @classmethod
    def get_segmenter(
        self,
        engine_type: str = "cellpose",
        model_type: str = "cyto3",
        use_gpu: bool = True,
        use_cache: bool = True
    ) -> BaseSegmenter:
        """
        Retrieves or instantiates a segmenter instance.

        Args:
            engine_type: 'cellpose' or 'omnipose'
            model_type: Specific model checkpoint name (e.g. 'cyto3', 'omni_bact')
            use_gpu: Enable CUDA GPU acceleration
            use_cache: Reuse existing segmenter instance if available

        Returns:
            BaseSegmenter instance
        """
        engine_type = engine_type.lower().strip()
        cache_key = f"{engine_type}_{model_type}_{use_gpu}"

        if use_cache and cache_key in self._cache:
            return self._cache[cache_key]

        logger.info(f"Instantiating segmenter: engine='{engine_type}', model='{model_type}', gpu={use_gpu}")

        if engine_type == "cellpose":
            segmenter = CellposeSegmenter(model_type=model_type, use_gpu=use_gpu)
        elif engine_type == "omnipose":
            segmenter = OmniposeSegmenter(model_type=model_type, use_gpu=use_gpu)
        else:
            logger.warning(f"Unknown engine_type '{engine_type}'. Falling back to Cellpose.")
            segmenter = CellposeSegmenter(model_type="cyto3", use_gpu=use_gpu)

        if use_cache:
            self._cache[cache_key] = segmenter

        return segmenter
