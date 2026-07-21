import logging
import torch
import numpy as np
from typing import Dict, Any, Tuple
from cellpose import models as cp_models
from .base import BaseSegmenter
from core.hardware import free_gpu_memory, compute_adaptive_tiles, ensure_gpu_device

logger = logging.getLogger("CellObjectDetect.CellposeEngine")


_CELLPOSE_V4 = hasattr(cp_models, 'MODEL_NAMES') and 'cpsam_v2' in cp_models.MODEL_NAMES
_DEFAULT_MODEL = "cpsam_v2" if _CELLPOSE_V4 else "cyto3"


class CellposeSegmenter(BaseSegmenter):
    def __init__(self, model_type: str = _DEFAULT_MODEL, use_gpu: bool = True):
        super().__init__(model_type=model_type, use_gpu=use_gpu)
        self.model = None
        self.device = "cpu"
        self._load_model()

    def _get_model_kwargs(self):
        device_str = ensure_gpu_device() if self.use_gpu else "cpu"
        self.device = device_str
        device_obj = torch.device(device_str)
        if _CELLPOSE_V4:
            return {"gpu": self.use_gpu, "pretrained_model": self.model_type, "device": device_obj}
        else:
            return {"gpu": self.use_gpu, "model_type": self.model_type}

    def _load_model(self):
        free_gpu_memory()
        try:
            kwargs = self._get_model_kwargs()
            logger.info(f"Loading model '{self.model_type}' (device={self.device})...")
            self.model = cp_models.CellposeModel(**kwargs)
            logger.info(f"Cellpose model '{self.model_type}' loaded on {self.device}.")
        except Exception as e:
            logger.error(f"Failed to load '{self.model_type}': {e}")
            fallback_device = torch.device(ensure_gpu_device() if self.use_gpu else "cpu")
            self.model = cp_models.CellposeModel(
                gpu=self.use_gpu,
                pretrained_model=_DEFAULT_MODEL if _CELLPOSE_V4 else "cyto3",
                device=fallback_device
            )
            self.model_type = _DEFAULT_MODEL
            self.device = str(fallback_device)

    def segment(
        self,
        image: np.ndarray,
        diameter: float = 30.0,
        flow_threshold: float = 0.4,
        cellprob_threshold: float = -1.0,
        tile_size: int = 512,
        channels: Tuple[int, int] = (0, 0)
    ) -> Dict[str, Any]:
        free_gpu_memory()
        height, width = image.shape[:2]
        chan = list(channels)
        eval_diameter = None if diameter <= 0 else float(diameter)

        if height > tile_size or width > tile_size:
            logger.info(f"Tiling enabled: {width}x{height} > {tile_size}px")
            masks, flows, styles, diams = self._segment_tiled(
                image, eval_diameter, flow_threshold, cellprob_threshold, tile_size, chan
            )
        else:
            try:
                eval_res = self.model.eval(
                    image,
                    diameter=eval_diameter,
                    flow_threshold=flow_threshold,
                    cellprob_threshold=cellprob_threshold,
                    channels=chan,
                    do_3D=False
                )
            except RuntimeError as e:
                logger.warning(f"GPU OOM during eval, retrying with tiling: {e}")
                masks, flows, styles, diams = self._segment_tiled(
                    image, eval_diameter, flow_threshold, cellprob_threshold, tile_size, chan
                )
                num_cells = int(np.max(masks)) if masks is not None else 0
                free_gpu_memory()
                return {
                    "masks": masks.astype(np.int32) if masks is not None else np.zeros((height, width), dtype=np.int32),
                    "flows": flows, "styles": styles, "diams": diams,
                    "num_cells": num_cells, "engine": "cellpose", "model_type": self.model_type,
                    "device": self.device
                }

            if isinstance(eval_res, tuple):
                masks = eval_res[0]
                flows = eval_res[1] if len(eval_res) > 1 else None
                styles = eval_res[2] if len(eval_res) > 2 else None
                diams = eval_res[3] if len(eval_res) > 3 else float(diameter or 30.0)
            else:
                masks = eval_res
                flows, styles, diams = None, None, float(diameter or 30.0)

        num_cells = int(np.max(masks)) if masks is not None else 0
        free_gpu_memory()
        return {
            "masks": masks.astype(np.int32) if masks is not None else np.zeros((height, width), dtype=np.int32),
            "flows": flows, "styles": styles, "diams": diams,
            "num_cells": num_cells, "engine": "cellpose", "model_type": self.model_type,
            "device": self.device
        }

    def _segment_tiled(
        self,
        image: np.ndarray,
        diameter: float,
        flow_threshold: float,
        cellprob_threshold: float,
        tile_size: int,
        channels: list
    ) -> Tuple[np.ndarray, Any, Any, float]:
        height, width = image.shape[:2]
        overlap = 0.3
        tiles = compute_adaptive_tiles((height, width), tile_size=tile_size, overlap=overlap)
        combined_masks = np.zeros((height, width), dtype=np.int32)
        current_max_id = 0

        for ymin, ymax, xmin, xmax in tiles:
            patch = image[ymin:ymax, xmin:xmax]
            try:
                p_eval = self.model.eval(
                    patch,
                    diameter=diameter,
                    flow_threshold=flow_threshold,
                    cellprob_threshold=cellprob_threshold,
                    channels=channels,
                    do_3D=False
                )
                if isinstance(p_eval, tuple):
                    p_masks = p_eval[0]
                else:
                    p_masks = p_eval
            except Exception as e:
                logger.warning(f"Tile eval failed at ({ymin}:{ymax},{xmin}:{xmax}): {e}")
                continue

            if p_masks is not None and np.max(p_masks) > 0:
                p_masks = p_masks.astype(np.int32)
                valid_mask = p_masks > 0
                p_masks[valid_mask] += current_max_id
                combined_masks[ymin:ymax, xmin:xmax] = np.where(
                    valid_mask, p_masks, combined_masks[ymin:ymax, xmin:xmax]
                )
                current_max_id = int(np.max(combined_masks))
            free_gpu_memory()

        return combined_masks, None, None, float(diameter or 30.0)
