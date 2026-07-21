import logging
import torch
import numpy as np
from typing import Dict, Any, Tuple
from .base import BaseSegmenter
from core.hardware import free_gpu_memory, compute_adaptive_tiles, ensure_gpu_device

try:
    from cellpose import models as cp_models
    _CELLPOSE_V4 = hasattr(cp_models, 'MODEL_NAMES') and 'cpsam_v2' in cp_models.MODEL_NAMES
except ImportError:
    cp_models = None
    _CELLPOSE_V4 = False

logger = logging.getLogger("CellObjectDetect.OmniposeEngine")


class OmniposeSegmenter(BaseSegmenter):
    def __init__(self, model_type: str = "cpsam_v2", use_gpu: bool = True):
        super().__init__(model_type=model_type, use_gpu=use_gpu)
        self.model = None
        self.is_native_omnipose = False
        self.device = "cpu"
        self._load_model()

    def _load_model(self):
        try:
            import omnipose.models as omni_models
            logger.info(f"Loading native Omnipose model '{self.model_type}' (GPU={self.use_gpu})...")
            self.model = omni_models.Omnipose(gpu=self.use_gpu, model_type=self.model_type)
            self.is_native_omnipose = True
            self.device = "cuda" if self.use_gpu and __import__('torch').cuda.is_available() else "cpu"
            logger.info(f"Native Omnipose loaded on {self.device}.")
            return
        except ImportError:
            logger.warning("Omnipose not installed; falling back to Cellpose with default model.")
        except Exception as e:
            logger.warning(f"Omnipose init failed ({e}); falling back to Cellpose.")

        if cp_models is None:
            raise RuntimeError("Neither Omnipose nor Cellpose are available.")

        free_gpu_memory()
        device_str = ensure_gpu_device() if self.use_gpu else "cpu"
        self.device = device_str
        device_obj = torch.device(device_str)

        try:
            kwargs = {"gpu": self.use_gpu, "device": device_obj}
            if _CELLPOSE_V4:
                kwargs["pretrained_model"] = self.model_type
            else:
                kwargs["model_type"] = self.model_type

            self.model = cp_models.CellposeModel(**kwargs)
            self.is_native_omnipose = False
            logger.info(f"Cellpose fallback model '{self.model_type}' loaded on {self.device}.")
        except Exception as ex:
            logger.error(f"Fallback init failed: {ex}")
            kwargs = {"gpu": self.use_gpu, "device": device_obj}
            if _CELLPOSE_V4:
                kwargs["pretrained_model"] = "cpsam_v2"
            else:
                kwargs["model_type"] = "cyto3"
            self.model = cp_models.CellposeModel(**kwargs)
            self.model_type = "cpsam_v2"
            self.is_native_omnipose = False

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

        try:
            if self.is_native_omnipose:
                res = self.model.eval(
                    image,
                    diameter=eval_diameter,
                    flow_threshold=flow_threshold,
                    cellprob_threshold=cellprob_threshold,
                    channels=chan
                )
            else:
                res = self.model.eval(
                    image,
                    diameter=eval_diameter,
                    flow_threshold=flow_threshold,
                    cellprob_threshold=cellprob_threshold,
                    channels=chan
                )

            if isinstance(res, tuple):
                masks = res[0]
                flows = res[1] if len(res) > 1 else None
                styles = res[2] if len(res) > 2 else None
                diams = res[3] if len(res) > 3 else eval_diameter
            else:
                masks = res
                flows, styles, diams = None, None, eval_diameter

        except RuntimeError as e:
            logger.warning(f"GPU OOM in eval, applying tiling: {e}")
            masks, flows, styles, diams = self._segment_tiled(
                image, eval_diameter, flow_threshold, cellprob_threshold, tile_size, chan
            )
        except Exception as err:
            logger.error(f"Eval error: {err}. Attempting tiled fallback...")
            masks, flows, styles, diams = self._segment_tiled(
                image, eval_diameter, flow_threshold, cellprob_threshold, tile_size, chan
            )

        num_cells = int(np.max(masks)) if masks is not None and masks.size > 0 else 0
        free_gpu_memory()

        return {
            "masks": masks.astype(np.int32) if masks is not None else np.zeros((height, width), dtype=np.int32),
            "flows": flows, "styles": styles, "diams": diams,
            "num_cells": num_cells, "engine": "omnipose", "model_type": self.model_type,
            "device": self.device
        }

    def _segment_tiled(
        self, image, diameter, flow_threshold, cellprob_threshold, tile_size, channels
    ):
        height, width = image.shape[:2]
        tiles = compute_adaptive_tiles((height, width), tile_size=tile_size, overlap=0.3)
        combined = np.zeros((height, width), dtype=np.int32)
        current_max_id = 0

        for ymin, ymax, xmin, xmax in tiles:
            patch = image[ymin:ymax, xmin:xmax]
            try:
                p_eval = self.model.eval(
                    patch, diameter=diameter, flow_threshold=flow_threshold,
                    cellprob_threshold=cellprob_threshold, channels=channels
                )
                p_masks = p_eval[0] if isinstance(p_eval, tuple) else p_eval
            except Exception as e:
                logger.warning(f"Tile failed ({ymin}:{ymax},{xmin}:{xmax}): {e}")
                continue

            if p_masks is not None and np.max(p_masks) > 0:
                p_masks = p_masks.astype(np.int32)
                valid = p_masks > 0
                p_masks[valid] += current_max_id
                combined[ymin:ymax, xmin:xmax] = np.where(
                    valid, p_masks, combined[ymin:ymax, xmin:xmax]
                )
                current_max_id = int(np.max(combined))
            free_gpu_memory()

        return combined, None, None, float(diameter or 30.0)
