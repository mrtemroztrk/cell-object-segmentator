import gc
import os
import logging
import numpy as np
import torch
from typing import Tuple, List, Dict, Any

logger = logging.getLogger("CellObjectDetect.Hardware")

_CUDA_INITIALIZED = False


def _ensure_cuda():
    global _CUDA_INITIALIZED
    if not _CUDA_INITIALIZED and torch.cuda.is_available():
        try:
            torch.cuda.synchronize()
            _ = torch.tensor([0], device='cuda')
            _CUDA_INITIALIZED = True
        except Exception as e:
            logger.warning(f"CUDA init warning: {e}")


def get_gpu_info() -> Dict[str, Any]:
    _ensure_cuda()
    cuda_available = torch.cuda.is_available()
    device_name = "CPU"
    vram_total_gb = 0.0
    vram_allocated_gb = 0.0
    vram_free_gb = 0.0
    vram_reserved_gb = 0.0
    ram_total_gb = 0.0
    ram_used_gb = 0.0
    ram_percent = 0.0

    if cuda_available:
        try:
            device_name = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            vram_total_bytes = props.total_memory
            vram_total_gb = round(vram_total_bytes / (1024**3), 2)
            vram_allocated_gb = round(torch.cuda.memory_allocated(0) / (1024**3), 3)
            vram_reserved_gb = round(torch.cuda.memory_reserved(0) / (1024**3), 3)
            # Query free VRAM
            try:
                free_bytes, total_bytes = torch.cuda.mem_get_info(0)
                vram_free_gb = round(free_bytes / (1024**3), 3)
            except (AttributeError, RuntimeError):
                vram_free_gb = round(vram_total_gb - vram_allocated_gb, 3)
            # Prefer pynvml if available for driver-level accuracy
            try:
                import pynvml
                pynvml.nvmlInit()
                handle = pynvml.nvmlDeviceGetHandleByIndex(0)
                mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
                vram_free_gb = round(mem_info.free / (1024**3), 3)
                vram_allocated_gb = round((vram_total_bytes - mem_info.free) / (1024**3), 3)
                pynvml.nvmlShutdown()
            except (ImportError, Exception):
                pass
        except Exception as e:
            logger.warning(f"GPU property error: {e}")

    try:
        import psutil
        ram = psutil.virtual_memory()
        ram_total_gb = round(ram.total / (1024**3), 2)
        ram_used_gb = round(ram.used / (1024**3), 2)
        ram_percent = round(ram.percent, 1)
    except ImportError:
        pass

    return {
        "cuda_available": cuda_available,
        "device_name": device_name,
        "vram_total_gb": vram_total_gb,
        "vram_allocated_gb": vram_allocated_gb,
        "vram_free_gb": vram_free_gb,
        "vram_reserved_gb": vram_reserved_gb,
        "ram_total_gb": ram_total_gb,
        "ram_used_gb": ram_used_gb,
        "ram_percent": ram_percent,
        "recommended_device": "cuda" if cuda_available else "cpu"
    }


def free_gpu_memory():
    gc.collect()
    if torch.cuda.is_available():
        _ensure_cuda()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
    logger.debug("GPU memory cleared.")


def ensure_gpu_device() -> str:
    _ensure_cuda()
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def compute_adaptive_tiles(image_shape: Tuple[int, int], tile_size: int = 512, overlap: float = 0.2) -> List[Tuple[int, int, int, int]]:
    height, width = image_shape[:2]

    if height <= tile_size and width <= tile_size:
        return [(0, height, 0, width)]

    stride = int(tile_size * (1.0 - overlap))
    tiles = []

    for y in range(0, height, stride):
        for x in range(0, width, stride):
            ymax = min(y + tile_size, height)
            xmax = min(x + tile_size, width)
            ymin = max(0, ymax - tile_size)
            xmin = max(0, xmax - tile_size)
            tiles.append((ymin, ymax, xmin, xmax))

    return tiles
