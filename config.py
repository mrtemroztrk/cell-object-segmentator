"""
Global Application Configuration for Cell Object Detect V2.
Centralizes default paths, model parameters, hardware constraints, and API settings.
"""

from pathlib import Path
import os

# Base Directories
BASE_DIR = Path(__file__).resolve().parent
UPLOADS_DIR = BASE_DIR / "data" / "uploads"
RESULTS_DIR = BASE_DIR / "data" / "results"
WEIGHTS_DIR = BASE_DIR / "models" / "weights"

# Ensure runtime directories exist
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)

# Set environment variable so cellpose looks in local project weights directory
os.environ["CELLPOSE_LOCAL_MODELS_PATH"] = str(WEIGHTS_DIR)

# Application Server Settings
HOST = "127.0.0.1"
PORT = 8560

# Hardware & Memory Safety Configuration (Optimized for GTX 1650 Ti - 4GB VRAM)
MAX_VRAM_GB = 4.0
DEFAULT_TILE_SIZE = 512
DEFAULT_TILE_OVERLAP = 0.2
GPU_BATCH_SIZE = 1

# Model Defaults (Cellpose v4 SAM-based models)
DEFAULT_MODEL_ENGINE = "cellpose"  # "cellpose" or "omnipose"
DEFAULT_CELLPOSE_MODEL = "cpsam_v2"   # cpsam_v2, cpdino, cpdino-vitb, cpsam
DEFAULT_OMNIPOSE_MODEL = "cpsam_v2"   # Omnipose not installed; falls back to Cellpose v4

# Default High-Precision Segmentation Settings
DEFAULT_DIAMETER = 30.0    # 0.0 for auto-detection
DEFAULT_FLOW_THRESHOLD = 0.4 # Lower = stricter flow enforcement, higher = fine boundary sensitivity
DEFAULT_CELLPROB_THRESHOLD = -1.0 # Sensitivity for object boundary detection (-6.0 to 6.0)

# Overlap & Extraction Settings
OVERLAP_INTERSECTION_RATIO_THRESHOLD = 0.15  # Minimum overlap ratio to flag cell collision
NOT_CALCULATED_LABEL = "Not Calculated, cells override"
