"""
Cell Morphological & Bio-Descriptive Metrics Module (Explainable AI / XAI).

Modular sub-package:
  - overlap.py    : Spatial overlap/collision detection between cells
  - centroid.py   : Center-of-mass computation via image moments
  - morphology.py : Shape features (area, perimeter, circularity, solidity, etc.)
  - intensity.py  : Pixel intensity statistics (mean, min/max, std, integrated)
"""

import cv2
import numpy as np
from typing import List, Dict, Any

from config import NOT_CALCULATED_LABEL
from .overlap import detect_overlapping_cells, apply_watershed_separation
from .centroid import compute_centroid
from .morphology import compute_morphology
from .intensity import compute_intensity


def compute_cell_metrics(
    image: np.ndarray,
    masks: np.ndarray,
    model_name: str = "Cellpose"
) -> List[Dict[str, Any]]:
    if image.ndim == 3:
        gray_image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        gray_image = image

    masks = apply_watershed_separation(masks)
    overlap_dict = detect_overlapping_cells(masks)
    unique_ids = np.unique(masks)
    unique_ids = unique_ids[unique_ids > 0]

    results = []

    for cell_id in unique_ids:
        cell_id = int(cell_id)
        binary_mask = (masks == cell_id).astype(np.uint8)
        ys, xs = np.where(binary_mask > 0)
        if len(ys) == 0:
            continue

        centroid = compute_centroid(binary_mask)
        is_overlapping = overlap_dict.get(cell_id, False)

        if is_overlapping:
            xai_details = {
                "centroid": centroid["xai"],
                "overlap": "Overlapping bounding boxes and dilated boundaries detected. Values overriden for safety."
            }
            record = {
                "Cell ID": cell_id,
                "Model Engine": model_name,
                "Centroid X (px)": round(centroid["cx"], 2),
                "Centroid Y (px)": round(centroid["cy"], 2),
                "Overlap Status": "Overlapping / Stacked Cells",
                "Area (sq px)": NOT_CALCULATED_LABEL,
                "Perimeter (px)": NOT_CALCULATED_LABEL,
                "Circularity": NOT_CALCULATED_LABEL,
                "Regularity / Solidity": NOT_CALCULATED_LABEL,
                "Aspect Ratio": NOT_CALCULATED_LABEL,
                "Eccentricity": NOT_CALCULATED_LABEL,
                "Mean Intensity": NOT_CALCULATED_LABEL,
                "Min Intensity": NOT_CALCULATED_LABEL,
                "Max Intensity": NOT_CALCULATED_LABEL,
                "Std Intensity": NOT_CALCULATED_LABEL,
                "Integrated Intensity": NOT_CALCULATED_LABEL,
                "is_overlapping": True,
                "xai_details": xai_details
            }
            results.append(record)
            continue

        morphology = compute_morphology(binary_mask)
        intensity = compute_intensity(gray_image, binary_mask)

        xai_details = {
            "centroid": centroid["xai"],
            "area": morphology["xai"]["area"],
            "perimeter": morphology["xai"]["perimeter"],
            "circularity": morphology["xai"]["circularity"],
            "solidity": morphology["xai"]["solidity"],
            "aspect_ratio": morphology["xai"]["aspect_ratio"],
            "eccentricity": morphology["xai"]["eccentricity"],
            "mean_intensity": intensity["xai"]["mean_intensity"],
            "min_max_intensity": intensity["xai"]["min_max_intensity"],
            "std_intensity": intensity["xai"]["std_intensity"],
            "integrated_intensity": intensity["xai"]["integrated_intensity"]
        }

        record = {
            "Cell ID": cell_id,
            "Model Engine": model_name,
            "Centroid X (px)": round(centroid["cx"], 2),
            "Centroid Y (px)": round(centroid["cy"], 2),
            "Overlap Status": "Single Instance",
            "Area (sq px)": round(morphology["area"], 2),
            "Perimeter (px)": round(morphology["perimeter"], 2),
            "Circularity": round(morphology["circularity"], 4),
            "Regularity / Solidity": round(morphology["solidity"], 4),
            "Aspect Ratio": round(morphology["aspect_ratio"], 4),
            "Eccentricity": round(morphology["eccentricity"], 4),
            "Mean Intensity": round(intensity["mean"], 2),
            "Min Intensity": round(intensity["min"], 2),
            "Max Intensity": round(intensity["max"], 2),
            "Std Intensity": round(intensity["std"], 2),
            "Integrated Intensity": round(intensity["integrated"], 2),
            "is_overlapping": False,
            "xai_details": xai_details
        }
        results.append(record)

    return results
