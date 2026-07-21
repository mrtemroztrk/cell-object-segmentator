import cv2
import numpy as np


def compute_morphology(binary_mask: np.ndarray) -> dict:
    area = float(np.sum(binary_mask))
    perimeter = 0.0
    hull_area = area
    solidity = 1.0
    circularity = 1.0
    major_axis = 1.0
    minor_axis = 1.0
    aspect_ratio = 1.0
    eccentricity = 0.0

    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if len(contours) > 0:
        cnt = max(contours, key=cv2.contourArea)
        perimeter = float(cv2.arcLength(cnt, True))

        hull = cv2.convexHull(cnt)
        hull_area = float(cv2.contourArea(hull))
        solidity = float(area / hull_area) if hull_area > 0 else 1.0

        if perimeter > 0:
            circularity = float((4 * np.pi * area) / (perimeter ** 2))
            circularity = min(1.0, max(0.0, circularity))

        if len(cnt) >= 5:
            (_, (d1, d2), _) = cv2.fitEllipse(cnt)
            major_axis = float(max(d1, d2))
            minor_axis = float(min(d1, d2))
            aspect_ratio = float(major_axis / minor_axis) if minor_axis > 0 else 1.0
            eccentricity = float(np.sqrt(1.0 - (minor_axis / major_axis) ** 2)) if major_axis > 0 else 0.0

    return {
        "area": area,
        "perimeter": perimeter,
        "circularity": circularity,
        "solidity": solidity,
        "aspect_ratio": aspect_ratio,
        "eccentricity": eccentricity,
        "major_axis": major_axis,
        "minor_axis": minor_axis,
        "hull_area": hull_area,
        "xai": {
            "area": f"Area = Σ (1) = {int(area)} sq px",
            "perimeter": f"Perimeter = Contour Arc Length = {perimeter:.2f} px",
            "circularity": f"C = (4 × π × A) / P² = (4 × 3.1416 × {area:.1f}) / ({perimeter:.2f}²) = {circularity:.4f}",
            "solidity": f"S = Area / ConvexHullArea = {area:.1f} / {hull_area:.1f} = {solidity:.4f}",
            "aspect_ratio": f"AR = MajorAxis / MinorAxis = {major_axis:.2f} / {minor_axis:.2f} = {aspect_ratio:.4f}",
            "eccentricity": f"e = √(1 - (b/a)²) = √(1 - ({minor_axis:.2f}/{major_axis:.2f})²) = {eccentricity:.4f}"
        }
    }
