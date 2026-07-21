import cv2
import numpy as np


def compute_centroid(binary_mask: np.ndarray) -> dict:
    moments = cv2.moments(binary_mask)
    ys, xs = np.where(binary_mask > 0)

    if moments["m00"] > 0:
        cx = float(moments["m10"] / moments["m00"])
        cy = float(moments["m01"] / moments["m00"])
    else:
        cx, cy = float(np.mean(xs)), float(np.mean(ys))

    return {
        "cx": cx,
        "cy": cy,
        "moments": moments,
        "xai": f"Cx = M10/M00 = {moments['m10']:.1f}/{moments['m00']:.1f} = {cx:.2f}, "
               f"Cy = M01/M00 = {moments['m01']:.1f}/{moments['m00']:.1f} = {cy:.2f}"
    }


def compute_centroids(masks: np.ndarray) -> list:
    unique_labels = np.unique(masks)
    unique_labels = unique_labels[unique_labels > 0]
    result = []
    for lbl in unique_labels:
        binary = (masks == lbl).astype(np.uint8)
        c = compute_centroid(binary)
        result.append({
            "cell_id": int(lbl),
            "centroid_x": round(c["cx"], 1),
            "centroid_y": round(c["cy"], 1)
        })
    return result
