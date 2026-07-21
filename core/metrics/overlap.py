import cv2
import numpy as np
from config import OVERLAP_INTERSECTION_RATIO_THRESHOLD


def apply_watershed_separation(masks: np.ndarray) -> np.ndarray:
    """Use marker-controlled watershed to separate overlapping cells in the mask."""
    from scipy import ndimage as ndi
    from skimage.segmentation import watershed

    unique_labels = np.unique(masks)
    unique_labels = unique_labels[unique_labels > 0]
    if len(unique_labels) <= 1:
        return masks

    # Build distance transform of the entire mask
    binary = (masks > 0).astype(np.uint8)
    dist = cv2.distanceTransform(binary, cv2.DIST_L2, 5)

    # Use current cell centroids as markers
    markers = np.zeros_like(masks, dtype=np.int32)
    for lbl in unique_labels:
        ys, xs = np.where(masks == lbl)
        if len(ys) == 0:
            continue
        cy, cx = int(np.mean(ys)), int(np.mean(xs))
        markers[cy, cx] = int(lbl)

    # Watershed on distance transform
    ws_labels = watershed(-dist, markers, mask=binary, compactness=0.01)
    ws_labels = ws_labels.astype(np.int32)

    # Merge watershed result back, keeping original labels where possible
    new_masks = np.zeros_like(masks)
    for lbl in unique_labels:
        region = (ws_labels == int(lbl))
        if region.sum() > 0:
            new_masks[region] = int(lbl)

    return new_masks


def detect_overlapping_cells(masks: np.ndarray, threshold_ratio: float = OVERLAP_INTERSECTION_RATIO_THRESHOLD) -> dict:
    labels = np.unique(masks)
    labels = labels[labels > 0]
    overlap_flags = {int(lbl): False for lbl in labels}

    if len(labels) <= 1:
        return overlap_flags

    boxes = {}
    for lbl in labels:
        ys, xs = np.where(masks == lbl)
        if len(ys) == 0:
            continue
        boxes[int(lbl)] = (int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max()), len(ys))

    label_list = list(boxes.keys())
    for i in range(len(label_list)):
        id_a = label_list[i]
        y1_a, y2_a, x1_a, x2_a, area_a = boxes[id_a]
        for j in range(i + 1, len(label_list)):
            id_b = label_list[j]
            y1_b, y2_b, x1_b, x2_b, area_b = boxes[id_b]

            inter_y1 = max(y1_a, y1_b)
            inter_y2 = min(y2_a, y2_b)
            inter_x1 = max(x1_a, x1_b)
            inter_x2 = min(x2_a, x2_b)

            if inter_y1 < inter_y2 and inter_x1 < inter_x2:
                box_inter_area = (inter_y2 - inter_y1) * (inter_x2 - inter_x1)
                min_area = min(area_a, area_b)
                if min_area > 0 and (box_inter_area / min_area) > threshold_ratio:
                    sub_a = (masks[inter_y1:inter_y2, inter_x1:inter_x2] == id_a).astype(np.uint8)
                    sub_b = (masks[inter_y1:inter_y2, inter_x1:inter_x2] == id_b).astype(np.uint8)
                    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
                    dil_a = cv2.dilate(sub_a, kernel, iterations=1)
                    dil_b = cv2.dilate(sub_b, kernel, iterations=1)
                    if np.logical_and(dil_a > 0, dil_b > 0).any():
                        overlap_flags[id_a] = True
                        overlap_flags[id_b] = True

    return overlap_flags
