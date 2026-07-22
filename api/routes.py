"""
API Routes Module.
Provides RESTful endpoints for image upload, segmentation execution (Cellpose & Omnipose),
hardware monitoring, image pair retrieval, and Excel report downloading.
"""

import os
import json
import uuid
import base64
import logging
from datetime import datetime
import cv2
import numpy as np
from pathlib import Path
from typing import List
from fastapi import APIRouter, File, UploadFile, HTTPException, Form, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.templating import Jinja2Templates

from config import BASE_DIR, UPLOADS_DIR, RESULTS_DIR, NOT_CALCULATED_LABEL
from core.hardware import get_gpu_info
from core.segmentation.factory import SegmenterFactory
from core.metrics import compute_cell_metrics
from core.excel_exporter import export_metrics_to_excel
from api.schemas import SegmentationRequest, DeleteObjectRequest

templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))

logger = logging.getLogger("CellObjectDetect.Routes")
router = APIRouter()

# In-memory store for session data and segmentation masks
image_store = {}
session_masks = {}



@router.get("/models")
def list_available_models():
    """Returns available segmentation models for this Cellpose version."""
    try:
        from cellpose import models as cp_models
        available = list(cp_models.MODEL_NAMES) if hasattr(cp_models, 'MODEL_NAMES') else ["cyto3", "cyto2"]
        # Check which are actually cached locally
        import os
        model_dir = os.path.expanduser("~/.cellpose/models")
        cached = []
        if os.path.isdir(model_dir):
            cached = [f for f in os.listdir(model_dir) if os.path.isfile(os.path.join(model_dir, f))]
        return {"available": available, "cached": cached, "cellpose_v4": hasattr(cp_models, 'MODEL_NAMES') and 'cpsam_v2' in cp_models.MODEL_NAMES}
    except Exception as e:
        return {"available": [], "cached": [], "cellpose_v4": False, "error": str(e)}


@router.get("/hardware")
def get_hardware_status():
    """Returns GPU model, VRAM allocation, and PyTorch status."""
    return get_gpu_info()


@router.get("/project/pairs")
def list_project_pairs():
    """Reads photo-match.csv and returns list of 54 Day 1 vs Day 6 experiment pairs."""
    csv_path = Path(__file__).resolve().parent.parent / "example-images" / "photo-match.csv"
    if not csv_path.exists():
        return {"pairs": []}

    try:
        import pandas as pd
        df = pd.read_csv(csv_path)
        pairs = []
        for idx, row in df.iterrows():
            pairs.append({
                "name": str(row["name"]),
                "t0_path": str(row["t0_path"]),
                "t1_path": str(row["t1_path"])
            })
        return {"pairs": pairs}
    except Exception as e:
        logger.error(f"Error reading photo-match.csv: {e}")
        return {"pairs": []}


@router.post("/project/load-pair")
def load_project_pair(pair_name: str = Form(...)):
    """Loads Day 1 and Day 6 images for selected experiment pair from example-images/."""
    csv_path = Path(__file__).resolve().parent.parent / "example-images" / "photo-match.csv"
    if not csv_path.exists():
        raise HTTPException(status_code=404, detail="photo-match.csv not found.")

    import pandas as pd
    df = pd.read_csv(csv_path)
    matched = df[df["name"] == pair_name]
    if matched.empty:
        raise HTTPException(status_code=404, detail=f"Pair '{pair_name}' not found in CSV.")

    row = matched.iloc[0]
    base_dir = csv_path.parent

    p_t0 = base_dir / row["t0_path"]
    p_t1 = base_dir / row["t1_path"]

    if not p_t0.exists() or not p_t1.exists():
        raise HTTPException(status_code=404, detail="TIFF image files for pair do not exist.")

    # Convert TIFF to PNGs in uploads directory
    pair_id = f"exp_{pair_name}"
    out_a = UPLOADS_DIR / f"{pair_id}_DAY1.png"
    out_b = UPLOADS_DIR / f"{pair_id}_DAY6.png"

    img_t0 = cv2.imread(str(p_t0))
    img_t1 = cv2.imread(str(p_t1))

    cv2.imwrite(str(out_a), img_t0)
    cv2.imwrite(str(out_b), img_t1)

    return {
        "pair_name": pair_name,
        "image_a": {
            "id": f"{pair_id}_DAY1",
            "filename": f"{pair_name}_Day1.tif",
            "url": f"/files/uploads/{pair_id}_DAY1.png",
            "width": img_t0.shape[1],
            "height": img_t0.shape[0]
        },
        "image_b": {
            "id": f"{pair_id}_DAY6",
            "filename": f"{pair_name}_Day6.tif",
            "url": f"/files/uploads/{pair_id}_DAY6.png",
            "width": img_t1.shape[1],
            "height": img_t1.shape[0]
        }
    }


@router.post("/upload")
async def upload_images(
    file_a: UploadFile = File(...),
    file_b: UploadFile = File(None)
):
    """
    Uploads 1 or 2 images forming a photo pair (e.g. Time T vs Time T' or Brightfield vs Fluorescence).
    """
    pair_id = str(uuid.uuid4())[:8]

    # Save File A
    ext_a = Path(file_a.filename).suffix or ".png"
    filename_a = f"{pair_id}_A{ext_a}"
    path_a = UPLOADS_DIR / filename_a

    content_a = await file_a.read()
    with open(path_a, "wb") as f:
        f.write(content_a)

    # Read image array to verify
    img_a = cv2.imread(str(path_a))
    if img_a is None:
        raise HTTPException(status_code=400, detail="Invalid image file format for Image A.")

    res_data = {
        "pair_id": pair_id,
        "image_a": {
            "id": f"{pair_id}_A",
            "filename": file_a.filename,
            "url": f"/files/uploads/{filename_a}",
            "width": img_a.shape[1],
            "height": img_a.shape[0]
        }
    }

    # Save File B if provided
    if file_b:
        ext_b = Path(file_b.filename).suffix or ".png"
        filename_b = f"{pair_id}_B{ext_b}"
        path_b = UPLOADS_DIR / filename_b

        content_b = await file_b.read()
        with open(path_b, "wb") as f:
            f.write(content_b)

        img_b = cv2.imread(str(path_b))
        if img_b is not None:
            res_data["image_b"] = {
                "id": f"{pair_id}_B",
                "filename": file_b.filename,
                "url": f"/files/uploads/{filename_b}",
                "width": img_b.shape[1],
                "height": img_b.shape[0]
            }

    return res_data


@router.post("/segment")
async def run_segmentation(req: SegmentationRequest):
    """
    Runs model segmentation (Cellpose or Omnipose) on selected uploaded image.
    Extracts cell features and generates Excel report.
    """
    image_id = req.image_id

    # Locate uploaded image file
    matching_files = list(UPLOADS_DIR.glob(f"{image_id}.*"))
    if not matching_files:
        raise HTTPException(status_code=404, detail=f"Uploaded image ID '{image_id}' not found.")

    image_path = matching_files[0]
    img_bgr = cv2.imread(str(image_path))
    if img_bgr is None:
        raise HTTPException(status_code=500, detail="Could not read target image file.")

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    full_height, full_width = img_rgb.shape[:2]

    # Crop to visible region if preview mode coordinates provided
    crop_offset = None
    if req.crop_x is not None and req.crop_y is not None and req.crop_w is not None and req.crop_h is not None:
        x1 = max(0, req.crop_x)
        y1 = max(0, req.crop_y)
        x2 = min(img_rgb.shape[1], req.crop_x + req.crop_w)
        y2 = min(img_rgb.shape[0], req.crop_y + req.crop_h)
        if x2 > x1 and y2 > y1:
            crop_offset = (x1, y1, x2, y2)
            img_rgb = img_rgb[y1:y2, x1:x2]

    # 1. Instantiate engine via SegmenterFactory
    segmenter = SegmenterFactory.get_segmenter(
        engine_type=req.engine,
        model_type=req.model_type,
        use_gpu=req.use_gpu
    )

    # Log GPU/device before segmentation
    hw = get_gpu_info()
    logger.info(f"Segmentation start — Device: {hw['device_name']} | VRAM allocated: {hw['vram_allocated_gb']} GB / {hw['vram_total_gb']} GB | Engine: {req.engine}")

    # 2. Run segmentation
    try:
        seg_res = segmenter.segment(
            image=img_rgb,
            diameter=req.diameter,
            flow_threshold=req.flow_threshold,
            cellprob_threshold=req.cellprob_threshold
        )
    except Exception as e:
        logger.error(f"Segmentation failed: {e}")
        raise HTTPException(status_code=500, detail=f"Segmentation failed: {str(e)}")

    hw_after = get_gpu_info()
    logger.info(f"Segmentation done — VRAM allocated: {hw_after['vram_allocated_gb']} GB | Device used: {seg_res.get('device', 'unknown')}")

    masks = seg_res["masks"]
    num_cells = seg_res["num_cells"]
    model_name = seg_res.get("model_type", req.model_type) + f" ({seg_res.get('device', '?')})"

    # If crop was applied, re-insert masks into full-size canvas
    if crop_offset is not None:
        x1, y1, x2, y2 = crop_offset
        full_masks = np.zeros((full_height, full_width), dtype=masks.dtype)
        full_masks[y1:y2, x1:x2] = masks
        masks = full_masks
        # Reload full image for full-size overlay generation
        img_rgb = cv2.cvtColor(cv2.imread(str(image_path)), cv2.COLOR_BGR2RGB)

    # 3. Generate Color Mask & Overlay Image
    mask_filename = f"{image_id}_mask.png"
    overlay_filename = f"{image_id}_overlay.png"

    mask_path = RESULTS_DIR / mask_filename
    overlay_path = RESULTS_DIR / overlay_filename

    color_mask, overlay_img = _generate_visualizations(img_rgb, masks)

    cv2.imwrite(str(mask_path), cv2.cvtColor(color_mask, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(overlay_path), cv2.cvtColor(overlay_img, cv2.COLOR_RGB2BGR))

    # 4. Extract cell metrics
    metrics = compute_cell_metrics(img_rgb, masks, model_name=model_name)

    # Store masks + metrics in session for interactive editing & export
    session_masks[image_id] = {
        "masks": masks.copy(),
        "model_name": model_name,
        "metrics": metrics
    }

    # 5. Export Excel file
    excel_filename = f"{image_id}_metrics.xlsx"
    excel_path = RESULTS_DIR / excel_filename
    export_metrics_to_excel(
        metrics_data=metrics,
        output_filepath=excel_path,
        image_name=image_path.name,
        model_name=model_name
    )

    return {
        "status": "success",
        "image_id": image_id,
        "engine": req.engine,
        "model_type": seg_res.get("model_type", req.model_type),
        "device": seg_res.get("device", "unknown"),
        "num_cells": num_cells,
        "mask_url": f"/files/results/{mask_filename}?t={uuid.uuid4().hex[:6]}",
        "overlay_url": f"/files/results/{overlay_filename}?t={uuid.uuid4().hex[:6]}",
        "excel_url": f"/api/download/{excel_filename}",
        "metrics": metrics
    }


@router.post("/delete-object")
async def delete_object(req: DeleteObjectRequest):
    """
    Removes a specific object/cell instance from the segmentation mask
    and updates visualizations, metrics, and Excel reports.
    """
    image_id = req.image_id
    cell_id = req.cell_id

    if image_id not in session_masks:
        raise HTTPException(status_code=404, detail="Active segmentation mask not found for this image. Please run detection first.")

    masks = session_masks[image_id]["masks"]
    model_name = session_masks[image_id].get("model_name", "Segmenter")

    # Set target cell ID pixels to 0 (background)
    masks[masks == cell_id] = 0

    # Locate uploaded image file
    matching_files = list(UPLOADS_DIR.glob(f"{image_id}.*"))
    if not matching_files:
        raise HTTPException(status_code=404, detail=f"Image file '{image_id}' not found.")

    image_path = matching_files[0]
    img_bgr = cv2.imread(str(image_path))
    if img_bgr is None:
        raise HTTPException(status_code=500, detail="Could not read image file.")

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    # Regenerate visualizations
    mask_filename = f"{image_id}_mask.png"
    overlay_filename = f"{image_id}_overlay.png"

    mask_path = RESULTS_DIR / mask_filename
    overlay_path = RESULTS_DIR / overlay_filename

    color_mask, overlay_img = _generate_visualizations(img_rgb, masks)

    cv2.imwrite(str(mask_path), cv2.cvtColor(color_mask, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(overlay_path), cv2.cvtColor(overlay_img, cv2.COLOR_RGB2BGR))

    # Recompute metrics & update Excel
    metrics = compute_cell_metrics(img_rgb, masks, model_name=model_name)
    session_masks[image_id]["metrics"] = metrics
    num_cells = len(metrics)

    excel_filename = f"{image_id}_metrics.xlsx"
    excel_path = RESULTS_DIR / excel_filename
    export_metrics_to_excel(
        metrics_data=metrics,
        output_filepath=excel_path,
        image_name=image_path.name,
        model_name=model_name
    )

    return {
        "status": "success",
        "image_id": image_id,
        "deleted_cell_id": cell_id,
        "num_cells": num_cells,
        "mask_url": f"/files/results/{mask_filename}?t={uuid.uuid4().hex[:6]}",
        "overlay_url": f"/files/results/{overlay_filename}?t={uuid.uuid4().hex[:6]}",
        "excel_url": f"/api/download/{excel_filename}",
        "metrics": metrics
    }



@router.get("/mask-at/{image_id}/{x}/{y}")
def get_mask_at(image_id: str, x: int, y: int):
    if image_id not in session_masks:
        return {"cell_id": -1}
    masks = session_masks[image_id].get("masks")
    if masks is None:
        return {"cell_id": -1}
    if y < 0 or y >= masks.shape[0] or x < 0 or x >= masks.shape[1]:
        return {"cell_id": -1}
    return {"cell_id": int(masks[y, x])}


@router.get("/cell-contour/{image_id}/{cell_id}")
def get_cell_contour(image_id: str, cell_id: int):
    if image_id not in session_masks:
        raise HTTPException(status_code=404, detail="No mask for this image.")
    masks = session_masks[image_id].get("masks")
    if masks is None:
        raise HTTPException(status_code=404, detail="No mask data.")
    cell_mask = (masks == cell_id).astype(np.uint8)
    if cell_mask.sum() == 0:
        raise HTTPException(status_code=404, detail=f"Cell #{cell_id} not found in mask.")
    contours, _ = cv2.findContours(cell_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise HTTPException(status_code=404, detail="No contour found.")
    contour = contours[0]
    points = [{"x": int(pt[0][0]), "y": int(pt[0][1])} for pt in contour]
    return {"cell_id": cell_id, "contour": points}


@router.post("/match-cells/{pair_name}")
def match_cells(pair_name: str):
    import math
    day1_id = f"exp_{pair_name}_DAY1"
    day6_id = f"exp_{pair_name}_DAY6"
    d1 = session_masks.get(day1_id)
    d6 = session_masks.get(day6_id)
    if d1 is None or d6 is None:
        raise HTTPException(status_code=400, detail="Run segmentation on both Day1 and Day6 first.")
    masks1 = d1["masks"]
    masks6 = d6["masks"]
    from core.metrics.centroid import compute_centroids
    cents1 = compute_centroids(masks1)
    cents6 = compute_centroids(masks6)

    labels1 = sorted([c["cell_id"] for c in cents1])
    labels6 = sorted([c["cell_id"] for c in cents6])
    cent_map1 = {c["cell_id"]: (c["centroid_x"], c["centroid_y"]) for c in cents1}
    cent_map6 = {c["cell_id"]: (c["centroid_x"], c["centroid_y"]) for c in cents6}

    def compute_iou(m1, m2):
        overlap = (m1 > 0) & (m2 > 0)
        union = (m1 > 0) | (m2 > 0)
        union_sum = union.sum()
        if union_sum == 0:
            return 0.0
        return overlap.sum() / union_sum

    def cell_size(mask, label):
        return int((mask == label).sum())

    # Build cost matrix: lower is better
    cost_matrix = []
    for l1 in labels1:
        row = []
        c1x, c1y = cent_map1[l1]
        s1 = cell_size(masks1, l1)
        for l6 in labels6:
            c6x, c6y = cent_map6[l6]
            s6 = cell_size(masks6, l6)
            dx = c1x - c6x
            dy = c1y - c6y
            dist = math.sqrt(dx*dx + dy*dy)
            size_ratio = min(s1, s6) / max(s1, s6) if max(s1, s6) > 0 else 0
            # Combined cost: distance weighted + size penalty
            cost = dist * (1.5 - size_ratio)
            row.append(cost)
        cost_matrix.append(row)

    # Hungarian algorithm for optimal assignment
    n1, n6 = len(labels1), len(labels6)
    N = max(n1, n6)
    if N == 0:
        return {"pair_name": pair_name, "matches": []}
    # Pad cost matrix to square
    padded = [[1e9] * N for _ in range(N)]
    for i in range(n1):
        for j in range(n6):
            padded[i][j] = cost_matrix[i][j]

    # Simple Hungarian (Kuhn-Munkres)
    u = [0] * (N + 1)
    v = [0] * (N + 1)
    p = [0] * (N + 1)
    way = [0] * (N + 1)

    for i in range(1, N + 1):
        p[0] = i
        j0 = 0
        minv = [float('inf')] * (N + 1)
        used = [False] * (N + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = float('inf')
            j1 = 0
            for j in range(1, N + 1):
                if not used[j]:
                    cur = padded[i0 - 1][j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(N + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    # Extract assignments from Hungarian result
    assignment = [-1] * (N + 1)
    for j in range(1, N + 1):
        if p[j] > 0:
            assignment[p[j]] = j

    DIST_THRESHOLD = 400
    SIZE_RATIO_THRESHOLD = 0.25
    IOU_THRESHOLD = 0.01
    matched = []
    used6 = set()

    for i1, l1 in enumerate(labels1):
        j_as = assignment[i1 + 1]
        if j_as is not None and j_as <= n6 and j_as >= 1:
            l6 = labels6[j_as - 1]
            cost_val = cost_matrix[i1][j_as - 1]
            c1x, c1y = cent_map1[l1]
            c6x, c6y = cent_map6[l6]
            dist = math.sqrt((c1x - c6x)**2 + (c1y - c6y)**2)
            s1 = cell_size(masks1, l1)
            s6 = cell_size(masks6, l6)
            size_ratio = min(s1, s6) / max(s1, s6) if max(s1, s6) > 0 else 0

            iou_val = 0.0
            try:
                cell1_mask = (masks1 == l1)
                cell6_mask = (masks6 == l6)
                overlap = (cell1_mask & cell6_mask).sum()
                union = (cell1_mask | cell6_mask).sum()
                iou_val = round(overlap / union, 3) if union > 0 else 0.0
            except Exception:
                iou_val = 0.0

            if dist < DIST_THRESHOLD and size_ratio > SIZE_RATIO_THRESHOLD and iou_val >= IOU_THRESHOLD:
                used6.add(l6)
                matched.append({
                    "day1_cell": l1, "day6_cell": l6,
                    "distance_px": round(dist, 1),
                    "iou": iou_val,
                    "size_ratio": round(size_ratio, 2),
                    "score": round(1.0 / (1.0 + cost_val), 3)
                })

    # Unmatched Day1 cells
    for i1, l1 in enumerate(labels1):
        if not any(m["day1_cell"] == l1 for m in matched):
            matched.append({"day1_cell": l1, "day6_cell": None, "distance_px": None,
                           "iou": None, "size_ratio": None, "score": None})

    # Unmatched Day6 cells
    for l6 in labels6:
        if l6 not in used6:
            matched.append({"day1_cell": None, "day6_cell": l6, "distance_px": None,
                           "iou": None, "size_ratio": None, "score": None})

    # Sort: matched first (by score descending), then unmatched
    matched.sort(key=lambda m: (
        0 if m["day1_cell"] is not None and m["day6_cell"] is not None else 1,
        -(m["score"] or 0)
    ))

    return {"pair_name": pair_name, "matches": matched}


@router.get("/download/{excel_filename}")
def download_excel_report(excel_filename: str):
    """Downloads the generated Excel report."""
    filepath = RESULTS_DIR / excel_filename
    if not filepath.exists():
        raise HTTPException(status_code=404, detail="Excel file not found.")

    return FileResponse(
        path=str(filepath),
        filename=excel_filename,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )


@router.get("/export/pair/{pair_name}/html")
async def export_pair_html(request: Request, pair_name: str):
    from fastapi.responses import HTMLResponse
    """Generates a standalone interactive HTML export of the current pair."""
    day1_id = f"exp_{pair_name}_DAY1"
    day6_id = f"exp_{pair_name}_DAY6"

    def _img_to_b64(img_rgb: np.ndarray) -> str:
        success, buf = cv2.imencode('.png', cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR))
        if not success:
            return ''
        return 'data:image/png;base64,' + base64.b64encode(buf.tobytes()).decode('ascii')

    def _encode_label_mask(masks: np.ndarray) -> str:
        h, w = masks.shape
        label_img = np.zeros((h, w, 3), dtype=np.uint8)
        label_img[:, :, 0] = masks & 0xFF
        label_img[:, :, 1] = (masks >> 8) & 0xFF
        success, encoded = cv2.imencode('.png', label_img)
        if not success:
            return ''
        return 'data:image/png;base64,' + base64.b64encode(encoded.tobytes()).decode('ascii')

    def _compute_contour(masks: np.ndarray, cell_id: int) -> list:
        cell_mask = (masks == cell_id).astype(np.uint8)
        contours, _ = cv2.findContours(cell_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            return [{"x": int(pt[0][0]), "y": int(pt[0][1])} for pt in contours[0]]
        return []

    def _compute_all_contours(masks: np.ndarray, min_area: int = 0) -> dict:
        result = {}
        for lbl in np.unique(masks):
            if lbl == 0:
                continue
            if min_area > 0 and int((masks == lbl).sum()) < min_area:
                continue
            result[int(lbl)] = _compute_contour(masks, lbl)
        return result

    def _compute_colors(masks: np.ndarray) -> dict:
        np.random.seed(42)
        unique = np.unique(masks)
        unique = unique[unique > 0]
        colors_arr = np.random.randint(40, 255, size=(max(len(unique) + 10, 100), 3), dtype=int)
        result = {}
        for idx, lbl in enumerate(unique):
            result[int(lbl)] = colors_arr[idx % len(colors_arr)].tolist()
        return result

    # Read images
    img1_path = UPLOADS_DIR / f"{day1_id}.png"
    img6_path = UPLOADS_DIR / f"{day6_id}.png"
    if not img1_path.exists() or not img6_path.exists():
        raise HTTPException(status_code=404, detail="Pair images not found. Load the pair first.")

    day1_img_rgb = cv2.cvtColor(cv2.imread(str(img1_path)), cv2.COLOR_BGR2RGB)
    day6_img_rgb = cv2.cvtColor(cv2.imread(str(img6_path)), cv2.COLOR_BGR2RGB)

    data = {
        "pair_name": pair_name,
        "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "day1": {
            "image_b64": _img_to_b64(day1_img_rgb),
            "overlay_b64": "",
            "label_b64": "",
            "metrics": [],
            "contours": {},
            "colors": {}
        },
        "day6": {
            "image_b64": _img_to_b64(day6_img_rgb),
            "overlay_b64": "",
            "label_b64": "",
            "metrics": [],
            "contours": {},
            "colors": {}
        },
        "match_results": []
    }

    d1_store = session_masks.get(day1_id)
    d6_store = session_masks.get(day6_id)

    if d1_store is not None and d6_store is not None:
        d1_masks = d1_store["masks"]
        d6_masks = d6_store["masks"]

        # Use cached metrics if available, otherwise compute
        d1_metrics = d1_store.get("metrics") or compute_cell_metrics(day1_img_rgb, d1_masks, d1_store.get("model_name", "Cellpose"))
        d6_metrics = d6_store.get("metrics") or compute_cell_metrics(day6_img_rgb, d6_masks, d6_store.get("model_name", "Cellpose"))

        data["day1"]["metrics"] = d1_metrics
        data["day6"]["metrics"] = d6_metrics
        # Compute contours only for cells with area > 20 px (filters noise, speeds up)
        data["day1"]["contours"] = _compute_all_contours(d1_masks, min_area=20)
        data["day6"]["contours"] = _compute_all_contours(d6_masks, min_area=20)
        data["day1"]["colors"] = _compute_colors(d1_masks)
        data["day6"]["colors"] = _compute_colors(d6_masks)
        data["day1"]["label_b64"] = _encode_label_mask(d1_masks)
        data["day6"]["label_b64"] = _encode_label_mask(d6_masks)

        # Overlay images from stored files
        overlay1_path = RESULTS_DIR / f"{day1_id}_overlay.png"
        overlay6_path = RESULTS_DIR / f"{day6_id}_overlay.png"
        if overlay1_path.exists():
            ov1 = cv2.imread(str(overlay1_path))
            if ov1 is not None:
                data["day1"]["overlay_b64"] = _img_to_b64(cv2.cvtColor(ov1, cv2.COLOR_BGR2RGB))
        if overlay6_path.exists():
            ov6 = cv2.imread(str(overlay6_path))
            if ov6 is not None:
                data["day6"]["overlay_b64"] = _img_to_b64(cv2.cvtColor(ov6, cv2.COLOR_BGR2RGB))

        # Compute match results (skip for very large datasets to avoid timeout)
        MAX_MATCH_CELLS = 300
        d1_cell_ids = np.unique(d1_masks)
        d1_cell_count = len(d1_cell_ids) - 1 if d1_cell_ids[0] == 0 else len(d1_cell_ids)
        d6_cell_ids = np.unique(d6_masks)
        d6_cell_count = len(d6_cell_ids) - 1 if d6_cell_ids[0] == 0 else len(d6_cell_ids)
        if d1_cell_count <= MAX_MATCH_CELLS and d6_cell_count <= MAX_MATCH_CELLS:
            try:
                from core.metrics.centroid import compute_centroids
                import math

                cents1 = compute_centroids(d1_masks)
                cents6 = compute_centroids(d6_masks)
                labels1 = sorted([c["cell_id"] for c in cents1])
                labels6 = sorted([c["cell_id"] for c in cents6])
                cent_map1 = {c["cell_id"]: (c["centroid_x"], c["centroid_y"]) for c in cents1}
                cent_map6 = {c["cell_id"]: (c["centroid_x"], c["centroid_y"]) for c in cents6}

                def cell_size(mask, label):
                    return int((mask == label).sum())

                def compute_iou(m1, m2, l1, l6):
                    cm1 = (m1 == l1)
                    cm6 = (m2 == l6)
                    overlap = (cm1 & cm6).sum()
                    union = (cm1 | cm6).sum()
                    return round(overlap / union, 3) if union > 0 else 0.0

                cost_matrix = []
                for l1 in labels1:
                    row = []
                    c1x, c1y = cent_map1[l1]
                    s1 = cell_size(d1_masks, l1)
                    for l6 in labels6:
                        c6x, c6y = cent_map6[l6]
                        s6 = cell_size(d6_masks, l6)
                        dx = c1x - c6x
                        dy = c1y - c6y
                        dist = math.sqrt(dx*dx + dy*dy)
                        size_ratio = min(s1, s6) / max(s1, s6) if max(s1, s6) > 0 else 0
                        cost = dist * (1.5 - size_ratio)
                        row.append(cost)
                    cost_matrix.append(row)

                n1, n6 = len(labels1), len(labels6)
                N = max(n1, n6)
                padded = [[1e9] * N for _ in range(N)]
                for i in range(n1):
                    for j in range(n6):
                        padded[i][j] = cost_matrix[i][j]

                u = [0] * (N + 1)
                v = [0] * (N + 1)
                p = [0] * (N + 1)
                way = [0] * (N + 1)
                for i in range(1, N + 1):
                    p[0] = i
                    j0 = 0
                    minv = [float('inf')] * (N + 1)
                    used = [False] * (N + 1)
                    while True:
                        used[j0] = True
                        i0 = p[j0]
                        delta = float('inf')
                        j1 = 0
                        for j in range(1, N + 1):
                            if not used[j]:
                                cur = padded[i0 - 1][j - 1] - u[i0] - v[j]
                                if cur < minv[j]:
                                    minv[j] = cur
                                    way[j] = j0
                                if minv[j] < delta:
                                    delta = minv[j]
                                    j1 = j
                        for j in range(N + 1):
                            if used[j]:
                                u[p[j]] += delta
                                v[j] -= delta
                            else:
                                minv[j] -= delta
                        j0 = j1
                        if p[j0] == 0:
                            break
                    while True:
                        j1 = way[j0]
                        p[j0] = p[j1]
                        j0 = j1
                        if j0 == 0:
                            break

                assignment = [-1] * (N + 1)
                for j in range(1, N + 1):
                    if p[j] > 0:
                        assignment[p[j]] = j

                DIST_THRESHOLD = 400
                SIZE_RATIO_THRESHOLD = 0.25
                IOU_THRESHOLD = 0.01
                matched = []
                used6 = set()

                for i1, l1 in enumerate(labels1):
                    j_as = assignment[i1 + 1]
                    if j_as is not None and j_as <= n6 and j_as >= 1:
                        l6 = labels6[j_as - 1]
                        cost_val = cost_matrix[i1][j_as - 1]
                        c1x, c1y = cent_map1[l1]
                        c6x, c6y = cent_map6[l6]
                        dist = math.sqrt((c1x - c6x)**2 + (c1y - c6y)**2)
                        s1 = cell_size(d1_masks, l1)
                        s6 = cell_size(d6_masks, l6)
                        size_ratio = min(s1, s6) / max(s1, s6) if max(s1, s6) > 0 else 0
                        iou_val = compute_iou(d1_masks, d6_masks, l1, l6)
                        if dist < DIST_THRESHOLD and size_ratio > SIZE_RATIO_THRESHOLD and iou_val >= IOU_THRESHOLD:
                            used6.add(l6)
                            matched.append({
                                "day1_cell": l1, "day6_cell": l6,
                                "distance_px": round(dist, 1),
                                "iou": iou_val,
                                "size_ratio": round(size_ratio, 2),
                                "score": round(1.0 / (1.0 + cost_val), 3)
                            })

                for i1, l1 in enumerate(labels1):
                    if not any(m["day1_cell"] == l1 for m in matched):
                        matched.append({"day1_cell": l1, "day6_cell": None, "distance_px": None,
                                       "iou": None, "size_ratio": None, "score": None})
                for l6 in labels6:
                    if l6 not in used6:
                        matched.append({"day1_cell": None, "day6_cell": l6, "distance_px": None,
                                       "iou": None, "size_ratio": None, "score": None})
                matched.sort(key=lambda m: (
                    0 if m["day1_cell"] is not None and m["day6_cell"] is not None else 1,
                    -(m["score"] or 0)
                ))

                data["match_results"] = matched
            except Exception as e:
                logger.warning(f"Match computation for export failed: {e}")
        else:
            logger.info(f"Skipping match for export: {d1_cell_count}/{d6_cell_count} cells > {MAX_MATCH_CELLS}")

    safe_pair = pair_name.replace(" ", "_").replace("/", "_")
    rendered = templates.get_template("export_pair.html").render(
        request=request,
        pair_name=pair_name,
        date=data["date"],
        data_json=json.dumps(data)
    )
    return HTMLResponse(
        content=rendered,
        headers={
            "Content-Disposition": f'attachment; filename="CellDetect_{safe_pair}.html"'
        }
    )


def _generate_visualizations(img_rgb: np.ndarray, masks: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Generates RGB colorful mask and boundary overlay image."""
    height, width = masks.shape
    unique_labels = np.unique(masks)
    unique_labels = unique_labels[unique_labels > 0]

    color_mask = np.zeros((height, width, 3), dtype=np.uint8)
    overlay = img_rgb.copy()

    # Generate distinct random colors per label
    np.random.seed(42)
    colors = np.random.randint(40, 255, size=(max(len(unique_labels) + 10, 100), 3), dtype=np.uint8)

    for idx, lbl in enumerate(unique_labels):
        color = colors[idx % len(colors)]
        mask_idx = (masks == lbl)
        color_mask[mask_idx] = color

        # Draw contour boundary on overlay
        binary_mask = mask_idx.astype(np.uint8)
        contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(overlay, contours, -1, (255, 235, 59), 1) # Bright yellow boundary

    # Blend original image with color mask for semi-transparent overlay
    blended_overlay = cv2.addWeighted(overlay, 0.75, color_mask, 0.25, 0)

    return color_mask, blended_overlay
