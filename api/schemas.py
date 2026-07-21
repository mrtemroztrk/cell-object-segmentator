"""
API Data Schemas (Pydantic models).
Defines structured request & response payloads for endpoints.
"""

from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional


class SegmentationRequest(BaseModel):
    image_id: str = Field(..., description="ID of uploaded target image")
    engine: str = Field("cellpose", description="Segmentation engine ('cellpose' or 'omnipose')")
    model_type: str = Field("cyto3", description="Specific model checkpoint name ('cyto3', 'omni_bact', etc.)")
    diameter: float = Field(30.0, description="Estimated object diameter in pixels (0 for auto-estimate)")
    flow_threshold: float = Field(0.4, description="Flow threshold sensitivity (0.0 to 1.0)")
    cellprob_threshold: float = Field(-1.0, description="Cell probability boundary threshold (-6.0 to 6.0)")
    use_gpu: bool = Field(True, description="Enable CUDA GPU acceleration")
    crop_x: Optional[int] = Field(None, description="Crop region top-left X (preview mode)")
    crop_y: Optional[int] = Field(None, description="Crop region top-left Y (preview mode)")
    crop_w: Optional[int] = Field(None, description="Crop region width (preview mode)")
    crop_h: Optional[int] = Field(None, description="Crop region height (preview mode)")


class CellMetricResponse(BaseModel):
    cell_id: int
    model_engine: str
    centroid_x: float
    centroid_y: float
    overlap_status: str
    area: Any
    perimeter: Any
    circularity: Any
    regularity: Any
    aspect_ratio: Any
    eccentricity: Any
    mean_intensity: Any
    min_intensity: Any
    max_intensity: Any
    std_intensity: Any
    integrated_intensity: Any


class AnalysisResultResponse(BaseModel):
    image_id: str
    engine: str
    model_type: str
    num_cells: int
    mask_url: str
    overlay_url: str
    metrics: List[Dict[str, Any]]
    excel_download_url: str


class DeleteObjectRequest(BaseModel):
    image_id: str = Field(..., description="ID of target image")
    cell_id: int = Field(..., description="Cell/Object ID to remove")

