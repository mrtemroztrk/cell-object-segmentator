"""
FastAPI Application Entry Point.
Initializes web server, mounts static asset directories, and registers API endpoints.
"""

import logging
from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.middleware.cors import CORSMiddleware
from pathlib import Path

from config import BASE_DIR, UPLOADS_DIR, RESULTS_DIR, HOST, PORT
from api.routes import router as api_router

# Logging configuration
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("CellObjectDetect.Main")

# App Initialization
app = FastAPI(
    title="Cell Object Detect V2",
    description="Organoid & Cell Segmentation System supporting Cellpose & Omnipose engines with Excel export.",
    version="2.0.0"
)

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Static & Template Directories
STATIC_DIR = BASE_DIR / "static"
TEMPLATES_DIR = BASE_DIR / "templates"
SAMPLES_DIR = BASE_DIR / "samples"

STATIC_DIR.mkdir(exist_ok=True)
TEMPLATES_DIR.mkdir(exist_ok=True)
SAMPLES_DIR.mkdir(exist_ok=True)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.mount("/files/uploads", StaticFiles(directory=str(UPLOADS_DIR)), name="uploads")
app.mount("/files/results", StaticFiles(directory=str(RESULTS_DIR)), name="results")
app.mount("/static/samples", StaticFiles(directory=str(SAMPLES_DIR)), name="samples")

templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

# Register API Router
app.include_router(api_router, prefix="/api")


@app.get("/")
async def serve_index(request: Request):
    """Serves main web application dashboard."""
    return templates.TemplateResponse(request=request, name="index.html")


@app.on_event("startup")
async def startup_event():
    logger.info("Cell Object Detect V2 initialized.")
    from core.hardware import get_gpu_info
    hw = get_gpu_info()
    logger.info(f"Device: {hw['device_name']} | VRAM: {hw['vram_total_gb']} GB | CUDA: {hw['recommended_device']}")
    logger.info(f"Server available at http://{HOST}:{PORT}")
