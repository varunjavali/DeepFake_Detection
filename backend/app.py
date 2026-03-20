"""
Deepfake Detection System — FastAPI Backend
==========================================
Endpoints:
  POST /detect/image   — Analyse a single image
  POST /detect/video   — Analyse a video file
  GET  /health         — Health check
  GET  /               — API info
"""

import os
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from detector import DeepfakeDetector

# ──────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────
WEIGHTS_DIR = os.getenv("WEIGHTS_DIR", "weights")
MAX_IMAGE_SIZE_MB = int(os.getenv("MAX_IMAGE_SIZE_MB", "20"))
MAX_VIDEO_SIZE_MB = int(os.getenv("MAX_VIDEO_SIZE_MB", "200"))
MAX_VIDEO_FRAMES = int(os.getenv("MAX_VIDEO_FRAMES", "30"))
ALLOWED_IMAGE_TYPES = {"image/jpeg", "image/png", "image/webp"}
ALLOWED_VIDEO_TYPES = {"video/mp4", "video/mpeg", "video/quicktime", "video/x-msvideo"}

# ──────────────────────────────────────────────
# App lifecycle
# ──────────────────────────────────────────────
detector: Optional[DeepfakeDetector] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load models on startup."""
    global detector
    print("[API] Loading deepfake detection models...")
    detector = DeepfakeDetector(weights_dir=WEIGHTS_DIR)
    print("[API] Ready.")
    yield
    print("[API] Shutting down.")


app = FastAPI(
    title="Deepfake Detection System",
    description="Multi-model deepfake detection using XceptionNet, EfficientNet-B4, and MesoNet ensemble with FFT analysis.",
    version="1.0.0",
    lifespan=lifespan,
)

# Allow frontend to call this API from any origin (adjust for production)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────

def _validate_file_size(data: bytes, max_mb: int, label: str):
    max_bytes = max_mb * 1024 * 1024
    if len(data) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"{label} too large. Maximum allowed size is {max_mb}MB."
        )


def _validate_content_type(content_type: str, allowed: set, label: str):
    if content_type not in allowed:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported {label} type: {content_type}. Allowed: {', '.join(allowed)}"
        )


# ──────────────────────────────────────────────
# Routes
# ──────────────────────────────────────────────

@app.get("/")
async def root():
    return {
        "name": "Deepfake Detection API",
        "version": "1.0.0",
        "endpoints": {
            "POST /detect/image": "Analyse a single image (JPEG, PNG, WebP)",
            "POST /detect/video": "Analyse a video file (MP4, MOV, AVI)",
            "GET  /health":       "Health check",
        },
        "models": ["XceptionNet (FF++)", "EfficientNet-B4 (DFDC)", "MesoNet Inception"],
    }


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "models_loaded": detector is not None,
    }


@app.post("/detect/image")
async def detect_image(file: UploadFile = File(...)):
    """
    Analyse an uploaded image for deepfake signals.

    Returns a verdict (REAL / DEEPFAKE), confidence score, model breakdown,
    FFT analysis results, metadata report, and artifact signals.
    """
    if detector is None:
        raise HTTPException(status_code=503, detail="Models not yet loaded. Please retry.")

    _validate_content_type(file.content_type, ALLOWED_IMAGE_TYPES, "image")
    image_bytes = await file.read()
    _validate_file_size(image_bytes, MAX_IMAGE_SIZE_MB, "Image")

    try:
        result = detector.analyze_image(image_bytes)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Detection failed: {str(e)}")

    if result.get("verdict") == "ERROR":
        return JSONResponse(status_code=422, content=result)

    return JSONResponse(content=result)


@app.post("/detect/video")
async def detect_video(file: UploadFile = File(...)):
    """
    Analyse an uploaded video for deepfake signals.

    Samples up to 30 frames, runs the full detection pipeline on each,
    and returns an aggregated verdict.
    """
    if detector is None:
        raise HTTPException(status_code=503, detail="Models not yet loaded.")

    _validate_content_type(file.content_type, ALLOWED_VIDEO_TYPES, "video")
    video_bytes = await file.read()
    _validate_file_size(video_bytes, MAX_VIDEO_SIZE_MB, "Video")

    try:
        result = detector.analyze_video(video_bytes, max_frames=MAX_VIDEO_FRAMES)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Detection failed: {str(e)}")

    if result.get("verdict") == "ERROR":
        return JSONResponse(status_code=422, content=result)

    return JSONResponse(content=result)
