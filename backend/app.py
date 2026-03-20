"""
Deepfake Detection System — FastAPI Backend
"""

import os
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from detector import DeepfakeDetector

# ──────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────
WEIGHTS_DIR = os.getenv("WEIGHTS_DIR", "weights")
MAX_IMAGE_SIZE_MB = int(os.getenv("MAX_IMAGE_SIZE_MB", "20"))
MAX_VIDEO_SIZE_MB = int(os.getenv("MAX_VIDEO_SIZE_MB", "200"))
MAX_VIDEO_FRAMES = int(os.getenv("MAX_VIDEO_FRAMES", "30"))

ALLOWED_IMAGE_TYPES = {"image/jpeg", "image/png", "image/webp"}
ALLOWED_VIDEO_TYPES = {"video/mp4", "video/mpeg", "video/quicktime", "video/x-msvideo"}

detector: Optional[DeepfakeDetector] = None


# ──────────────────────────────────────────────
# Startup (SAFE)
# ──────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    global detector
    print("[API] Starting up...")

    try:
        detector = DeepfakeDetector(weights_dir=WEIGHTS_DIR)
        print("[API] Models loaded successfully ✅")
    except Exception as e:
        print("[ERROR] Model loading failed ❌:", e)
        detector = None  # Prevent crash

    yield
    print("[API] Shutting down...")


# ──────────────────────────────────────────────
# App
# ──────────────────────────────────────────────
app = FastAPI(
    title="Deepfake Detection API",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ──────────────────────────────────────────────
# Routes
# ──────────────────────────────────────────────
@app.get("/")
async def root():
    return {
        "message": "Deepfake Detection API Running 🚀",
        "status": "ok"
    }


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "models_loaded": detector is not None
    }


@app.post("/detect/image")
async def detect_image(file: UploadFile = File(...)):

    if detector is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    if file.content_type not in ALLOWED_IMAGE_TYPES:
        raise HTTPException(status_code=415, detail="Unsupported image type")

    image_bytes = await file.read()

    if len(image_bytes) > MAX_IMAGE_SIZE_MB * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Image too large")

    try:
        result = detector.analyze_image(image_bytes)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return JSONResponse(content=result)


@app.post("/detect/video")
async def detect_video(file: UploadFile = File(...)):

    if detector is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    if file.content_type not in ALLOWED_VIDEO_TYPES:
        raise HTTPException(status_code=415, detail="Unsupported video type")

    video_bytes = await file.read()

    if len(video_bytes) > MAX_VIDEO_SIZE_MB * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Video too large")

    try:
        result = detector.analyze_video(video_bytes, max_frames=MAX_VIDEO_FRAMES)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return JSONResponse(content=result)