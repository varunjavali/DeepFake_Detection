# DeepScan — Deepfake Detection System

Multi-model deepfake detection using a **XceptionNet + EfficientNet-B4 + MesoNet ensemble** with FFT frequency analysis and EXIF metadata inspection.

---

## Architecture Overview

```
User uploads image/video
         │
         ▼
┌─────────────────────────────────────────────────────────┐
│                   FastAPI Backend                        │
│                                                         │
│  ┌──────────────┐  ┌──────────────┐  ┌───────────────┐ │
│  │ Face         │  │ FFT          │  │ EXIF Metadata │ │
│  │ Detection    │  │ Frequency    │  │ Inspection    │ │
│  │ (MTCNN)      │  │ Analysis     │  │               │ │
│  └──────┬───────┘  └──────┬───────┘  └──────┬────────┘ │
│         │                 │                  │          │
│         ▼                 │                  │          │
│  ┌──────────────────────┐ │                  │          │
│  │   CNN Ensemble       │ │                  │          │
│  │  ┌──────────────┐    │ │                  │          │
│  │  │ XceptionNet  │ ×.45│ │                  │          │
│  │  │ EfficientNet │ ×.35│ │                  │          │
│  │  │ MesoNet      │ ×.20│ │                  │          │
│  │  └──────────────┘    │ │                  │          │
│  └──────────┬───────────┘ │                  │          │
│             │75%          │15%               │10%       │
│             └─────────────┴──────────────────┘          │
│                           ▼                             │
│              ┌────────────────────────┐                 │
│              │   Final Score + Verdict │                 │
│              └────────────────────────┘                 │
└─────────────────────────────────────────────────────────┘
         │
         ▼
  JSON Response → Frontend
```

---

## Project Structure

```
deepfake-detector/
├── backend/
│   ├── app.py                    # FastAPI server (entry point)
│   ├── detector.py               # Core detection pipeline
│   ├── download_weights.py       # Weight download helper
│   ├── requirements.txt
│   ├── weights/                  # Place .pth model files here
│   │   ├── xception_ff++.pth     # XceptionNet (FaceForensics++)
│   │   ├── efficientnet_b4_dfdc.pth  # EfficientNet-B4 (DFDC)
│   │   └── mesonet_inception.pth     # MesoInception4
│   ├── models/
│   │   ├── xception_model.py     # XceptionNet architecture + loader
│   │   ├── efficientnet_model.py # EfficientNet-B4 architecture + loader
│   │   └── mesonet_model.py      # MesoInception4 architecture (pure PyTorch)
│   └── utils/
│       ├── face_detection.py     # MTCNN / OpenCV DNN face detection
│       ├── fft_analysis.py       # FFT frequency domain analysis
│       └── metadata_analysis.py  # EXIF metadata inspection
└── frontend/
    └── index.html                # Single-file web UI
```

---

## Setup & Installation

### 1. Install Python dependencies

```bash
cd backend

# GPU (recommended for production)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# CPU-only (development)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

pip install -r requirements.txt
```

### 2. Download pretrained weights

```bash
python download_weights.py
```

This prints instructions for each model. Place the `.pth` files in `backend/weights/`:

| File | Source | Notes |
|------|--------|-------|
| `xception_ff++.pth` | [FaceForensics++](https://github.com/ondyari/FaceForensics) | Requires license agreement |
| `efficientnet_b4_dfdc.pth` | [DFDC Challenge](https://github.com/selimsef/dfdc_deepfake_challenge) | Optional — falls back to ImageNet |
| `mesonet_inception.pth` | [MesoNet PyTorch](https://github.com/HongguLiu/MesoNet-Pytorch) | PyTorch version of original |

> **Development mode:** If no weight files are present, models load with ImageNet pretrained weights. Accuracy will be lower but the full pipeline still runs — useful for testing.

### 3. Start the backend

```bash
cd backend
uvicorn app:app --reload --port 8000
```

API will be available at: `http://localhost:8000`

### 4. Open the frontend

Open `frontend/index.html` in a browser (no build step needed).

Or serve it locally:
```bash
cd frontend
python -m http.server 3000
```

Then visit `http://localhost:3000`

---

## API Reference

### `POST /detect/image`
Analyse a single image for deepfake signals.

**Request:** `multipart/form-data` with `file` field (JPEG, PNG, or WebP, max 20MB)

**Response:**
```json
{
  "verdict": "DEEPFAKE",
  "confidence": 94.2,
  "fake_probability": 94.2,
  "face_detected": true,
  "model_scores": {
    "xceptionnet": 96.1,
    "efficientnet": 93.4,
    "mesonet": 88.7
  },
  "fft": {
    "score": 72.3,
    "details": { "checkerboard_score": 0.81, "high_frequency_ratio": 0.63, ... },
    "visualization": { "width": 64, "height": 64, "data": [...] }
  },
  "metadata": {
    "score": 65.0,
    "report": { "camera_make": null, "software": null, "suspicious_signals": [...], ... }
  },
  "artifact_signals": [
    { "region": "Global Texture", "severity": "high", "description": "..." }
  ],
  "face_info": { "method": "mtcnn", "bbox": [x1, y1, x2, y2], "confidence": 0.99 },
  "processing_time_ms": 342
}
```

### `POST /detect/video`
Analyse a video (MP4, MOV, AVI, max 200MB). Samples up to 30 frames.

### `GET /health`
Returns `{ "status": "ok", "models_loaded": true }`.

---

## Detection Pipeline Stages

| Stage | Process | Tool |
|-------|---------|------|
| 1 | Frame Extraction (video) | OpenCV |
| 2 | Face Detection | MTCNN → OpenCV DNN → Haar cascade |
| 3 | Image Preprocessing | torchvision transforms (224×224, ImageNet norm) |
| 4 | FFT Frequency Analysis | NumPy FFT — GAN fingerprint detection |
| 5 | Facial Artifact Detection | (via CNN feature maps) |
| 6 | CNN Ensemble Classification | XceptionNet + EfficientNet-B4 + MesoNet |
| 7 | EXIF Metadata Inspection | Pillow ExifTags |
| 8 | Score Aggregation | Weighted combination → REAL/DEEPFAKE + confidence |

---

## Accuracy & Expected Performance

| Scenario | Expected Accuracy |
|----------|-------------------|
| Common GAN / face-swap deepfakes | 90–95% |
| FaceForensics++ benchmark | ~94% (XceptionNet) |
| DFDC test set | ~82% (EfficientNet-B4) |
| Low-quality or heavily compressed media | Lower |
| Next-gen GAN (StyleGAN3, etc.) | May decrease |

---

## Datasets Used for Training

| Dataset | Size | Content |
|---------|------|---------|
| FaceForensics++ | 1,000+ videos | 4 manipulation types |
| DFDC | 100,000+ videos | Multiple GAN methods |
| CelebDF-v2 | 6,229 videos | Celebrity face swaps |
| 140k Real & Fake Faces (Kaggle) | 140,000 images | StyleGAN vs real |

---

## Extending the Project

### Add a new model
1. Create `backend/models/your_model.py` with a `load_your_model()` function
2. Add it to `detector.py` `_load_models()` and `ENSEMBLE_WEIGHTS`
3. Include it in `_run_ensemble()`

### Retrain on new data
Use the model loaders as a starting point — they load pretrained weights and can be fine-tuned with standard PyTorch training loops on any deepfake dataset.

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Frontend | HTML5 / CSS3 / Vanilla JS |
| Backend API | Python 3.10+ / FastAPI / Uvicorn |
| Deep Learning | PyTorch + timm |
| Computer Vision | OpenCV + facenet-pytorch (MTCNN) |
| Frequency Analysis | NumPy FFT + SciPy |
| Metadata | Pillow (PIL) ExifTags |
| Models | XceptionNet, EfficientNet-B4, MesoInception4 |
