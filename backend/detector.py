"""
Deepfake Detection Pipeline — Video False Positive Fix
=======================================================
Key improvements for video analysis:
  1. Higher verdict threshold for video (0.65 vs 0.5 for images)
  2. Temporal consistency check — ignores outlier frames
  3. Majority voting on top of mean score
  4. Metadata score excluded from video (phone videos have incomplete EXIF)
  5. FFT weight reduced for video (compression artifacts mimic GAN artifacts)
  6. Minimum fake frame ratio required before calling DEEPFAKE
  7. More frames sampled (50 instead of 30)
  8. Frame quality check — skip blurry/low-quality frames
"""

import io
import os
import time
import tempfile
import numpy as np
import cv2
import torch
import torchvision.transforms as T
from PIL import Image
from typing import Optional

from utils.face_detection import detect_and_crop_face, extract_frames
from utils.fft_analysis import compute_fft_score, get_fft_visualization_data
from utils.metadata_analysis import analyze_metadata

PREPROCESS = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]),
])

ENSEMBLE_WEIGHTS = {
    "xceptionnet":  0.45,
    "efficientnet": 0.35,
    "mesonet":      0.20,
}

# ── Thresholds ────────────────────────────────────────────
# Images: standard 0.5 threshold
IMAGE_FAKE_THRESHOLD = 0.50

# Video: stricter — requires stronger evidence to avoid false positives
# Real phone videos often score 0.45-0.58 due to compression artifacts
VIDEO_FAKE_THRESHOLD     = 0.65   # mean score must exceed this
VIDEO_MIN_FAKE_RATIO     = 0.40   # at least 40% of frames must score > threshold
VIDEO_FRAME_THRESHOLD    = 0.60   # per-frame threshold for counting "fake frames"

# FFT weight reduced for video (compression mimics GAN artifacts)
VIDEO_FFT_WEIGHT      = 0.08
VIDEO_CNN_WEIGHT      = 0.92
VIDEO_METADATA_WEIGHT = 0.00   # excluded for video — phone EXIF is incomplete


class DeepfakeDetector:
    def __init__(
        self,
        weights_dir: Optional[str] = None,
        device: Optional[str] = None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.weights_dir = weights_dir or "weights"
        self.models = {}
        self._load_models()

    # ──────────────────────────────────────────
    # Model Loading
    # ──────────────────────────────────────────

    def _load_models(self):
        from models.xception_model import load_xceptionnet, XceptionWrapper
        from models.efficientnet_model import load_efficientnet, EfficientNetWithSigmoid
        from models.mesonet_model import load_mesonet

        def _w(filename):
            path = os.path.join(self.weights_dir, filename)
            return path if os.path.isfile(path) else None

        print(f"[Detector] Loading models on {self.device}...")

        xception = load_xceptionnet(_w("xception_ff++.pth"), self.device)
        self.models["xceptionnet"] = XceptionWrapper(xception)

        efficientnet = load_efficientnet(_w("efficientnet_b4_dfdc.pth"), self.device)
        self.models["efficientnet"] = EfficientNetWithSigmoid(efficientnet)

        self.models["mesonet"] = load_mesonet(_w("mesonet_inception.pth"), self.device)

        print("[Detector] Models loaded.")

    # ──────────────────────────────────────────
    # Image Analysis
    # ──────────────────────────────────────────

    def analyze_image(self, image_bytes: bytes) -> dict:
        start = time.time()

        nparr = np.frombuffer(image_bytes, np.uint8)
        bgr_image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if bgr_image is None:
            return self._error_result("Failed to decode image.")

        face_crop, face_info = detect_and_crop_face(bgr_image, target_size=(224, 224))
        if face_crop is None:
            return {
                "verdict": "UNKNOWN",
                "confidence": 0.0,
                "error": "No face detected in the image.",
                "face_detected": False,
                "processing_time_ms": int((time.time() - start) * 1000),
            }

        fft_score, fft_details = compute_fft_score(face_crop)
        fft_viz                = get_fft_visualization_data(face_crop)
        model_scores           = self._run_ensemble(face_crop)
        metadata_score, metadata_report = analyze_metadata(image_bytes)

        # Image uses full weights including metadata
        final_score = self._aggregate_image_scores(model_scores, fft_score, metadata_score)

        return self._build_result(
            final_score=final_score,
            threshold=IMAGE_FAKE_THRESHOLD,
            model_scores=model_scores,
            fft_score=fft_score,
            fft_details=fft_details,
            fft_viz=fft_viz,
            metadata_score=metadata_score,
            metadata_report=metadata_report,
            face_info=face_info,
            processing_time_ms=int((time.time() - start) * 1000),
        )

    # ──────────────────────────────────────────
    # Video Analysis — False Positive Fixed
    # ──────────────────────────────────────────

    def analyze_video(self, video_bytes: bytes, max_frames: int = 50) -> dict:
        """
        Improved video deepfake analysis with false positive protection.

        Key changes vs v1:
        - Samples 50 frames (was 30) for better statistical reliability
        - Skips blurry/low-quality frames (compression artifacts mislead CNN)
        - Uses higher threshold (0.65 vs 0.5) to avoid false positives
        - Requires minimum 40% of frames to score high before DEEPFAKE verdict
        - Excludes metadata score (phone videos have incomplete EXIF)
        - Reduces FFT weight (video compression mimics GAN artifacts)
        - Removes outlier frames using IQR method before averaging
        """
        start = time.time()

        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
            tmp.write(video_bytes)
            tmp_path = tmp.name

        try:
            frames = extract_frames(tmp_path, max_frames=max_frames)
        finally:
            os.unlink(tmp_path)

        if not frames:
            return self._error_result("No frames could be extracted from video.")

        frame_scores  = []
        faces_detected = 0
        frames_skipped = 0
        per_model_scores = {"xceptionnet": [], "efficientnet": [], "mesonet": []}

        # First pass: try with sharpness filter
        usable_frames = []
        for frame in frames:
            if self._is_sharp_enough(frame):
                usable_frames.append(frame)
            else:
                frames_skipped += 1

        # If sharpness filter removed everything, fall back to all frames
        if len(usable_frames) == 0:
            print("[Detector] All frames failed sharpness check — using all frames without filter")
            usable_frames = frames
            frames_skipped = 0

        for frame in usable_frames:
            face_crop, _ = detect_and_crop_face(frame, target_size=(224, 224))
            if face_crop is None:
                continue

            faces_detected += 1
            model_scores = self._run_ensemble(face_crop)
            fft_score, _ = compute_fft_score(face_crop)

            # Video aggregation: no metadata, reduced FFT weight
            cnn_score = sum(
                model_scores[m] * ENSEMBLE_WEIGHTS[m]
                for m in model_scores
            )
            frame_score = (
                VIDEO_CNN_WEIGHT * cnn_score +
                VIDEO_FFT_WEIGHT * fft_score
            )
            frame_scores.append(float(np.clip(frame_score, 0.0, 1.0)))

            for m in per_model_scores:
                per_model_scores[m].append(model_scores.get(m, 0.5))

        if not frame_scores:
            return self._error_result("No usable faces detected in any video frame.")

        # Remove outlier frames using IQR (frames that spike unusually high)
        cleaned_scores = self._remove_outliers(frame_scores)

        mean_score = float(np.mean(cleaned_scores))
        std_score  = float(np.std(cleaned_scores))

        # Count frames that strongly indicate fake (using stricter per-frame threshold)
        fake_frame_count = sum(1 for s in cleaned_scores if s > VIDEO_FRAME_THRESHOLD)
        fake_frame_ratio = fake_frame_count / len(cleaned_scores)

        # Dual condition: BOTH mean score AND fake ratio must exceed thresholds
        is_fake = (mean_score > VIDEO_FAKE_THRESHOLD) and (fake_frame_ratio >= VIDEO_MIN_FAKE_RATIO)
        verdict = "DEEPFAKE" if is_fake else "REAL"
        confidence = mean_score if is_fake else (1.0 - mean_score)

        # Average model scores across frames
        avg_model_scores = {
            m: round(float(np.mean(v)) * 100, 2) if v else 0.0
            for m, v in per_model_scores.items()
        }

        return {
            "verdict":          verdict,
            "confidence":       round(confidence * 100, 2),
            "fake_probability": round(mean_score * 100, 2),
            "face_detected":    True,
            "is_video":         True,

            # Frame statistics
            "frames_analyzed":  len(cleaned_scores),
            "frames_with_face": faces_detected,
            "frames_skipped_blurry": frames_skipped,
            "fake_frames":      fake_frame_count,
            "real_frames":      len(cleaned_scores) - fake_frame_count,
            "fake_frame_ratio": round(fake_frame_ratio * 100, 1),
            "score_std_dev":    round(std_score, 4),

            # Thresholds used (for transparency)
            "thresholds_used": {
                "verdict_threshold":    VIDEO_FAKE_THRESHOLD,
                "min_fake_frame_ratio": VIDEO_MIN_FAKE_RATIO,
            },

            # Model scores averaged across all frames
            "model_scores": avg_model_scores,

            "processing_time_ms": int((time.time() - start) * 1000),
        }

    # ──────────────────────────────────────────
    # Helpers
    # ──────────────────────────────────────────

    def _run_ensemble(self, face_bgr: np.ndarray) -> dict:
        face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
        pil_face = Image.fromarray(face_rgb)
        tensor = PREPROCESS(pil_face).unsqueeze(0).to(self.device)
        scores = {}
        with torch.no_grad():
            for name, model in self.models.items():
                prob = model(tensor).squeeze().item()
                scores[name] = round(float(prob), 4)
        return scores

    def _aggregate_image_scores(
        self,
        model_scores: dict,
        fft_score: float,
        metadata_score: float,
    ) -> float:
        cnn_score = sum(
            model_scores[m] * ENSEMBLE_WEIGHTS[m]
            for m in model_scores
        )
        final = (
            0.75 * cnn_score +
            0.15 * fft_score +
            0.10 * metadata_score
        )
        return float(np.clip(final, 0.0, 1.0))

    def _is_sharp_enough(self, frame: np.ndarray, threshold: float = 15.0) -> bool:
        """
        Check if a frame is sharp enough to be useful.
        Blurry frames (from motion blur, compression) score low on Laplacian variance.
        Real phone video frames are often blurry between keyframes — skip them.
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        return laplacian_var >= threshold

    def _remove_outliers(self, scores: list) -> list:
        """
        Remove outlier frame scores using IQR method.
        Prevents a few compressed/motion-blurred frames from skewing the verdict.
        """
        if len(scores) < 6:
            return scores  # Not enough data to remove outliers

        arr = np.array(scores)
        q1, q3 = np.percentile(arr, 25), np.percentile(arr, 75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        cleaned = [s for s in scores if lower <= s <= upper]
        return cleaned if cleaned else scores  # Fallback to original if all removed

    def _build_result(self, final_score, threshold, model_scores, fft_score,
                      fft_details, fft_viz, metadata_score, metadata_report,
                      face_info, processing_time_ms) -> dict:
        verdict    = "DEEPFAKE" if final_score > threshold else "REAL"
        confidence = final_score if verdict == "DEEPFAKE" else (1.0 - final_score)
        artifact_signals = self._derive_artifact_signals(model_scores, fft_details)

        return {
            "verdict":          verdict,
            "confidence":       round(confidence * 100, 2),
            "fake_probability": round(final_score * 100, 2),
            "face_detected":    True,
            "is_video":         False,
            "model_scores": {
                "xceptionnet":  round(model_scores.get("xceptionnet",  0) * 100, 2),
                "efficientnet": round(model_scores.get("efficientnet", 0) * 100, 2),
                "mesonet":      round(model_scores.get("mesonet",      0) * 100, 2),
            },
            "fft": {
                "score":         round(fft_score * 100, 2),
                "details":       fft_details,
                "visualization": fft_viz,
            },
            "metadata": {
                "score":  round(metadata_score * 100, 2),
                "report": metadata_report,
            },
            "face_info":        face_info,
            "artifact_signals": artifact_signals,
            "processing_time_ms": processing_time_ms,
        }

    def _derive_artifact_signals(self, model_scores: dict, fft_details: dict) -> list:
        signals = []
        if model_scores.get("xceptionnet", 0) > 0.6:
            signals.append({"region": "Global Texture", "severity": "high",
                             "description": "XceptionNet detected manipulation artifacts in facial textures"})
        if model_scores.get("efficientnet", 0) > 0.6:
            signals.append({"region": "Facial Boundaries", "severity": "medium",
                             "description": "EfficientNet flagged blending inconsistencies at facial edges"})
        if model_scores.get("mesonet", 0) > 0.6:
            signals.append({"region": "Mesoscopic Features", "severity": "medium",
                             "description": "MesoNet detected mesoscopic-level manipulation patterns"})
        if fft_details.get("checkerboard_score", 0) > 0.5:
            signals.append({"region": "Frequency Domain", "severity": "high",
                             "description": "Checkerboard artifacts detected — characteristic of GAN upsampling"})
        if fft_details.get("high_frequency_ratio", 0) > 0.5:
            signals.append({"region": "High-Frequency Components", "severity": "medium",
                             "description": "Elevated high-frequency energy indicating synthetic generation"})
        if fft_details.get("radial_anomaly", 0) > 0.5:
            signals.append({"region": "Spectral Pattern", "severity": "low",
                             "description": "Radial power spectrum deviates from natural 1/f distribution"})
        return signals

    @staticmethod
    def _error_result(message: str) -> dict:
        return {
            "verdict":       "ERROR",
            "confidence":    0.0,
            "error":         message,
            "face_detected": False,
        }