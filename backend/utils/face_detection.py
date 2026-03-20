"""
Face detection and cropping utilities.
Uses MTCNN for robust multi-face detection, with OpenCV Haar cascade as fallback.
"""

import cv2
import numpy as np
from PIL import Image
from typing import Optional, Tuple


def detect_and_crop_face(
    image: np.ndarray,
    target_size: Tuple[int, int] = (224, 224),
    margin: float = 0.2,
) -> Tuple[Optional[np.ndarray], Optional[dict]]:
    """
    Detect the primary face in an image and return a cropped, resized face region.

    Args:
        image:       BGR numpy array (as returned by cv2.imread / cv2.VideoCapture).
        target_size: (width, height) to resize the cropped face to.
        margin:      Fractional margin to add around the detected bounding box.

    Returns:
        (face_crop, face_info) where face_crop is a BGR numpy array of shape
        (target_size[1], target_size[0], 3), or (None, None) if no face is found.
        face_info contains bounding box coordinates and landmarks if available.
    """
    # Try MTCNN first (most accurate)
    result = _detect_with_mtcnn(image, target_size, margin)
    if result[0] is not None:
        return result

    # Fallback: OpenCV DNN face detector (faster, decent accuracy)
    result = _detect_with_opencv_dnn(image, target_size, margin)
    if result[0] is not None:
        return result

    # Last resort: Haar cascade
    return _detect_with_haar(image, target_size, margin)


def _detect_with_mtcnn(
    image: np.ndarray,
    target_size: Tuple[int, int],
    margin: float,
) -> Tuple[Optional[np.ndarray], Optional[dict]]:
    try:
        from facenet_pytorch import MTCNN
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
        mtcnn = MTCNN(keep_all=False, device=device, min_face_size=20)
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)

        boxes, probs, landmarks = mtcnn.detect(pil_img, landmarks=True)
        if boxes is None or len(boxes) == 0:
            return None, None

        # Use the highest-confidence face
        best_idx = int(np.argmax(probs))
        x1, y1, x2, y2 = [int(v) for v in boxes[best_idx]]
        w, h = x2 - x1, y2 - y1

        # Add margin
        mx, my = int(w * margin), int(h * margin)
        ih, iw = image.shape[:2]
        x1 = max(0, x1 - mx)
        y1 = max(0, y1 - my)
        x2 = min(iw, x2 + mx)
        y2 = min(ih, y2 + my)

        face_crop = image[y1:y2, x1:x2]
        face_crop = cv2.resize(face_crop, target_size)

        face_info = {
            "method": "mtcnn",
            "bbox": [x1, y1, x2, y2],
            "confidence": float(probs[best_idx]),
            "landmarks": landmarks[best_idx].tolist() if landmarks is not None else None,
        }
        return face_crop, face_info

    except ImportError:
        return None, None
    except Exception:
        return None, None


def _detect_with_opencv_dnn(
    image: np.ndarray,
    target_size: Tuple[int, int],
    margin: float,
) -> Tuple[Optional[np.ndarray], Optional[dict]]:
    """OpenCV DNN-based face detector using ResNet SSD."""
    try:
        import urllib.request, os, tempfile

        # Model files (downloaded on first use)
        model_dir = os.path.join(tempfile.gettempdir(), "opencv_face_dnn")
        os.makedirs(model_dir, exist_ok=True)
        prototxt = os.path.join(model_dir, "deploy.prototxt")
        caffemodel = os.path.join(model_dir, "res10_300x300_ssd_iter_140000.caffemodel")

        if not os.path.exists(prototxt):
            urllib.request.urlretrieve(
                "https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt",
                prototxt,
            )
        if not os.path.exists(caffemodel):
            urllib.request.urlretrieve(
                "https://github.com/opencv/opencv_3rdparty/raw/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel",
                caffemodel,
            )

        net = cv2.dnn.readNetFromCaffe(prototxt, caffemodel)
        h, w = image.shape[:2]
        blob = cv2.dnn.blobFromImage(cv2.resize(image, (300, 300)), 1.0, (300, 300), (104.0, 177.0, 123.0))
        net.setInput(blob)
        detections = net.forward()

        best_conf, best_box = 0, None
        for i in range(detections.shape[2]):
            conf = float(detections[0, 0, i, 2])
            if conf > 0.5 and conf > best_conf:
                box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                best_conf = conf
                best_box = box.astype(int)

        if best_box is None:
            return None, None

        x1, y1, x2, y2 = best_box
        bw, bh = x2 - x1, y2 - y1
        mx, my = int(bw * margin), int(bh * margin)
        x1 = max(0, x1 - mx)
        y1 = max(0, y1 - my)
        x2 = min(w, x2 + mx)
        y2 = min(h, y2 + my)

        face_crop = image[y1:y2, x1:x2]
        face_crop = cv2.resize(face_crop, target_size)
        return face_crop, {"method": "opencv_dnn", "bbox": [x1, y1, x2, y2], "confidence": best_conf}

    except Exception:
        return None, None


def _detect_with_haar(
    image: np.ndarray,
    target_size: Tuple[int, int],
    margin: float,
) -> Tuple[Optional[np.ndarray], Optional[dict]]:
    """OpenCV Haar cascade face detector (always available, less accurate)."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

    if len(faces) == 0:
        return None, None

    # Use the largest detected face
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    mx, my = int(w * margin), int(h * margin)
    ih, iw = image.shape[:2]
    x1 = max(0, x - mx)
    y1 = max(0, y - my)
    x2 = min(iw, x + w + mx)
    y2 = min(ih, y + h + my)

    face_crop = image[y1:y2, x1:x2]
    face_crop = cv2.resize(face_crop, target_size)
    return face_crop, {"method": "haar", "bbox": [x1, y1, x2, y2], "confidence": None}


def extract_frames(video_path: str, max_frames: int = 30, step: int = 5) -> list:
    """
    Extract evenly sampled frames from a video file.

    Args:
        video_path:  Path to the video file.
        max_frames:  Maximum number of frames to extract.
        step:        Extract every N-th frame.

    Returns:
        List of BGR numpy arrays.
    """
    cap = cv2.VideoCapture(video_path)
    frames = []
    frame_idx = 0

    while cap.isOpened() and len(frames) < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % step == 0:
            frames.append(frame)
        frame_idx += 1

    cap.release()
    return frames
