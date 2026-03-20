"""
Enhanced Frequency Domain Analysis
====================================
Detects both GAN artifacts AND diffusion model artifacts using:
1. FFT checkerboard detection (GAN upsampling artifacts)
2. High-frequency energy ratio
3. Spectral flatness
4. Radial power anomaly
5. [NEW] Diffusion noise kurtosis
6. [NEW] LBP uniformity (unnaturally uniform textures)
7. [NEW] Texture smoothness (missing pore detail)
8. [NEW] Facial asymmetry (AI faces too symmetric)
"""

import cv2
import numpy as np
from typing import Tuple


def compute_fft_score(image: np.ndarray) -> Tuple[float, dict]:
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    gray_256 = cv2.resize(gray, (256, 256)).astype(np.float32)
    fft = np.fft.fft2(gray_256)
    fft_shifted = np.fft.fftshift(fft)
    magnitude_spectrum = np.log1p(np.abs(fft_shifted))
    mag_norm = (magnitude_spectrum - magnitude_spectrum.min()) / (
        magnitude_spectrum.max() - magnitude_spectrum.min() + 1e-8
    )

    checkerboard_score = _detect_checkerboard_artifacts(mag_norm)
    hf_ratio           = _high_frequency_ratio(mag_norm)
    spectral_flatness  = _compute_spectral_flatness(np.abs(fft_shifted))
    radial_anomaly     = _radial_power_anomaly(np.abs(fft_shifted))
    diffusion_noise    = _diffusion_noise_kurtosis(gray_256)
    lbp_uniformity     = _lbp_uniformity_score(gray_256)
    texture_smoothness = _texture_smoothness_score(image)
    asymmetry_score    = _facial_asymmetry_score(gray_256)

    score = (
        0.20 * checkerboard_score +
        0.15 * hf_ratio           +
        0.10 * spectral_flatness  +
        0.10 * radial_anomaly     +
        0.20 * diffusion_noise    +
        0.10 * lbp_uniformity     +
        0.10 * texture_smoothness +
        0.05 * asymmetry_score
    )

    details = {
        "checkerboard_score":       round(float(checkerboard_score), 4),
        "high_frequency_ratio":     round(float(hf_ratio), 4),
        "spectral_flatness":        round(float(spectral_flatness), 4),
        "radial_anomaly":           round(float(radial_anomaly), 4),
        "diffusion_noise_kurtosis": round(float(diffusion_noise), 4),
        "lbp_uniformity":           round(float(lbp_uniformity), 4),
        "texture_smoothness":       round(float(texture_smoothness), 4),
        "facial_asymmetry":         round(float(asymmetry_score), 4),
        "magnitude_spectrum_mean":  round(float(mag_norm.mean()), 4),
        "magnitude_spectrum_std":   round(float(mag_norm.std()), 4),
    }

    return float(np.clip(score, 0.0, 1.0)), details


def _detect_checkerboard_artifacts(mag_norm):
    h, w = mag_norm.shape
    cy, cx = h // 2, w // 2
    cs = h // 8
    corners = [mag_norm[:cs,:cs], mag_norm[:cs,-cs:], mag_norm[-cs:,:cs], mag_norm[-cs:,-cs:]]
    corner_mean = np.mean([c.mean() for c in corners])
    center = mag_norm[cy-cs:cy+cs, cx-cs:cx+cs]
    ratio = corner_mean / (center.mean() + 1e-8)
    return float(np.clip((ratio - 0.10) / 0.20, 0.0, 1.0))


def _high_frequency_ratio(mag_norm):
    h, w = mag_norm.shape
    cy, cx = h // 2, w // 2
    Y, X = np.ogrid[:h, :w]
    dist = np.sqrt((X - cx)**2 + (Y - cy)**2)
    hf_energy = mag_norm[dist > min(h,w)//4].mean()
    return float(np.clip((hf_energy / (mag_norm.mean() + 1e-8) - 0.65) / 0.25, 0.0, 1.0))


def _compute_spectral_flatness(magnitude):
    flat = magnitude.flatten() + 1e-8
    flatness = np.exp(np.mean(np.log(flat))) / np.mean(flat)
    return float(np.clip((flatness - 0.10) / 0.20, 0.0, 1.0))


def _radial_power_anomaly(magnitude):
    h, w = magnitude.shape
    cy, cx = h // 2, w // 2
    Y, X = np.ogrid[:h, :w]
    dist = np.sqrt((X - cx)**2 + (Y - cy)**2).astype(int)
    max_r = min(cy, cx)
    radial_power = np.array([magnitude[dist == r].mean() if np.any(dist == r) else 0 for r in range(max_r)])
    expected = radial_power[0] / (np.arange(max_r) + 1)
    deviation = np.abs(radial_power + 1e-8 - expected) / (expected + 1e-8)
    return float(np.clip(np.percentile(deviation[1:], 90) / 2.0, 0.0, 1.0))


def _diffusion_noise_kurtosis(gray):
    try:
        from scipy import stats
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        noise = gray - blurred
        kurtosis = float(stats.kurtosis(noise.flatten()))
        return float(np.clip((3.0 - kurtosis) / 4.0, 0.0, 1.0))
    except Exception:
        return 0.0


def _lbp_uniformity_score(gray):
    try:
        gray_u8 = gray.astype(np.uint8)
        lbp = np.zeros_like(gray_u8)
        for dy, dx, bit in [(-1,-1,0),(-1,0,1),(-1,1,2),(0,1,3),(1,1,4),(1,0,5),(1,-1,6),(0,-1,7)]:
            shifted = np.roll(np.roll(gray_u8, dy, axis=0), dx, axis=1)
            lbp += ((gray_u8 >= shifted).astype(np.uint8)) << bit
        hist, _ = np.histogram(lbp.flatten(), bins=256, range=(0, 256))
        hist = hist / (hist.sum() + 1e-8)
        uniformity = float(np.sum(hist**2))
        return float(np.clip((uniformity - 0.010) / 0.025, 0.0, 1.0))
    except Exception:
        return 0.0


def _texture_smoothness_score(image):
    try:
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        gray = cv2.resize(gray, (128, 128))
        lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        smoothness = np.clip(1.0 - (lap_var / 300.0), 0.0, 1.0)
        sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        edge_density = float(np.mean(np.sqrt(sobelx**2 + sobely**2) > 10))
        edge_score = np.clip((0.15 - edge_density) / 0.10, 0.0, 1.0)
        return float(np.clip((smoothness + edge_score) / 2.0, 0.0, 1.0))
    except Exception:
        return 0.0


def _facial_asymmetry_score(gray):
    try:
        h, w = gray.shape
        left = gray[:, :w//2]
        right = np.fliplr(gray[:, w//2:])
        min_w = min(left.shape[1], right.shape[1])
        asymmetry = float(np.abs(left[:, :min_w].astype(float) - right[:, :min_w].astype(float)).mean() / 255.0)
        return float(np.clip((0.06 - asymmetry) / 0.06, 0.0, 1.0))
    except Exception:
        return 0.0


def get_fft_visualization_data(image):
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()
    gray = cv2.resize(gray, (256, 256)).astype(np.float32)
    fft = np.fft.fft2(gray)
    mag = np.log1p(np.abs(np.fft.fftshift(fft)))
    mag_norm = (mag - mag.min()) / (mag.max() - mag.min() + 1e-8)
    small = cv2.resize(mag_norm, (64, 64))
    return {"width": 64, "height": 64, "data": small.flatten().tolist()}