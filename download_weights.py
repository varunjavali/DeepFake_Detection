"""
download_weights.py — Download pretrained deepfake detection model weights.

Usage:
    python download_weights.py

This script downloads publicly available pretrained weights:
  - XceptionNet trained on FaceForensics++ (binary classification)
  - MesoInception4 original weights from the paper authors

EfficientNet-B4 will fall back to ImageNet-pretrained weights via timm
if no fine-tuned checkpoint is available (still performs reasonably).

For full accuracy, download DFDC-trained EfficientNet weights from:
  https://github.com/selimsef/dfdc_deepfake_challenge
"""

import os
import urllib.request
import hashlib

WEIGHTS_DIR = os.path.join(os.path.dirname(__file__), "weights")
os.makedirs(WEIGHTS_DIR, exist_ok=True)

WEIGHTS = [
    {
        "name": "MesoInception4",
        "filename": "mesonet_inception.pth",
        # Official weights from the paper GitHub
        "url": "https://github.com/DariusAf/MesoNet/raw/master/weights/MesoInception_DF.h5",
        "note": (
            "⚠  MesoNet original weights are in Keras (.h5) format.\n"
            "   A PyTorch conversion is available at:\n"
            "   https://github.com/HongguLiu/MesoNet-Pytorch\n"
            "   Download the .pth file from their releases and place it here."
        ),
        "skip_download": True,
    },
    {
        "name": "XceptionNet (FaceForensics++)",
        "filename": "xception_ff++.pth",
        "url": None,
        "note": (
            "⚠  XceptionNet FF++ weights require accepting the FaceForensics++ license.\n"
            "   Request access at: https://github.com/ondyari/FaceForensics\n"
            "   Download xception-c0.p from their model zoo and place it in weights/\n"
            "   Rename to: xception_ff++.pth"
        ),
        "skip_download": True,
    },
    {
        "name": "EfficientNet-B4 (DFDC)",
        "filename": "efficientnet_b4_dfdc.pth",
        "url": None,
        "note": (
            "ℹ  EfficientNet-B4 DFDC weights:\n"
            "   https://github.com/selimsef/dfdc_deepfake_challenge\n"
            "   Download and rename to: efficientnet_b4_dfdc.pth\n"
            "   Without this file, ImageNet pretrained weights will be used\n"
            "   (reduced accuracy, but functional for development/testing)."
        ),
        "skip_download": True,
    },
]


def main():
    print("=" * 60)
    print("  DeepScan — Model Weight Downloader")
    print("=" * 60)
    print(f"\nWeights directory: {WEIGHTS_DIR}\n")

    for w in WEIGHTS:
        dest = os.path.join(WEIGHTS_DIR, w["filename"])
        print(f"── {w['name']}")

        if os.path.exists(dest):
            size_mb = os.path.getsize(dest) / (1024 * 1024)
            print(f"   ✓ Already present ({size_mb:.1f} MB): {dest}")
        elif w.get("skip_download"):
            print(f"   {w['note']}")
        elif w["url"]:
            print(f"   Downloading from {w['url']}...")
            try:
                urllib.request.urlretrieve(w["url"], dest, reporthook=_progress)
                print(f"\n   ✓ Saved to {dest}")
            except Exception as e:
                print(f"\n   ✗ Download failed: {e}")
        print()

    print("=" * 60)
    print("  Next steps:")
    print("  1. Place your .pth weight files in:  backend/weights/")
    print("  2. Ensure filenames match exactly:")
    for w in WEIGHTS:
        print(f"       {w['filename']}")
    print("  3. Start the API:  uvicorn app:app --reload --port 8000")
    print("=" * 60)


def _progress(count, block_size, total_size):
    pct = count * block_size * 100 // total_size
    bar = '█' * (pct // 5) + '░' * (20 - pct // 5)
    print(f"\r   [{bar}] {pct}%", end='', flush=True)


if __name__ == "__main__":
    main()
