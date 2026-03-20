"""
Continuous Retraining Pipeline
================================
Keeps your deepfake detection models up-to-date as new AI generation
methods emerge. Fine-tunes existing models on new data automatically.

Usage:
    # Fine-tune a single model on new data
    python retrain_pipeline.py --model efficientnet --data path/to/new_dataset

    # Run full retraining pipeline
    python retrain_pipeline.py --all --data path/to/dataset --epochs 10

Dataset structure expected:
    dataset/
        real/
            img001.jpg
            img002.jpg
        fake/
            img001.jpg
            img002.jpg
"""

import os
import json
import time
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
import torchvision.transforms as T
from PIL import Image
from typing import Optional
from pathlib import Path


# ─────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────

TRAIN_TRANSFORMS = T.Compose([
    T.Resize((224, 224)),
    T.RandomHorizontalFlip(),
    T.RandomRotation(10),
    T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
    # Blur augmentation — makes model robust to JPEG compression
    T.RandomApply([T.GaussianBlur(kernel_size=3)], p=0.3),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

VAL_TRANSFORMS = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


class DeepfakeDataset(Dataset):
    """
    Binary deepfake dataset.
    Expects folder structure: dataset/real/ and dataset/fake/
    Supports: JPEG, PNG, WebP, BMP
    """

    SUPPORTED = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

    def __init__(self, root_dir: str, transform=None):
        self.transform = transform
        self.samples = []  # (path, label) — 0=real, 1=fake

        real_dir = os.path.join(root_dir, "real")
        fake_dir = os.path.join(root_dir, "fake")

        for label, folder in [(0, real_dir), (1, fake_dir)]:
            if not os.path.isdir(folder):
                print(f"[Dataset] Warning: folder not found: {folder}")
                continue
            for fname in os.listdir(folder):
                if Path(fname).suffix.lower() in self.SUPPORTED:
                    self.samples.append((os.path.join(folder, fname), label))

        print(f"[Dataset] Loaded {len(self.samples)} samples from {root_dir}")
        real_count = sum(1 for _, l in self.samples if l == 0)
        fake_count = sum(1 for _, l in self.samples if l == 1)
        print(f"[Dataset]   Real: {real_count}  |  Fake: {fake_count}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        try:
            image = Image.open(path).convert("RGB")
        except Exception:
            image = Image.new("RGB", (224, 224), (128, 128, 128))

        if self.transform:
            image = self.transform(image)

        return image, torch.tensor(label, dtype=torch.float32)


# ─────────────────────────────────────────────
# Trainer
# ─────────────────────────────────────────────

class ModelTrainer:
    """Fine-tunes a deepfake detection model on new data."""

    def __init__(
        self,
        model: nn.Module,
        model_name: str,
        device: str,
        output_dir: str = "weights",
        learning_rate: float = 1e-5,
    ):
        self.model = model.to(device)
        self.model_name = model_name
        self.device = device
        self.output_dir = output_dir
        self.lr = learning_rate
        os.makedirs(output_dir, exist_ok=True)

        self.criterion = nn.BCELoss()
        self.optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='max', patience=2, factor=0.5
        )

        self.best_accuracy = 0.0
        self.history = []

    def train(self, data_dir: str, epochs: int = 10, batch_size: int = 16, val_split: float = 0.2):
        """
        Fine-tune the model on new dataset.

        Args:
            data_dir:   Path to dataset (must have real/ and fake/ subdirs)
            epochs:     Number of training epochs
            batch_size: Batch size
            val_split:  Fraction of data to use for validation
        """
        # Load dataset
        full_dataset = DeepfakeDataset(data_dir, transform=TRAIN_TRANSFORMS)

        if len(full_dataset) == 0:
            print("[Trainer] No data found. Check your dataset folder structure.")
            return

        # Train/val split
        val_size   = int(len(full_dataset) * val_split)
        train_size = len(full_dataset) - val_size
        train_ds, val_ds = random_split(full_dataset, [train_size, val_size])

        # Use val transforms for validation set
        val_ds.dataset = DeepfakeDataset(data_dir, transform=VAL_TRANSFORMS)

        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=0)
        val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=0)

        print(f"\n[Trainer] Starting fine-tuning: {self.model_name}")
        print(f"[Trainer] Train: {train_size}  |  Val: {val_size}  |  Epochs: {epochs}")
        print(f"[Trainer] Device: {self.device}  |  LR: {self.lr}")
        print("─" * 60)

        for epoch in range(1, epochs + 1):
            train_loss, train_acc = self._train_epoch(train_loader)
            val_loss,   val_acc   = self._val_epoch(val_loader)

            self.scheduler.step(val_acc)

            self.history.append({
                "epoch":      epoch,
                "train_loss": round(train_loss, 4),
                "train_acc":  round(train_acc,  4),
                "val_loss":   round(val_loss,   4),
                "val_acc":    round(val_acc,    4),
            })

            print(f"Epoch {epoch:3d}/{epochs} | "
                  f"Train Loss: {train_loss:.4f} Acc: {train_acc:.2%} | "
                  f"Val Loss: {val_loss:.4f} Acc: {val_acc:.2%}"
                  + (" ← BEST" if val_acc > self.best_accuracy else ""))

            # Save best model
            if val_acc > self.best_accuracy:
                self.best_accuracy = val_acc
                self._save_checkpoint(epoch, val_acc)

        # Save training history
        history_path = os.path.join(self.output_dir, f"{self.model_name}_history.json")
        with open(history_path, "w") as f:
            json.dump(self.history, f, indent=2)

        print(f"\n[Trainer] Done. Best val accuracy: {self.best_accuracy:.2%}")
        print(f"[Trainer] Weights saved to: {self.output_dir}/")

    def _train_epoch(self, loader):
        self.model.train()
        total_loss, correct, total = 0.0, 0, 0

        for images, labels in loader:
            images, labels = images.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()

            outputs = self.model(images).squeeze()
            loss = self.criterion(outputs, labels)
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item() * len(labels)
            preds = (outputs > 0.5).float()
            correct += (preds == labels).sum().item()
            total += len(labels)

        return total_loss / total, correct / total

    def _val_epoch(self, loader):
        self.model.eval()
        total_loss, correct, total = 0.0, 0, 0

        with torch.no_grad():
            for images, labels in loader:
                images, labels = images.to(self.device), labels.to(self.device)
                outputs = self.model(images).squeeze()
                loss = self.criterion(outputs, labels)

                total_loss += loss.item() * len(labels)
                preds = (outputs > 0.5).float()
                correct += (preds == labels).sum().item()
                total += len(labels)

        return total_loss / total, correct / total

    def _save_checkpoint(self, epoch: int, val_acc: float):
        filename = f"{self.model_name}_finetuned_acc{val_acc:.3f}.pth"
        path = os.path.join(self.output_dir, filename)
        torch.save({
            "epoch":           epoch,
            "val_accuracy":    val_acc,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
        }, path)

        # Also save as the "best" file for easy loading
        best_path = os.path.join(self.output_dir, f"{self.model_name}_best.pth")
        torch.save(self.model.state_dict(), best_path)


# ─────────────────────────────────────────────
# CLI entry point
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Deepfake Detection — Retraining Pipeline")
    parser.add_argument("--model",   choices=["efficientnet", "xceptionnet", "mesonet", "diffusion", "all"],
                        default="efficientnet", help="Which model to fine-tune")
    parser.add_argument("--data",    required=True, help="Path to dataset (must have real/ and fake/ subdirs)")
    parser.add_argument("--epochs",  type=int, default=10)
    parser.add_argument("--batch",   type=int, default=16)
    parser.add_argument("--lr",      type=float, default=1e-5)
    parser.add_argument("--weights", default="weights", help="Directory to load/save weights")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Pipeline] Device: {device}")

    models_to_train = (
        ["efficientnet", "xceptionnet", "mesonet", "diffusion"]
        if args.model == "all"
        else [args.model]
    )

    for model_name in models_to_train:
        print(f"\n{'='*60}")
        print(f"  Fine-tuning: {model_name.upper()}")
        print(f"{'='*60}")

        model = _load_model_for_training(model_name, args.weights, device)
        trainer = ModelTrainer(
            model=model,
            model_name=model_name,
            device=device,
            output_dir=args.weights,
            learning_rate=args.lr,
        )
        trainer.train(
            data_dir=args.data,
            epochs=args.epochs,
            batch_size=args.batch,
        )

    print("\n[Pipeline] All models retrained successfully!")
    print("[Pipeline] Restart the API to load the updated weights.")


def _load_model_for_training(model_name: str, weights_dir: str, device: str) -> nn.Module:
    """Load a model with existing weights (if available) for fine-tuning."""
    import sys
    sys.path.insert(0, os.path.dirname(__file__))

    def get_weights(name):
        # Try best file first, then original
        for fname in [f"{name}_best.pth", f"{name}_ff++.pth", f"{name}_dfdc.pth", f"{name}_inception.pth"]:
            p = os.path.join(weights_dir, fname)
            if os.path.isfile(p):
                return p
        return None

    if model_name == "efficientnet":
        from models.efficientnet_model import load_efficientnet
        return load_efficientnet(get_weights("efficientnet"), device)
    elif model_name == "xceptionnet":
        from models.xception_model import load_xceptionnet
        m = load_xceptionnet(get_weights("xceptionnet"), device)
        return m.base if hasattr(m, 'base') else m
    elif model_name == "mesonet":
        from models.mesonet_model import load_mesonet
        return load_mesonet(get_weights("mesonet"), device)
    elif model_name == "diffusion":
        from models.diffusion_detector import load_diffusion_detector
        return load_diffusion_detector(get_weights("diffusion"), device)
    else:
        raise ValueError(f"Unknown model: {model_name}")


if __name__ == "__main__":
    main()