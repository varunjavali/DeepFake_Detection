"""
XceptionNet for deepfake detection.
Uses torchvision's pretrained Xception-like architecture via timm library.
Fine-tuned on FaceForensics++ for deepfake binary classification.
"""

import torch
import torch.nn as nn


def load_xceptionnet(weights_path: str = None, device: str = "cpu") -> nn.Module:
    """
    Load XceptionNet model for deepfake detection.
    
    Uses timm's xception architecture. If weights_path is provided, loads
    fine-tuned deepfake detection weights. Otherwise falls back to ImageNet
    pretrained weights (useful for development/testing).

    Args:
        weights_path: Path to .pth/.pt file with fine-tuned weights.
                      Download from: https://github.com/ondyari/FaceForensics
        device: 'cpu' or 'cuda'

    Returns:
        nn.Module ready for inference
    """
    try:
        import timm
    except ImportError:
        raise ImportError("timm is required for XceptionNet. Run: pip install timm")

    # Load architecture with ImageNet weights as base
    model = timm.create_model("xception", pretrained=(weights_path is None), num_classes=1)

    # Replace final classifier for binary deepfake detection
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(in_features, 1)
    )

    if weights_path:
        state_dict = torch.load(weights_path, map_location=device)
        # Support various checkpoint formats
        if "model_state_dict" in state_dict:
            state_dict = state_dict["model_state_dict"]
        elif "state_dict" in state_dict:
            state_dict = state_dict["state_dict"]
        # Strip DataParallel prefix
        state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
        model.load_state_dict(state_dict, strict=False)

    model.to(device)
    model.eval()
    return model


class XceptionWrapper(nn.Module):
    """
    Wrapper that adds sigmoid output for probability scores.
    Use this when the model doesn't include sigmoid in its forward pass.
    """

    def __init__(self, base_model: nn.Module):
        super().__init__()
        self.base = base_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.base(x)
        return torch.sigmoid(logits)
