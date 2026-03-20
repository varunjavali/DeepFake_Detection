"""
EfficientNet-B4 for deepfake detection.
Winner-class architecture from Facebook's Deepfake Detection Challenge (DFDC).
Offers excellent accuracy/efficiency tradeoff for production deployment.
"""

import torch
import torch.nn as nn


def load_efficientnet(weights_path: str = None, device: str = "cpu") -> nn.Module:
    """
    Load EfficientNet-B4 model for deepfake detection.

    Uses timm's efficientnet_b4 architecture. If weights_path is provided,
    loads fine-tuned deepfake detection weights (DFDC-trained recommended).

    Args:
        weights_path: Path to .pth/.pt checkpoint file.
                      Recommended: DFDC challenge winner weights.
        device: 'cpu' or 'cuda'

    Returns:
        nn.Module ready for inference
    """
    try:
        import timm
    except ImportError:
        raise ImportError("timm is required for EfficientNet. Run: pip install timm")

    model = timm.create_model(
        "efficientnet_b4",
        pretrained=(weights_path is None),
        num_classes=1,
        drop_rate=0.4,
        drop_path_rate=0.2,
    )

    if weights_path:
        state_dict = torch.load(weights_path, map_location=device)
        # Support various checkpoint formats
        if "model_state_dict" in state_dict:
            state_dict = state_dict["model_state_dict"]
        elif "state_dict" in state_dict:
            state_dict = state_dict["state_dict"]
        state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
        model.load_state_dict(state_dict, strict=False)

    model.to(device)
    model.eval()
    return model


class EfficientNetWithSigmoid(nn.Module):
    """EfficientNet wrapper that ensures sigmoid output for probability scores."""

    def __init__(self, base_model: nn.Module):
        super().__init__()
        self.base = base_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.base(x)
        return torch.sigmoid(logits)
