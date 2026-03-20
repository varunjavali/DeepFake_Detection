"""
MesoNet - Lightweight deepfake detection network.
Original paper: "MesoNet: a Compact Facial Video Forgery Detection Network"
Architecture designed for mesoscopic analysis of deepfake images.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MesoInception4(nn.Module):
    """
    MesoInception4: Uses Inception modules for multi-scale feature extraction.
    Uses AdaptiveAvgPool2d so it works with any input resolution (224x224, 256x256, etc.)
    """

    def __init__(self, num_classes=1):
        super(MesoInception4, self).__init__()

        # Inception Block 1
        self.inception_block1 = InceptionBlock(3, 1, 4, 4, 2)
        self.bn1 = nn.BatchNorm2d(11)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2, padding=1)

        # Inception Block 2
        self.inception_block2 = InceptionBlock(11, 2, 4, 4, 2)
        self.bn2 = nn.BatchNorm2d(12)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2, padding=1)

        # Conv Block 3
        self.conv3 = nn.Conv2d(12, 16, kernel_size=5, padding=2)
        self.relu3 = nn.ReLU(inplace=True)
        self.bn3 = nn.BatchNorm2d(16)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)

        # Conv Block 4
        self.conv4 = nn.Conv2d(16, 16, kernel_size=5, padding=2)
        self.relu4 = nn.ReLU(inplace=True)
        self.bn4 = nn.BatchNorm2d(16)

        # AdaptiveAvgPool fixes output to 2x2 regardless of input image size
        self.adaptive_pool = nn.AdaptiveAvgPool2d((2, 2))

        # Classifier
        self.dropout = nn.Dropout(0.5)
        self.fc1 = nn.Linear(16 * 2 * 2, 16)
        self.relu5 = nn.ReLU(inplace=True)
        self.fc2 = nn.Linear(16, num_classes)

    def forward(self, x):
        x = self.inception_block1(x)
        x = self.bn1(x)
        x = self.pool1(x)

        x = self.inception_block2(x)
        x = self.bn2(x)
        x = self.pool2(x)

        x = self.conv3(x)
        x = self.relu3(x)
        x = self.bn3(x)
        x = self.pool3(x)

        x = self.conv4(x)
        x = self.relu4(x)
        x = self.bn4(x)

        # Always outputs (B, 16, 2, 2)
        x = self.adaptive_pool(x)

        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        x = self.fc1(x)
        x = self.relu5(x)
        x = self.dropout(x)
        x = self.fc2(x)

        return torch.sigmoid(x)


class InceptionBlock(nn.Module):
    def __init__(self, in_channels, conv1x1, conv3x3, conv3x3_reduce, pool_proj):
        super(InceptionBlock, self).__init__()

        self.branch1 = nn.Conv2d(in_channels, conv1x1, kernel_size=1)

        self.branch2 = nn.Sequential(
            nn.Conv2d(in_channels, conv3x3, kernel_size=1),
            nn.Conv2d(conv3x3, conv3x3, kernel_size=3, padding=1)
        )

        self.branch3 = nn.Sequential(
            nn.Conv2d(in_channels, conv3x3_reduce, kernel_size=1),
            nn.Conv2d(conv3x3_reduce, conv3x3_reduce, kernel_size=5, padding=2)
        )

        self.branch4 = nn.Sequential(
            nn.MaxPool2d(kernel_size=3, stride=1, padding=1),
            nn.Conv2d(in_channels, pool_proj, kernel_size=1)
        )

    def forward(self, x):
        b1 = F.relu(self.branch1(x))
        b2 = F.relu(self.branch2(x))
        b3 = F.relu(self.branch3(x))
        b4 = F.relu(self.branch4(x))
        return torch.cat([b1, b2, b3, b4], dim=1)


def load_mesonet(weights_path: str = None, device: str = "cpu") -> MesoInception4:
    """Load MesoInception4 model, optionally with pretrained weights."""
    model = MesoInception4(num_classes=1)
    if weights_path:
        state_dict = torch.load(weights_path, map_location=device)
        if any(k.startswith("module.") for k in state_dict.keys()):
            state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
        model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model