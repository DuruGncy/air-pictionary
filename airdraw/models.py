"""Model definitions shared by training (train_cnn.py) and live inference (Day 3).

Kept in the package so the live app can rebuild the exact architecture from a checkpoint.
"""
import torch
from torch import nn


def _block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class DoodleCNN(nn.Module):
    """Small CNN for 1-channel doodle rasters.

    3 conv blocks (32-64-128; conv3x3 + BN + ReLU + maxpool): 28 -> 14 -> 7 -> 3. An adaptive
    pool to 3x3 makes the head size-independent (28 is a no-op; 64 gives 8 -> 3), then dropout +
    linear. ~130k parameters for 30 classes: small enough for fast CPU inference.
    """

    def __init__(self, num_classes: int, channels=(32, 64, 128), dropout: float = 0.3):
        super().__init__()
        c1, c2, c3 = channels
        self.features = nn.Sequential(_block(1, c1), _block(c1, c2), _block(c2, c3), nn.AdaptiveAvgPool2d(3))
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(c3 * 9, num_classes))
        self.arch = {"name": "DoodleCNN", "num_classes": num_classes, "channels": list(channels),
                     "dropout": dropout}

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B, 1, H, W) in [0, 1]
        return self.head(self.features(x))


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def load_cnn(path, map_location="cpu"):
    """Load a checkpoint written by train_cnn.py -> (model in eval mode, class names, size)."""
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    a = ckpt["arch"]
    model = DoodleCNN(a["num_classes"], tuple(a["channels"]), a["dropout"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt["class_names"], ckpt["size"]
