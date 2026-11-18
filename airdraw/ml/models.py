"""Model definitions shared by training (train_cnn.py, train_rnn.py) and live inference (Day 3).

Kept in the package so the live app can rebuild the exact architecture from a checkpoint.
Day 5 adds the causal stroke-sequence model `DoodleGRU` and `load_model(path)`, which dispatches
on the checkpoint's `arch["name"]`.
"""
import torch
import torch.nn.functional as F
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


class CausalConv1d(nn.Conv1d):
    """Conv1d that only looks back: left-pads (k - 1) * dilation zeros, so output t depends on inputs <= t."""

    def __init__(self, cin: int, cout: int, k: int, dilation: int = 1):
        super().__init__(cin, cout, k, dilation=dilation)
        self.left = (k - 1) * dilation

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, C, T)
        return super().forward(F.pad(x, (self.left, 0)))


class DoodleGRU(nn.Module):
    """Causal stroke-sequence classifier: 2x causal Conv1d (k=5) + 2-layer unidirectional GRU + linear.

    Input (B, T, 5) from `airdraw.ml.seq.encode`. Everything is causal (left-padded convs, forward-only
    GRU), so the state after point t only depends on points <= t: a partial drawing is read exactly
    like a live one. Trained with a loss on the LAST valid state of full drawings only (no
    intermediate-step loss, kept simple on purpose); the early-guess replay evaluates prefixes.
    No BatchNorm: padded batches would leak padding statistics into it.
    """

    def __init__(self, num_classes: int, n_features: int = 5, conv_channels: int = 64, kernel: int = 5,
                 hidden: int = 128, layers: int = 2, dropout: float = 0.3, rnn_dropout: float = 0.1):
        super().__init__()
        self.conv = nn.Sequential(CausalConv1d(n_features, conv_channels, kernel), nn.ReLU(inplace=True),
                                  CausalConv1d(conv_channels, conv_channels, kernel), nn.ReLU(inplace=True))
        self.gru = nn.GRU(conv_channels, hidden, num_layers=layers, batch_first=True,
                          dropout=rnn_dropout if layers > 1 else 0.0)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, num_classes))
        self.arch = {"name": "DoodleGRU", "num_classes": num_classes, "n_features": n_features,
                     "conv_channels": conv_channels, "kernel": kernel, "hidden": hidden, "layers": layers,
                     "dropout": dropout, "rnn_dropout": rnn_dropout}

    def _features(self, x: torch.Tensor) -> torch.Tensor:  # (B, T, F) -> (B, T, C)
        return self.conv(x.transpose(1, 2)).transpose(1, 2)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        """x (B, T, F) right-padded; lengths (B,) valid steps (None = all T valid) -> logits (B, classes)
        from the hidden state at each sequence's last valid step."""
        h = self._features(x)
        if lengths is None:
            _, hn = self.gru(h)
        else:
            packed = nn.utils.rnn.pack_padded_sequence(h, lengths.cpu(), batch_first=True, enforce_sorted=False)
            _, hn = self.gru(packed)
        return self.head(hn[-1])

    def forward_all(self, x: torch.Tensor) -> torch.Tensor:
        """Logits after EVERY step: (B, T, F) -> (B, T, classes). Step t equals forward(x[:, :t+1])."""
        out, _ = self.gru(self._features(x))
        return self.head(out)


def build_model(arch: dict) -> nn.Module:
    a = dict(arch)
    name = a.pop("name")
    if name == "DoodleCNN":
        return DoodleCNN(a["num_classes"], tuple(a["channels"]), a["dropout"])
    if name == "DoodleGRU":
        return DoodleGRU(**a)
    raise ValueError(f"unknown arch {name!r}")


def load_model(path, map_location="cpu"):
    """Load any checkpoint (train_cnn.py or train_rnn.py) -> (model in eval mode, class names, checkpoint dict).

    Dispatches on ckpt["arch"]["name"]. CNN checkpoints carry ckpt["size"]; GRU checkpoints carry
    ckpt["seq"] (the airdraw.ml.seq config used in training). `load_cnn` stays as before.
    """
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    model = build_model(ckpt["arch"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, list(ckpt["class_names"]), ckpt
