"""Small Convolutional Neural Network (CNN) for 28x28 doodle classification."""

import torch
from torch import nn


class DoodleCNN(nn.Module):
    """Lightweight 3-block CNN built from scratch for 28x28 grayscale drawings.

    Architecture:
      Input:  (B, 1, 28, 28)
      Block1: Conv(1->32, 3x3)  -> BatchNorm -> ReLU -> MaxPool(2)  => (B, 32, 14, 14)
      Block2: Conv(32->64, 3x3) -> BatchNorm -> ReLU -> MaxPool(2)  => (B, 64, 7, 7)
      Block3: Conv(64->128,3x3) -> BatchNorm -> ReLU -> MaxPool(2)  => (B, 128, 3, 3)
      Head:   Flatten -> Dropout(0.3) -> Linear(1152->128) -> ReLU
                      -> Dropout(0.3) -> Linear(128->num_classes)
    """

    def __init__(self, num_classes: int = 15) -> None:
        super().__init__()

        self.features = nn.Sequential(
            # Block 1: detects simple edges and short strokes.
            nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),  # 28x28 -> 14x14

            # Block 2: combines edges into corners, curves, and arcs.
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),  # 14x14 -> 7x7

            # Block 3: captures higher-level object parts (roofs, wheels, petals, etc.).
            nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),  # 7x7 -> 3x3
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=0.3),
            nn.Linear(128 * 3 * 3, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


def count_parameters(model: nn.Module) -> int:
    """Return the total number of trainable parameters in a model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    # Quick sanity check for input/output shapes and parameter count.
    net = DoodleCNN(num_classes=15)
    dummy = torch.zeros(4, 1, 28, 28)
    logits = net(dummy)
    print(f"Output shape: {tuple(logits.shape)}")
    print(f"Trainable parameters: {count_parameters(net):,}")
