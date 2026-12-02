"""PyTorch: a residual block, and torchvision's ResNet-18 structure."""

import torch
from torch import nn


class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False), nn.BatchNorm2d(channels), nn.ReLU(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False), nn.BatchNorm2d(channels),
        )
        nn.init.zeros_(self.body[-1].weight)  # start each block as the identity

    def forward(self, x):
        return torch.relu(x + self.body(x))  # the skip connection


block = ResidualBlock(16).eval()
x = torch.randn(1, 16, 8, 8)
print("block starts as identity (up to ReLU):", torch.allclose(block(x), torch.relu(x)))

try:
    from torchvision.models import resnet18

    print("ResNet-18 parameters:", sum(p.numel() for p in resnet18().parameters()))
except ImportError:
    print("torchvision not installed; the block above is the core idea")
assert torch.allclose(block(x), torch.relu(x))
