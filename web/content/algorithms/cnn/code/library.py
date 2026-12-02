"""PyTorch: a small CNN, its feature-map shapes and parameter counts."""

import torch
from torch import nn

model = nn.Sequential(
    nn.Conv2d(1, 8, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # 28 → 14
    nn.Conv2d(8, 16, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # 14 → 7
    nn.Flatten(), nn.Linear(16 * 7 * 7, 10),
)
x = torch.randn(4, 1, 28, 28)
for layer in model:
    x = layer(x)
    print(f"{type(layer).__name__:10s} → {tuple(x.shape)}")

conv_params = sum(p.numel() for m in model if isinstance(m, nn.Conv2d) for p in m.parameters())
print("conv parameters:", conv_params, "(independent of image size)")
assert conv_params == (3 * 3 * 1 * 8 + 8) + (3 * 3 * 8 * 16 + 16)
