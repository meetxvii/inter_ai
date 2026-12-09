"""LoRA in PyTorch: freeze a linear layer, learn a rank-r update B @ A, and count the trainable parameters."""

import torch
from torch import nn


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 4, alpha: float = 8.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)  # the pretrained weights stay frozen
        self.A = nn.Parameter(torch.randn(r, base.in_features) / base.in_features**0.5)
        self.B = nn.Parameter(torch.zeros(base.out_features, r))  # zero init: the adapter starts as a no-op
        self.scale = alpha / r

    def forward(self, x):
        return self.base(x) + (x @ self.A.T @ self.B.T) * self.scale


torch.manual_seed(0)
d = 64
base = nn.Linear(d, d, bias=False)
layer = LoRALinear(base, r=4)

x = torch.randn(8, d)
assert torch.allclose(layer(x), base(x))  # before training the adapter changes nothing

trainable = sum(p.numel() for p in layer.parameters() if p.requires_grad)
assert trainable == 2 * d * 4 and trainable < d * d  # 512 instead of 4096

# Learn a rank-2 target update with a rank-4 adapter
target = torch.randn(d, 2) @ torch.randn(2, d) / d**0.5
opt = torch.optim.Adam([layer.A, layer.B], lr=1e-2)
y = base(x) + x @ target.T
first = torch.nn.functional.mse_loss(layer(x), y).item()
for _ in range(400):
    opt.zero_grad()
    loss = torch.nn.functional.mse_loss(layer(x), y)
    loss.backward()
    opt.step()
assert loss.item() < 0.1 * first
print(f"loss {first:.3f} -> {loss.item():.4f} with {trainable} trainable parameters")
