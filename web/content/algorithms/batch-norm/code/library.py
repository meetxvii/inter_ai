"""PyTorch BatchNorm1d: training vs eval mode, and LayerNorm for comparison."""

import torch
from torch import nn

torch.manual_seed(0)
x = torch.randn(32, 8) * 3 + 5
bn = nn.BatchNorm1d(8)

bn.train()
y_train = bn(x)  # uses this batch's statistics (and updates running stats)
bn.eval()
y_eval = bn(x)  # uses the running statistics instead
print(f"train mode: mean {y_train.mean():.3f}, std {y_train.std():.3f}")
print(f"eval mode:  mean {y_eval.mean():.3f}  (running stats have only seen one batch)")

ln = nn.LayerNorm(8)
print(f"LayerNorm per-row mean {ln(x)[0].mean():.3f}: normalises each example, not each feature")
assert abs(y_train.mean().item()) < 1e-5 and abs(y_eval.mean().item()) > 1
