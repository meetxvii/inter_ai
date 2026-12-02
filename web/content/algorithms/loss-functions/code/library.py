"""PyTorch's built-in losses on the same predictions."""

import torch
from torch import nn

pred = torch.tensor([2.5, 0.0, 2.0, 8.0])
target = torch.tensor([3.0, -0.5, 2.0, 7.0])
for loss in [nn.MSELoss(), nn.L1Loss(), nn.HuberLoss(delta=1.0)]:
    print(f"{type(loss).__name__:10s} {loss(pred, target).item():.4f}")

logits = torch.tensor([[2.0, 0.5, -1.0], [0.1, 0.2, 3.0]])
labels = torch.tensor([0, 2])
ce = nn.CrossEntropyLoss()(logits, labels)  # applies log-softmax internally: pass raw logits
manual = -torch.log_softmax(logits, dim=1)[torch.arange(2), labels].mean()
print(f"cross-entropy {ce.item():.4f}")
assert torch.isclose(ce, manual)
