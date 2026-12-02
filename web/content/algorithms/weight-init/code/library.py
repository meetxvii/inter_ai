"""PyTorch: the built-in initialisers and what they do to a deep ReLU stack."""

import torch
from torch import nn

torch.manual_seed(0)
x = torch.randn(512, 256)


def final_std(init):
    layers = []
    for _ in range(12):
        lin = nn.Linear(256, 256, bias=False)
        init(lin.weight)
        layers += [lin, nn.ReLU()]
    with torch.no_grad():
        return nn.Sequential(*layers)(x).std().item()


he = final_std(lambda w: nn.init.kaiming_normal_(w, nonlinearity="relu"))
xavier = final_std(nn.init.xavier_normal_)
print(f"Kaiming (He): {he:.3f}   Xavier: {xavier:.4f}")
assert he > 10 * xavier  # Xavier halves the ReLU signal every layer
