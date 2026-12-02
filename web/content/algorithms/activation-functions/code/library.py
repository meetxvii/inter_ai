"""PyTorch: the built-in activations, and their gradients via autograd."""

import torch

z = torch.linspace(-4, 4, 9, requires_grad=True)
for act in [torch.nn.Sigmoid(), torch.nn.Tanh(), torch.nn.ReLU(), torch.nn.LeakyReLU(0.1), torch.nn.GELU(), torch.nn.SiLU()]:
    if z.grad is not None:
        z.grad = None
    act(z).sum().backward()
    print(f"{type(act).__name__:10s} max slope {z.grad.max().item():.3f}")

z.grad = None
torch.sigmoid(z).sum().backward()
assert z.grad.max().item() <= 0.25 + 1e-6  # the sigmoid's slope never exceeds 1/4
