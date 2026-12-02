"""PyTorch: train a tiny noise-prediction network on 2-D data, then sample with DDPM."""

import math

import torch
from torch import nn

torch.manual_seed(0)
angles = torch.rand(2048) * 2 * math.pi
data = torch.stack([torch.cos(angles), torch.sin(angles)], 1)
T = 50
betas = torch.linspace(1e-3, 0.2, T)
alpha_bar = torch.cumprod(1 - betas, 0)

net = nn.Sequential(nn.Linear(3, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 2))
opt = torch.optim.Adam(net.parameters(), lr=2e-3)
for step in range(1500):
    x0 = data[torch.randint(0, len(data), (256,))]
    t = torch.randint(0, T, (256,))
    eps = torch.randn_like(x0)
    a = alpha_bar[t][:, None]
    xt = a.sqrt() * x0 + (1 - a).sqrt() * eps  # jump straight to noise level t
    loss = ((net(torch.cat([xt, t[:, None] / T], 1)) - eps) ** 2).mean()  # predict the noise
    opt.zero_grad()
    loss.backward()
    opt.step()

with torch.no_grad():
    x = torch.randn(1000, 2)
    for t in reversed(range(T)):
        eps_hat = net(torch.cat([x, torch.full((1000, 1), t / T)], 1))
        x = (x - betas[t] / (1 - alpha_bar[t]).sqrt() * eps_hat) / (1 - betas[t]).sqrt()
        if t > 0:
            x += betas[t].sqrt() * torch.randn_like(x)
radius = x.norm(dim=1)
print(f"noise-prediction loss {loss.item():.3f}; sampled radius {radius.mean():.2f} ± {radius.std():.2f} (data: 1.00)")
assert abs(radius.mean().item() - 1) < 0.2
