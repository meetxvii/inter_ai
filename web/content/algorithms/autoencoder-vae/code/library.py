"""PyTorch VAE on 2-D data with a 1-D latent: reparameterisation trick and the ELBO."""

import math

import torch
from torch import nn

torch.manual_seed(0)
t = torch.rand(512) * 2 * math.pi
X = torch.stack([torch.cos(t), torch.sin(t)], 1) + 0.05 * torch.randn(512, 2)  # a noisy circle

enc = nn.Sequential(nn.Linear(2, 32), nn.Tanh(), nn.Linear(32, 2))  # outputs μ and log σ²
dec = nn.Sequential(nn.Linear(1, 32), nn.Tanh(), nn.Linear(32, 2))
opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=0.01)
beta = 0.01
for step in range(800):
    mu, logvar = enc(X).chunk(2, dim=1)
    z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)  # reparameterisation trick
    recon = ((dec(z) - X) ** 2).sum(1).mean()
    kl = 0.5 * (mu**2 + logvar.exp() - logvar - 1).sum(1).mean()
    loss = recon + beta * kl
    opt.zero_grad()
    loss.backward()
    opt.step()

samples = dec(torch.randn(1000, 1)).detach()  # generate from the prior
radius = samples.norm(dim=1)
print(f"reconstruction {recon.item():.4f}, KL {kl.item():.3f}; generated radius {radius.mean():.2f} ± {radius.std():.2f}")
assert recon.item() < 0.1 and abs(radius.mean().item() - 1) < 0.15
