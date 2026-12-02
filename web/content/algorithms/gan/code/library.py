"""PyTorch GAN on 1-D data: alternate discriminator and (non-saturating) generator updates."""

import torch
from torch import nn

torch.manual_seed(0)
G = nn.Sequential(nn.Linear(1, 32), nn.LeakyReLU(0.1), nn.Linear(32, 1))
D = nn.Sequential(nn.Linear(1, 32), nn.LeakyReLU(0.1), nn.Linear(32, 1))  # outputs a logit
opt_g = torch.optim.Adam(G.parameters(), lr=0.002, betas=(0.5, 0.999))
opt_d = torch.optim.Adam(D.parameters(), lr=0.002, betas=(0.5, 0.999))
bce = nn.BCEWithLogitsLoss()

for step in range(1500):
    real = 1.0 + 0.5 * torch.randn(128, 1)
    fake = G(torch.randn(128, 1))
    d_loss = bce(D(real), torch.ones(128, 1)) + bce(D(fake.detach()), torch.zeros(128, 1))
    opt_d.zero_grad()
    d_loss.backward()
    opt_d.step()
    g_loss = bce(D(fake), torch.ones(128, 1))  # non-saturating: make D call fakes real
    opt_g.zero_grad()
    g_loss.backward()
    opt_g.step()

with torch.no_grad():
    samples = G(torch.randn(5000, 1))
print(f"generated mean {samples.mean():.2f} (target 1.00), std {samples.std():.2f} (target 0.50)")
assert abs(samples.mean().item() - 1.0) < 0.2 and 0.25 < samples.std().item() < 0.8
