"""Diffusion with the exact optimal denoiser for a tiny 2-D dataset (NumPy, DDIM sampling)."""

import numpy as np

rng = np.random.default_rng(0)
angles = rng.uniform(0, 2 * np.pi, 64)
data = np.c_[np.cos(angles), np.sin(angles)]  # training points on a circle
T = 100
betas = np.linspace(1e-3, 0.12, T)
alpha_bar = np.cumprod(1 - betas)


def denoise(x, t):
    """E[x0 | x_t]: a softmax-weighted average of the training points."""
    a = alpha_bar[t]
    d2 = ((x[:, None, :] - np.sqrt(a) * data[None]) ** 2).sum(-1)
    logits = -d2 / (2 * (1 - a))
    w = np.exp(logits - logits.max(1, keepdims=True))
    w /= w.sum(1, keepdims=True)
    return w @ data


x = rng.normal(0, 1, (500, 2))  # start from pure noise
for t in range(T - 1, 0, -1):
    x0 = denoise(x, t)
    eps = (x - np.sqrt(alpha_bar[t]) * x0) / np.sqrt(1 - alpha_bar[t])
    x = np.sqrt(alpha_bar[t - 1]) * x0 + np.sqrt(1 - alpha_bar[t - 1]) * eps  # deterministic DDIM step
x = denoise(x, 0)

radius = np.linalg.norm(x, axis=1)
nearest = np.min(np.linalg.norm(x[:, None] - data[None], axis=-1), axis=1)
print(f"samples' radius {radius.mean():.3f} ± {radius.std():.3f}; median distance to the nearest training point {np.median(nearest):.4f}")
assert abs(radius.mean() - 1) < 0.05 and np.median(nearest) < 0.05  # the perfect denoiser memorises
