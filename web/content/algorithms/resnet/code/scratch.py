"""Gradient through a deep plain stack vs a residual stack (NumPy, at initialisation)."""

import numpy as np

rng = np.random.default_rng(0)
width, depth = 32, 40
Ws = [rng.normal(0, np.sqrt(1 / width), (width, width)) for _ in range(depth)]
x0 = rng.normal(0, 1, width)


def grad_norms(residual):
    xs, zs, x = [x0], [], x0
    for W in Ws:
        z = W @ x
        zs.append(z)
        x = x + 0.2 * np.tanh(z) if residual else np.tanh(z)
        xs.append(x)
    g, norms = np.ones(width), []
    for W, z in zip(reversed(Ws), reversed(zs)):
        branch = W.T @ (g * (1 - np.tanh(z) ** 2))
        g = g + 0.2 * branch if residual else branch
        norms.append(np.linalg.norm(g))
    return norms[::-1]


plain, resid = grad_norms(False), grad_norms(True)
print(f"gradient at layer 1: plain {plain[0]:.2e}, residual {resid[0]:.2e}")
assert resid[0] > 10 * plain[0]  # ~20× here; grows with depth
