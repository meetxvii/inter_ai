"""Activations and their derivatives, and how gradients shrink through a deep stack."""

import numpy as np

acts = {
    "sigmoid": (lambda z: 1 / (1 + np.exp(-z)), lambda z: (s := 1 / (1 + np.exp(-z))) * (1 - s)),
    "tanh": (np.tanh, lambda z: 1 - np.tanh(z) ** 2),
    "relu": (lambda z: np.maximum(0, z), lambda z: (z > 0).astype(float)),
}

rng = np.random.default_rng(0)
width, depth = 64, 20
for name, (f, df) in acts.items():
    gain = 2.0 if name == "relu" else 1.0  # He init for ReLU, Xavier-style otherwise
    Ws = [rng.normal(0, np.sqrt(gain / width), (width, width)) for _ in range(depth)]
    h, zs = rng.normal(0, 1, width), []
    for W in Ws:
        z = W @ h
        zs.append(z)
        h = f(z)
    g = np.ones(width)  # dL/dh at the top
    for W, z in zip(reversed(Ws), reversed(zs)):
        g = W.T @ (g * df(z))
    print(f"{name:8s} gradient norm at layer 0: {np.linalg.norm(g):.2e}")
