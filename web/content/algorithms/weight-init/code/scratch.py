"""Activation scale through 12 ReLU layers for different init scales."""

import numpy as np

rng = np.random.default_rng(0)
n, depth = 256, 12
x = rng.normal(0, 1, (512, n))
for name, std in [("too small", 0.01), ("Xavier", np.sqrt(1 / n)), ("He", np.sqrt(2 / n)), ("too large", 0.2)]:
    h = x
    for _ in range(depth):
        h = np.maximum(0, h @ rng.normal(0, std, (n, n)))
    print(f"{name:9s} std after {depth} layers: {h.std():.3e}")

h = x
for _ in range(depth):
    h = np.maximum(0, h @ rng.normal(0, np.sqrt(2 / n), (n, n)))
assert 0.1 < h.std() < 10  # He init keeps ReLU signals at a sane scale
