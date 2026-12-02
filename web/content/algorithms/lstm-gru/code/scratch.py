"""An LSTM cell from scratch: one forward step, and why its memory survives."""

import numpy as np

rng = np.random.default_rng(0)
d_in, d_h = 3, 4
W = rng.normal(0, 0.3, (4 * d_h, d_in + d_h))  # stacked weights for gates f, i, o and candidate g
b = np.zeros(4 * d_h)
b[:d_h] = 3.0  # forget-gate bias: σ(3) ≈ 0.95 keeps the memory for dozens of steps (σ(1) ≈ 0.73 would leak)
sig = lambda z: 1 / (1 + np.exp(-z))


def lstm_step(x, h, c):
    z = W @ np.r_[x, h] + b
    f, i, o, g = sig(z[:d_h]), sig(z[d_h : 2 * d_h]), sig(z[2 * d_h : 3 * d_h]), np.tanh(z[3 * d_h :])
    c = f * c + i * g  # additive update: the gradient along c is just f
    return o * np.tanh(c), c, f


h, c = np.zeros(d_h), np.zeros(d_h)
grad_along_cell = 1.0
for t in range(50):
    h, c, f = lstm_step(rng.normal(0, 0.1, d_in), h, c)
    grad_along_cell *= f.mean()
print(f"gradient carried along the cell state over 50 steps ≈ {grad_along_cell:.3f}")
print(f"vanilla tanh RNN with weight 0.7 over 50 steps ≈ {0.7**50:.1e}")
assert grad_along_cell > 1e-2 > 1e-6 > 0.7**50
