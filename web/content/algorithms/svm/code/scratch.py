"""A linear SVM from scratch: Pegasos (stochastic sub-gradient descent on the hinge loss)."""

import numpy as np

rng = np.random.default_rng(0)
n = 400
X = np.r_[rng.normal([-1.5, -1], 0.7, (n // 2, 2)), rng.normal([1.5, 1], 0.7, (n // 2, 2))]
y = np.r_[-np.ones(n // 2), np.ones(n // 2)]  # labels in {-1, +1}

lam = 0.01  # regularisation strength (≈ 1 / (C·n))
Xb = np.c_[X, np.ones(n)]  # fold the bias in as a constant feature
w = np.zeros(3)
for t in range(1, 20001):
    i = rng.integers(n)
    eta = 1 / (lam * t)  # Pegasos step size
    if y[i] * (Xb[i] @ w) < 1:  # inside the margin: hinge loss is active
        w = (1 - eta * lam) * w + eta * y[i] * Xb[i]
    else:  # outside the margin: only the regulariser pulls on w
        w = (1 - eta * lam) * w

w, b = w[:2], w[2]
margins = y * (X @ w + b)
accuracy = np.mean(margins > 0)
support = np.sum(margins <= 1 + 1e-3)
print(f"w={w.round(3)} b={b:.3f}  margin width {2 / np.linalg.norm(w):.3f}")
print(f"accuracy {accuracy:.1%}, points on or inside the margin: {support}")
assert accuracy > 0.95
