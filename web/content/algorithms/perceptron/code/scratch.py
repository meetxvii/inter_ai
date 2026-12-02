"""The perceptron learning rule from scratch."""

import numpy as np

rng = np.random.default_rng(0)
X = np.r_[rng.normal([-2, -2], 0.8, (50, 2)), rng.normal([2, 2], 0.8, (50, 2))]
y = np.r_[-np.ones(50), np.ones(50)]

w, b = np.zeros(2), 0.0
for epoch in range(100):
    mistakes = 0
    for i in rng.permutation(len(X)):
        if y[i] * (X[i] @ w + b) <= 0:  # wrong side (or on the line): update
            w += y[i] * X[i]
            b += y[i]
            mistakes += 1
    if mistakes == 0:
        break

print(f"converged after {epoch + 1} epochs: w={w.round(2)}, b={b:.2f}")
assert np.all(np.sign(X @ w + b) == y)
