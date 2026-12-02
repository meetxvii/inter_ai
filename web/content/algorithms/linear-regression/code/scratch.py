"""Linear regression from scratch: closed form and gradient descent agree."""

import numpy as np

rng = np.random.default_rng(0)
n = 200
X = rng.uniform(-1, 1, (n, 3))
true_w, true_b = np.array([2.0, -1.0, 0.5]), 0.3
y = X @ true_w + true_b + rng.normal(0, 0.1, n)

# Add a column of ones so the intercept is just another weight.
Xb = np.c_[np.ones(n), X]

# 1) Normal equation (solve, don't invert: it's faster and more stable)
w_closed = np.linalg.solve(Xb.T @ Xb, Xb.T @ y)

# 2) Batch gradient descent on the mean squared error
w = np.zeros(Xb.shape[1])
lr = 0.5
for step in range(2000):
    residual = Xb @ w - y
    grad = 2 / n * Xb.T @ residual
    w -= lr * grad

r2 = 1 - np.sum((Xb @ w - y) ** 2) / np.sum((y - y.mean()) ** 2)
print("closed form:", np.round(w_closed, 3))
print("grad descent:", np.round(w, 3))
print(f"R^2 = {r2:.3f}")
assert np.allclose(w, w_closed, atol=1e-4)
assert r2 > 0.98
