"""Logistic regression from scratch: batch gradient descent on cross-entropy."""

import numpy as np

rng = np.random.default_rng(0)
n = 400
X = np.r_[rng.normal([-1, -1], 0.8, (n // 2, 2)), rng.normal([1, 1], 0.8, (n // 2, 2))]
y = np.r_[np.zeros(n // 2), np.ones(n // 2)]


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


Xb = np.c_[np.ones(n), X]  # bias column
w = np.zeros(3)
lr, l2 = 0.5, 1e-3
for step in range(500):
    p = sigmoid(Xb @ w)
    grad = Xb.T @ (p - y) / n  # cross-entropy gradient: (prediction − label) · features
    grad[1:] += l2 * w[1:]  # don't regularise the bias
    w -= lr * grad

p = sigmoid(Xb @ w)
loss = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
accuracy = np.mean((p > 0.5) == y)
print(f"weights {np.round(w, 3)}  loss {loss:.3f}  accuracy {accuracy:.1%}")
print("odds multiplier per unit of x1:", round(float(np.exp(w[1])), 2))
assert accuracy > 0.9
