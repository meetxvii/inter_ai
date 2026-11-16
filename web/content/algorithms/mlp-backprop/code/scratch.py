"""MLP + backprop from scratch: 2 → 16 → 1, tanh hidden layer, sigmoid output, cross-entropy loss."""

import numpy as np

rng = np.random.default_rng(0)


def make_moons(n=400, noise=0.1):
    t = rng.uniform(0, np.pi, n // 2)
    top = np.c_[np.cos(t), np.sin(t)]
    bottom = np.c_[1 - np.cos(t), 0.5 - np.sin(t)]
    X = np.r_[top, bottom] + rng.normal(0, noise, (n, 2))
    y = np.r_[np.zeros(n // 2), np.ones(n // 2)]
    return X, y


def init(sizes):
    """LeCun-style init: weights ~ N(0, 1/fan_in), zero biases."""
    return [(rng.normal(0, np.sqrt(1 / n_in), (n_in, n_out)), np.zeros(n_out))
            for n_in, n_out in zip(sizes[:-1], sizes[1:])]


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def forward(params, X):
    """Activations of every layer, cached for the backward pass."""
    acts = [X]
    for i, (W, b) in enumerate(params):
        z = acts[-1] @ W + b
        acts.append(sigmoid(z) if i == len(params) - 1 else np.tanh(z))
    return acts


def loss_and_grads(params, X, y):
    acts = forward(params, X)
    p = np.clip(acts[-1][:, 0], 1e-9, 1 - 1e-9)
    loss = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

    delta = (p - y)[:, None] / len(y)  # ∂L/∂z at the output: sigmoid + BCE gives ŷ − y
    grads = []
    for i in reversed(range(len(params))):
        W, _ = params[i]
        grads.append((acts[i].T @ delta, delta.sum(axis=0)))  # ∂L/∂W = aᵀδ, ∂L/∂b = Σδ
        if i > 0:
            delta = (delta @ W.T) * (1 - acts[i] ** 2)  # send blame back through W and tanh′
    return loss, grads[::-1]


def gradient_check(params, X, y, h=1e-6):
    """Largest gap between analytic and numerical gradients (should be ~1e-9)."""
    _, grads = loss_and_grads(params, X, y)
    worst = 0.0
    for (W, _), (dW, _) in zip(params, grads):
        for idx in [(0, 0), (W.shape[0] - 1, W.shape[1] - 1)]:
            old = W[idx]
            W[idx] = old + h
            plus, _ = loss_and_grads(params, X, y)
            W[idx] = old - h
            minus, _ = loss_and_grads(params, X, y)
            W[idx] = old
            worst = max(worst, abs((plus - minus) / (2 * h) - dW[idx]))
    return worst


X, y = make_moons()
params = init([2, 16, 1])
print(f"gradient check: max error {gradient_check(params, X[:20], y[:20]):.1e}")

lr, batch_size = 0.5, 32
for epoch in range(300):
    order = rng.permutation(len(X))
    for start in range(0, len(X), batch_size):
        idx = order[start:start + batch_size]
        loss, grads = loss_and_grads(params, X[idx], y[idx])
        params = [(W - lr * dW, b - lr * db) for (W, b), (dW, db) in zip(params, grads)]

accuracy = np.mean((forward(params, X)[-1][:, 0] > 0.5) == y)
print(f"train accuracy {accuracy:.1%}")
assert accuracy > 0.95
