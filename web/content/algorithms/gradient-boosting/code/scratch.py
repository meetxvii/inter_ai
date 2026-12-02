"""Gradient boosting from scratch: regression stumps fitted to residuals."""

import numpy as np

rng = np.random.default_rng(0)
x = np.sort(rng.uniform(-1, 1, 300))
y = np.sin(3 * x) + rng.normal(0, 0.15, 300)
train, test = rng.permutation(300)[:200], rng.permutation(300)[200:]


def fit_stump(x, r):
    """Best single split for squared error: (threshold, left value, right value)."""
    order = np.argsort(x)
    xs, rs = x[order], r[order]
    csum = np.cumsum(rs)
    best = (np.inf, None)
    for i in range(1, len(xs)):
        left, right = csum[i - 1] / i, (csum[-1] - csum[i - 1]) / (len(xs) - i)
        sse = -(i * left**2 + (len(xs) - i) * right**2)  # SSE up to a constant
        if sse < best[0] and xs[i] > xs[i - 1]:
            best = (sse, ((xs[i - 1] + xs[i]) / 2, left, right))
    return best[1]


def stump_predict(stump, x):
    t, left, right = stump
    return np.where(x <= t, left, right)


lr, stumps = 0.1, []
F0 = y[train].mean()
F_train = np.full(len(train), F0)
for m in range(300):
    residual = y[train] - F_train  # negative gradient of squared error
    stump = fit_stump(x[train], residual)
    stumps.append(stump)
    F_train += lr * stump_predict(stump, x[train])

F_test = F0 + lr * sum(stump_predict(s, x[test]) for s in stumps)
mse = np.mean((F_test - y[test]) ** 2)
print(f"{len(stumps)} stumps, test MSE {mse:.4f} (noise floor ≈ {0.15**2:.4f})")
assert mse < 0.04
