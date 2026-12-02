"""k-nearest neighbours from scratch, with k chosen on a validation split."""

import numpy as np

rng = np.random.default_rng(0)
n = 400
X = rng.uniform(-1, 1, (n, 2))
y = (X[:, 0] * X[:, 1] > 0).astype(int)  # XOR quadrants
flip = rng.random(n) < 0.08  # label noise
y[flip] = 1 - y[flip]

train, val = np.arange(300), np.arange(300, 400)


def predict(X_train, y_train, X_query, k):
    # (q, n) squared distances via broadcasting, then a partial sort for the k smallest
    d2 = ((X_query[:, None, :] - X_train[None, :, :]) ** 2).sum(-1)
    nearest = np.argpartition(d2, k - 1, axis=1)[:, :k]
    votes = y_train[nearest].mean(axis=1)
    return (votes > 0.5).astype(int)


for k in [1, 3, 7, 15, 31, 101]:
    train_acc = np.mean(predict(X[train], y[train], X[train], k) == y[train])
    val_acc = np.mean(predict(X[train], y[train], X[val], k) == y[val])
    print(f"k={k:3d}  train {train_acc:.1%}  validation {val_acc:.1%}")

assert np.mean(predict(X[train], y[train], X[train], 1) == y[train]) == 1.0  # k=1 memorises
assert np.mean(predict(X[train], y[train], X[val], 15) == y[val]) > 0.85
