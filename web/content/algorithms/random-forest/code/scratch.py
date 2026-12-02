"""A random forest from scratch: bootstrap samples + random feature per split + vote."""

import numpy as np

rng = np.random.default_rng(0)
n = 400
X = rng.uniform(-1, 1, (n, 2))
y = (np.sin(3 * X[:, 0]) > X[:, 1]).astype(int)
noise = rng.random(n) < 0.12
y[noise] = 1 - y[noise]
X_train, y_train, X_test, y_test = X[:300], y[:300], X[300:], y[300:]


def gini(t):
    p = t.mean()
    return 2 * p * (1 - p)


def build(X, y, depth, max_depth=8, min_leaf=2):
    if depth == max_depth or len(y) < 2 * min_leaf or gini(y) == 0:
        return float(y.mean())
    f = rng.integers(X.shape[1])  # random feature for this split
    best = None
    for t in np.unique(X[:, f])[:-1]:
        left = X[:, f] <= t
        if left.sum() < min_leaf or (~left).sum() < min_leaf:
            continue
        score = left.mean() * gini(y[left]) + (~left).mean() * gini(y[~left])
        if best is None or score < best[0]:
            best = (score, t)
    if best is None:
        return float(y.mean())
    left = X[:, f] <= best[1]
    return (f, best[1], build(X[left], y[left], depth + 1), build(X[~left], y[~left], depth + 1))


def predict(node, x):
    while isinstance(node, tuple):
        f, t, left, right = node
        node = left if x[f] <= t else right
    return node


forest = []
for _ in range(50):
    idx = rng.integers(0, len(y_train), len(y_train))  # bootstrap: sample rows with replacement
    forest.append(build(X_train[idx], y_train[idx], 0))

single = np.mean([(predict(forest[0], x) >= 0.5) == t for x, t in zip(X_test, y_test)])
votes = np.array([[predict(tree, x) for tree in forest] for x in X_test]).mean(1)
ensemble = np.mean((votes >= 0.5) == y_test)
print(f"one tree: {single:.1%}   forest of {len(forest)}: {ensemble:.1%}")
assert ensemble > single
