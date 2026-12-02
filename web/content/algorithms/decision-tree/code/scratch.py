"""A CART decision tree from scratch (Gini impurity, binary splits)."""

import numpy as np

rng = np.random.default_rng(0)
X = rng.uniform(-1, 1, (400, 2))
y = ((X[:, 0] ** 2 + X[:, 1] ** 2) < 0.5).astype(int)  # a disc


def gini(y):
    p = y.mean() if len(y) else 0
    return 2 * p * (1 - p)


def best_split(X, y, min_leaf):
    best = None
    for f in range(X.shape[1]):
        order = np.argsort(X[:, f])
        xs, ys = X[order, f], y[order]
        for i in range(min_leaf, len(y) - min_leaf + 1):
            if xs[i - 1] == xs[i]:
                continue
            impurity = (i * gini(ys[:i]) + (len(y) - i) * gini(ys[i:])) / len(y)
            if best is None or impurity < best[0]:
                best = (impurity, f, (xs[i - 1] + xs[i]) / 2)
    return best


def build(X, y, depth=0, max_depth=6, min_leaf=3):
    split = best_split(X, y, min_leaf) if depth < max_depth and gini(y) > 0 else None
    if split is None or split[0] >= gini(y):
        return {"leaf": round(float(y.mean()), 3), "n": len(y)}
    _, f, t = split
    left = X[:, f] <= t
    return {"feature": f, "threshold": round(float(t), 3),
            "left": build(X[left], y[left], depth + 1, max_depth, min_leaf),
            "right": build(X[~left], y[~left], depth + 1, max_depth, min_leaf)}


def predict(node, x):
    while "leaf" not in node:
        node = node["left"] if x[node["feature"]] <= node["threshold"] else node["right"]
    return int(node["leaf"] >= 0.5)


tree = build(X[:300], y[:300])
print("root:", {k: tree[k] for k in ("feature", "threshold")})
accuracy = np.mean([predict(tree, x) == t for x, t in zip(X[300:], y[300:])])
print(f"test accuracy {accuracy:.1%}")
assert accuracy > 0.88
