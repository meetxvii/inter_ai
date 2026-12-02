"""k-means from scratch, with k-means++ initialisation."""

import numpy as np

rng = np.random.default_rng(0)
centres_true = np.array([[-2, 1], [2, 2], [0, -2], [3, -1]])
X = np.concatenate([rng.normal(c, 0.5, (100, 2)) for c in centres_true])


def kmeans_pp(X, k):
    centres = [X[rng.integers(len(X))]]
    for _ in range(k - 1):
        d2 = np.min(((X[:, None] - np.array(centres)[None]) ** 2).sum(-1), axis=1)
        centres.append(X[rng.choice(len(X), p=d2 / d2.sum())])  # far points are likelier
    return np.array(centres)


def kmeans(X, k, iters=100):
    centres = kmeans_pp(X, k)
    for _ in range(iters):
        labels = ((X[:, None] - centres[None]) ** 2).sum(-1).argmin(1)  # assign
        new = np.array([X[labels == j].mean(0) if np.any(labels == j) else centres[j] for j in range(k)])  # update
        if np.allclose(new, centres):
            break
        centres = new
    inertia = ((X - centres[labels]) ** 2).sum()
    return centres, labels, inertia


for k in range(1, 7):
    print(f"k={k}: inertia {kmeans(X, k)[2]:8.1f}")  # look for the elbow at k=4

centres, labels, _ = kmeans(X, 4)
print("found centres:\n", centres[np.argsort(centres[:, 0])].round(2))
assert len(np.unique(labels)) == 4
