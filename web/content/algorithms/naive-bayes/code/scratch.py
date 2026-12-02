"""Gaussian Naive Bayes from scratch, computed in log space."""

import numpy as np

rng = np.random.default_rng(0)
X = np.r_[rng.normal([0, 0], [1.0, 0.5], (150, 2)), rng.normal([2, 1.5], [0.6, 1.0], (150, 2))]
y = np.r_[np.zeros(150, int), np.ones(150, int)]
order = rng.permutation(300)
X, y = X[order], y[order]
X_train, y_train, X_test, y_test = X[:200], y[:200], X[200:], y[200:]

# "Training" is counting: a prior, a mean and a variance per class and feature.
classes = np.unique(y_train)
prior = np.array([np.mean(y_train == c) for c in classes])
mean = np.array([X_train[y_train == c].mean(0) for c in classes])
var = np.array([X_train[y_train == c].var(0) for c in classes]) + 1e-9


def log_posterior(X):
    # log P(c) + Σ_j log N(x_j; μ_cj, σ²_cj), for every sample and class
    ll = -0.5 * (np.log(2 * np.pi * var)[None] + (X[:, None, :] - mean[None]) ** 2 / var[None]).sum(-1)
    return np.log(prior)[None] + ll


scores = log_posterior(X_test)
probs = np.exp(scores - scores.max(1, keepdims=True))
probs /= probs.sum(1, keepdims=True)
accuracy = np.mean(scores.argmax(1) == y_test)
print("means per class:\n", mean.round(2))
print(f"test accuracy {accuracy:.1%}; P(class 1) for 3 points: {probs[:3, 1].round(3)}")
assert accuracy > 0.85
