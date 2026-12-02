"""scikit-learn's Perceptron: fine on separable data, stuck on XOR."""

import numpy as np
from sklearn.datasets import make_blobs
from sklearn.linear_model import Perceptron

X, y = make_blobs(n_samples=200, centers=2, cluster_std=1.0, random_state=0)
print(f"blobs accuracy: {Perceptron(random_state=0).fit(X, y).score(X, y):.1%}")

X_xor = np.array([[0, 0], [0, 1], [1, 0], [1, 1]] * 25)
y_xor = np.array([0, 1, 1, 0] * 25)
xor_acc = Perceptron(max_iter=1000, random_state=0).fit(X_xor, y_xor).score(X_xor, y_xor)
print(f"XOR accuracy: {xor_acc:.0%} (a single line can't separate it)")
assert xor_acc <= 0.75
