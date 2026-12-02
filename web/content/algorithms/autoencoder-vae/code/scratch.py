"""A linear autoencoder recovers the PCA subspace (NumPy, gradient descent)."""

import numpy as np

rng = np.random.default_rng(0)
X = rng.normal(0, 1, (500, 5)) @ rng.normal(0, 1, (5, 5)) * [3, 2, 0.3, 0.2, 0.1]
X -= X.mean(0)
k, lr = 2, 0.005
E = rng.normal(0, 0.1, (5, k))  # encoder
D = rng.normal(0, 0.1, (k, 5))  # decoder
for step in range(3000):
    Z = X @ E
    R = Z @ D - X  # reconstruction error
    gD = Z.T @ R / len(X)
    gE = X.T @ (R @ D.T) / len(X)
    D -= lr * gD
    E -= lr * gE

ae_err = np.mean((X @ E @ D - X) ** 2)
U, S, Vt = np.linalg.svd(X, full_matrices=False)
pca_err = np.mean((X @ Vt[:k].T @ Vt[:k] - X) ** 2)
print(f"reconstruction MSE: linear autoencoder {ae_err:.4f}, PCA {pca_err:.4f}")
assert abs(ae_err - pca_err) / pca_err < 0.05
