"""PCA from scratch via SVD of the centred data."""

import numpy as np

rng = np.random.default_rng(0)
latent = rng.normal(0, 1, (500, 2))
mixing = np.array([[3.0, 1.0, 0.5, 0.0, 0.2], [0.0, 0.5, 1.0, 2.0, 0.1]])
X = latent @ mixing + rng.normal(0, 0.1, (500, 5))  # 5 features, really 2-D

mean = X.mean(0)
Xc = X - mean
U, S, Vt = np.linalg.svd(Xc, full_matrices=False)  # rows of Vt are the principal components
variance = S**2 / (len(X) - 1)
ratio = variance / variance.sum()
print("explained variance ratio:", ratio.round(4))

k = 2
Z = Xc @ Vt[:k].T  # project onto the top-k components
X_hat = mean + Z @ Vt[:k]  # reconstruct
error = np.mean(np.sum((X - X_hat) ** 2, axis=1))
print(f"kept {k} of 5 dimensions: {ratio[:k].sum():.2%} of variance, reconstruction MSE {error:.4f}")

cov_eigvals = np.sort(np.linalg.eigvalsh(np.cov(X.T)))[::-1]
assert np.allclose(cov_eigvals, variance)  # eigenvalues of the covariance = s²/(n−1)
assert ratio[:k].sum() > 0.99
