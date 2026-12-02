"""L2 regularisation from scratch: ridge-penalised polynomial regression."""

import numpy as np

rng = np.random.default_rng(0)
x = np.sort(rng.uniform(-1, 1, 20))
y = np.sin(3 * x) + rng.normal(0, 0.2, 20)
x_test = np.linspace(-1, 1, 200)
y_test = np.sin(3 * x_test)


def features(x, degree=12):
    return np.vander(x, degree + 1, increasing=True)


def fit(lam):
    X = features(x)
    return np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ y)  # ridge: (XᵀX + λI)⁻¹Xᵀy


for lam in [0.0, 1e-4, 1e-2, 1.0]:
    w = fit(lam)
    test_mse = np.mean((features(x_test) @ w - y_test) ** 2)
    print(f"λ={lam:<7} weight norm {np.linalg.norm(w):9.2f}   test MSE {test_mse:.4f}")

assert np.mean((features(x_test) @ fit(1e-2) - y_test) ** 2) < np.mean((features(x_test) @ fit(0.0) - y_test) ** 2)
