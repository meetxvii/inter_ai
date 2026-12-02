"""scikit-learn: ordinary least squares, ridge, and Huber on data with outliers."""

import numpy as np
from sklearn.linear_model import HuberRegressor, LinearRegression, Ridge
from sklearn.model_selection import train_test_split

rng = np.random.default_rng(0)
X = rng.uniform(-1, 1, (300, 1))
y = 0.8 * X[:, 0] + 0.2 + rng.normal(0, 0.1, 300)
y[:15] -= 3.0  # a few gross outliers

X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)

for model in [LinearRegression(), Ridge(alpha=1.0), HuberRegressor(epsilon=1.35)]:
    model.fit(X_train, y_train)
    print(f"{type(model).__name__:17s} slope={model.coef_[0]:.3f}  R^2(test)={model.score(X_test, y_test):.3f}")

huber = HuberRegressor().fit(X_train, y_train)
assert abs(huber.coef_[0] - 0.8) < 0.1  # robust loss recovers the true slope
