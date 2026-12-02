"""scikit-learn: gradient boosting with early stopping, plus the histogram version."""

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor
from sklearn.model_selection import train_test_split

rng = np.random.default_rng(0)
X = rng.uniform(-1, 1, (2000, 3))
y = np.sin(3 * X[:, 0]) + X[:, 1] * X[:, 2] + rng.normal(0, 0.1, 2000)
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)

gb = GradientBoostingRegressor(
    n_estimators=1000, learning_rate=0.05, max_depth=3, subsample=0.8,
    validation_fraction=0.2, n_iter_no_change=20, random_state=0,  # early stopping
).fit(X_train, y_train)
print(f"GradientBoosting stopped at {gb.n_estimators_} trees, test R^2 {gb.score(X_test, y_test):.3f}")

hist = HistGradientBoostingRegressor(learning_rate=0.1, max_iter=300, early_stopping=True, random_state=0).fit(X_train, y_train)
print(f"HistGradientBoosting (LightGBM-style bins): test R^2 {hist.score(X_test, y_test):.3f}")
assert gb.n_estimators_ < 1000 and gb.score(X_test, y_test) > 0.9
