"""scikit-learn: a curved boundary from a linear model via polynomial features."""

from sklearn.datasets import make_circles
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

X, y = make_circles(n_samples=400, noise=0.08, factor=0.4, random_state=0)
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)

linear = LogisticRegression().fit(X_train, y_train)
curved = make_pipeline(PolynomialFeatures(degree=2), StandardScaler(), LogisticRegression(C=1.0)).fit(X_train, y_train)

print(f"raw features:       test accuracy {linear.score(X_test, y_test):.1%}")
print(f"quadratic features: test accuracy {curved.score(X_test, y_test):.1%}")
print("probabilities for the first 3 test points:", curved.predict_proba(X_test[:3])[:, 1].round(3))
assert curved.score(X_test, y_test) > 0.95 > linear.score(X_test, y_test)
