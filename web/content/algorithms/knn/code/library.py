"""scikit-learn: scale features, then pick k and weighting by cross-validation."""

from sklearn.datasets import make_moons
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = make_moons(n_samples=500, noise=0.3, random_state=0)
X[:, 1] *= 1000  # a feature on a wildly different scale
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)

unscaled = KNeighborsClassifier(n_neighbors=15).fit(X_train, y_train)
search = GridSearchCV(
    make_pipeline(StandardScaler(), KNeighborsClassifier()),
    {"kneighborsclassifier__n_neighbors": [1, 5, 15, 31], "kneighborsclassifier__weights": ["uniform", "distance"]},
    cv=5,
).fit(X_train, y_train)

print(f"without scaling: {unscaled.score(X_test, y_test):.1%}")
print(f"scaled + tuned:  {search.score(X_test, y_test):.1%}  best {search.best_params_}")
assert search.score(X_test, y_test) > unscaled.score(X_test, y_test)
