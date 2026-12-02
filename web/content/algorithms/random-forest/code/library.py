"""scikit-learn: random forest with out-of-bag scoring and permutation importance."""

from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

data = load_breast_cancer()
X_train, X_test, y_train, y_test = train_test_split(data.data, data.target, random_state=0)

tree = DecisionTreeClassifier(random_state=0).fit(X_train, y_train)
forest = RandomForestClassifier(n_estimators=100, max_features="sqrt", oob_score=True, n_jobs=-1, random_state=0).fit(X_train, y_train)

print(f"single tree test {tree.score(X_test, y_test):.1%}")
print(f"forest test {forest.score(X_test, y_test):.1%}, out-of-bag estimate {forest.oob_score_:.1%}")
imp = permutation_importance(forest, X_test, y_test, n_repeats=3, random_state=0)
top = imp.importances_mean.argsort()[::-1][:3]
print("top features (permutation):", [data.feature_names[i] for i in top])
assert forest.score(X_test, y_test) >= tree.score(X_test, y_test)
