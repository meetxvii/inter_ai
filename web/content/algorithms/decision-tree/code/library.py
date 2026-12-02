"""scikit-learn: a readable tree, and pruning chosen by cross-validation."""

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text

data = load_breast_cancer()
X_train, X_test, y_train, y_test = train_test_split(data.data, data.target, random_state=0)

full = DecisionTreeClassifier(random_state=0).fit(X_train, y_train)
print(f"fully grown: depth {full.get_depth()}, train {full.score(X_train, y_train):.1%}, test {full.score(X_test, y_test):.1%}")

# Cost-complexity pruning: try each alpha on the pruning path, keep the best by CV.
alphas = full.cost_complexity_pruning_path(X_train, y_train).ccp_alphas[::3]
scores = [cross_val_score(DecisionTreeClassifier(ccp_alpha=a, random_state=0), X_train, y_train, cv=5).mean() for a in alphas]
pruned = DecisionTreeClassifier(ccp_alpha=alphas[int(np.argmax(scores))], random_state=0).fit(X_train, y_train)
print(f"pruned:      depth {pruned.get_depth()}, test {pruned.score(X_test, y_test):.1%}")
print(export_text(pruned, feature_names=list(data.feature_names), max_depth=2))
assert pruned.get_depth() < full.get_depth()
