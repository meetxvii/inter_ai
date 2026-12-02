"""scikit-learn: an RBF SVM with C and gamma tuned together, after scaling."""

from sklearn.datasets import make_circles
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

X, y = make_circles(n_samples=400, noise=0.1, factor=0.45, random_state=0)
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)

linear = make_pipeline(StandardScaler(), LinearSVC()).fit(X_train, y_train)
search = GridSearchCV(
    make_pipeline(StandardScaler(), SVC(kernel="rbf")),
    {"svc__C": [0.1, 1, 10, 100], "svc__gamma": [0.1, 1, 10]},
    cv=5,
).fit(X_train, y_train)
best = search.best_estimator_

print(f"linear SVM test accuracy: {linear.score(X_test, y_test):.1%}")
print(f"RBF SVM test accuracy:    {best.score(X_test, y_test):.1%}  with {search.best_params_}")
print("support vectors per class:", best.named_steps["svc"].n_support_)
assert best.score(X_test, y_test) > 0.9 > linear.score(X_test, y_test)
