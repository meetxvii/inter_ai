"""scikit-learn: standardise, then keep enough components for 95% of the variance."""

from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_digits(return_X_y=True)  # 64 pixel features
pca = make_pipeline(StandardScaler(), PCA(n_components=0.95)).fit(X)
n = pca.named_steps["pca"].n_components_
print(f"64 features → {n} components keep 95% of the variance")

full = cross_val_score(make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)), X, y, cv=3).mean()
reduced = cross_val_score(make_pipeline(StandardScaler(), PCA(n_components=0.95), LogisticRegression(max_iter=2000)), X, y, cv=3).mean()
print(f"logistic regression accuracy: all features {full:.1%}, PCA features {reduced:.1%}")
assert n < 64 and reduced > 0.9
