"""scikit-learn: k-means with several restarts, and the silhouette score to choose k."""

from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

X, y_true = make_blobs(n_samples=600, centers=4, cluster_std=0.8, random_state=0)
X = StandardScaler().fit_transform(X)  # k-means uses Euclidean distance: scale first

scores = {k: silhouette_score(X, KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(X)) for k in range(2, 8)}
best_k = max(scores, key=scores.get)
print("silhouette by k:", {k: round(v, 3) for k, v in scores.items()})

model = KMeans(n_clusters=best_k, init="k-means++", n_init=10, random_state=0).fit(X)
print(f"best k = {best_k}, inertia {model.inertia_:.1f}, agreement with true groups (ARI) {adjusted_rand_score(y_true, model.labels_):.3f}")
assert best_k == 4
