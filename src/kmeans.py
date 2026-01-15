import numpy as np

class KMeans:
    """
    K-Means clustering from scratch.

    Steps:
      1) init centroids
      2) assign points to nearest centroid
      3) update centroids as mean of assigned points
      4) repeat until convergence
    """

    def __init__(self, k=3, max_iters=100, tol=1e-4, seed=42):
        self.k = int(k)
        self.max_iters = int(max_iters)
        self.tol = float(tol)
        self.seed = int(seed)
        self.centroids = None

    def _init_centroids(self, X):
        rng = np.random.default_rng(self.seed)
        n = X.shape[0]
        idx = rng.choice(n, size=self.k, replace=False)
        return X[idx].copy()

    def _assign(self, X, centroids):
        # squared euclidean distance to each centroid
        # distances shape: (n, k)
        distances = ((X[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
        return np.argmin(distances, axis=1)  # (n,)

    def _update(self, X, labels):
        centroids = np.zeros((self.k, X.shape[1]), dtype=float)
        for j in range(self.k):
            mask = (labels == j)
            if np.any(mask):
                centroids[j] = X[mask].mean(axis=0)
            else:
                # if a cluster got no points, keep it random from data
                centroids[j] = X[np.random.randint(0, X.shape[0])]
        return centroids

    def _inertia(self, X, labels, centroids):
        # Sum of squared distances to assigned centroid
        return float(((X - centroids[labels]) ** 2).sum())

    def fit(self, X):
        X = np.asarray(X, dtype=float)

        centroids = self._init_centroids(X)

        for _ in range(self.max_iters):
            labels = self._assign(X, centroids)
            new_centroids = self._update(X, labels)

            shift = np.linalg.norm(new_centroids - centroids)
            centroids = new_centroids

            if shift < self.tol:
                break

        self.centroids = centroids
        self.labels_ = self._assign(X, self.centroids)
        self.inertia_ = self._inertia(X, self.labels_, self.centroids)
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        if self.centroids is None:
            raise ValueError("Model is not fitted yet. Call fit(X) first.")
        return self._assign(X, self.centroids)
