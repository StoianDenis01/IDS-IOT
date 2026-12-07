import numpy as np


def euclidean_distances(x, X_train):
    dif = X_train - x
    return np.sqrt(np.sum(dif ** 2, axis=1))

def nearest_neighbors(x, X_train, k=1):
    distances = euclidean_distances(x, X_train)
    return np.argpartition(distances, k)[:k]

def batch_nearest_neighbors(X_batch, X_train, k):
    dist_sq = (np.sum(X_batch**2, axis=1).reshape(-1, 1)
               + np.sum(X_train**2, axis=1)
               - 2 * (X_batch @ X_train.T))
    return np.argpartition(dist_sq, k, axis=1)[:, :k]

def batch_majority_vote(y_train, neighbors):
    labels = y_train[neighbors]                 # (m, k)
    return np.array([np.bincount(row).argmax() for row in labels])

def majority_vote(y_train, neighbors):
    neighbor_labels = y_train[neighbors]
    return np.bincount(neighbor_labels).argmax()
class KNN:
    def __init__(self, k=1):
        self.k = k

    def fit(self, X, y):
        self.X_train = X
        self.y_train = y
        return self

    def predict(self, X, batch_size=100):
        predictions = []
        for start in range(0, X.shape[0], batch_size):
            X_batch = X[start:start + batch_size]
            neighbors = batch_nearest_neighbors(X_batch, self.X_train, self.k)
            preds = batch_majority_vote(self.y_train, neighbors)
            predictions.append(preds)
            if (start // batch_size) % 100 == 0:
                print(f"  {start}/{X.shape[0]}")
        return np.concatenate(predictions)
