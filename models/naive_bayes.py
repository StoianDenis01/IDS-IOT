import numpy as np
import pandas as pd

class GaussianNB:
    def fit(self,X,y):
        self.classes = np.unique(y)
        self.prior = []
        self.mean = []
        self.var = []
        for c in self.classes:
            X_c = X[y==c]
            self.prior.append(X_c.shape[0]/X.shape[0])
            self.mean.append(np.mean(X_c,axis=0))
            self.var.append(np.var(X_c,axis=0) + 1e-9)
            pass
        self.prior = np.array(self.prior)
        self.mean = np.array(self.mean)
        self.var = np.array(self.var)
        return self

    def predict(self,X):
        scores = []
        for i in range(len(self.classes)):
            log_prior = np.log(self.prior[i])
            log_likelihood = -0.5 * np.sum(np.log(2 * np.pi * self.var[i])) - 0.5 * np.sum(((X - self.mean[i]) ** 2) / self.var[i], axis=1)
            scores.append(log_prior + log_likelihood)
        scores = np.array(scores)
        return self.classes[np.argmax(scores, axis=0)]


if __name__ == "__main__":
    X = np.array([[1.0, 10.0], [2.0, 12.0], [8.0, 50.0], [9.0, 52.0]])
    y = np.array([0, 0, 1, 1])
    model = GaussianNB().fit(X, y)
    print(model.prior)   # așteptat: [0.5 0.5]
    print(model.mean)    # așteptat: [[ 1.5 11. ] [ 8.5 51. ]]