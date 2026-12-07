import numpy as np
import pandas as pd

def stratified_split(X, y, test_size=0.2, seed=42):
    rng = np.random.default_rng(seed)
    train_idx = []
    test_idx = []

    for c in np.unique(y):
        idx = np.where(y == c)[0]
        idx = rng.permutation(idx)
        n_test = max(1, int(len(idx) * test_size))
        test_idx.append(idx[:n_test])
        train_idx.append(idx[n_test:])

    train_idx = rng.permutation(np.concatenate(train_idx))
    test_idx = rng.permutation(np.concatenate(test_idx))

    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]

def standardize(X_train, X_test):
    mean = np.mean(X_train, axis=0)
    std = np.std(X_train, axis=0)
    std[std == 0] = 1

    X_train_standardized = (X_train - mean) / std
    X_test_standardized = (X_test - mean) / std
    return X_train_standardized, X_test_standardized

def load_data(path):
    df = pd.read_csv(path)
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    y = (df["Label"] != "BENIGN").astype(int).values
    X = df.drop(columns=["Label"]).values.astype(float)
    return X, y