import numpy as np
from data_utils import load_data

X, y = load_data("data/merged01.csv")

print("NaN:", np.isnan(X).sum())
print("inf:", np.isinf(X).sum())
print("valoare max:", X.max())
print("valoare min:", X.min())

# în ce coloane apar valori neobișnuite
bad_cols = np.where(~np.isfinite(X).all(axis=0))[0]
print("coloane cu valori non-finite:", bad_cols)