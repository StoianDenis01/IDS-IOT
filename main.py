import os
import time
import numpy as np
from data_utils import load_data, stratified_split, standardize
from models.knn import KNN
from models.naive_bayes import GaussianNB
from metrics import accuracy, confusion_matrix, f1_macro

X, y = load_data("data/merged01.csv")
X_train, X_test, y_train, y_test = stratified_split(X, y)
X_train, X_test = standardize(X_train, X_test)

model = KNN(k=5).fit(X_train, y_train)
# model = GaussianNB().fit(X_train, y_train)

start_time = time.time()
y_pred = model.predict(X_test)
print("Prediction time:", time.time() - start_time, "seconds")

os.makedirs("results", exist_ok=True)
# np.save("results/naive_bayes_pred.npy", y_pred)
np.save("results/knn_pred.npy", y_pred)

print("Accuracy:", accuracy(y_test, y_pred))
print("F1 Macro:", f1_macro(y_test, y_pred, 2))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred, 2))