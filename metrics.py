import numpy as np


def accuracy(y_true, y_pred):
    correct = np.sum(y_true == y_pred)
    total = len(y_true)
    return correct / total if total > 0 else 0

def confusion_matrix(y_true, y_pred, n_classes):
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm

def precision_recall_f1(cm):
    precisions = []
    recalls = []
    f1_scores = []

    for i in range(cm.shape[0]):
        TP = cm[i, i]
        FP = np.sum(cm[:, i]) - TP
        FN = np.sum(cm[i, :]) - TP

        precision = TP / (TP + FP) if (TP + FP) > 0 else 0
        recall = TP / (TP + FN) if (TP + FN) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

        precisions.append(precision)
        recalls.append(recall)
        f1_scores.append(f1)

    return np.array(precisions), np.array(recalls), np.array(f1_scores)

def f1_macro(y_true, y_pred, n_classes):
    cm = confusion_matrix(y_true, y_pred, n_classes)
    _, _, f1_scores = precision_recall_f1(cm)
    return np.mean(f1_scores)


if __name__ == "__main__":
    y_true = np.array([0, 0, 1, 1, 1])
    y_pred = np.array([0, 1, 1, 1, 0])
    cm = confusion_matrix(y_true, y_pred, 2)
    p, r, f = precision_recall_f1(cm)
    print(p, r, f)