import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)


def macro_scores(y_true, y_pred, name="Model"):
    acc  = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="macro", zero_division=0)
    rec  = recall_score(y_true, y_pred, average="macro", zero_division=0)
    f1   = f1_score(y_true, y_pred, average="macro", zero_division=0)
    print(f"{name} — Accuracy: {acc:.3f}, Precision: {prec:.3f}, Recall: {rec:.3f}, Macro F1: {f1:.3f}")
    return {"accuracy": acc, "macro_precision": prec, "macro_recall": rec, "macro_f1": f1}


def save_confusion_matrix(y_true, y_pred, class_names, out_path, title):
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    plt.figure(figsize=(10, 7))
    im = plt.imshow(cm, interpolation="nearest", aspect="auto")
    plt.title(title)
    plt.colorbar(im)
    ticks = np.arange(len(class_names))
    plt.xticks(ticks, class_names, rotation=45, ha="right")
    plt.yticks(ticks, class_names)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def print_report(y_true, y_pred, class_names, header):
    print(header)
    print(classification_report(y_true, y_pred, target_names=class_names, zero_division=0))
