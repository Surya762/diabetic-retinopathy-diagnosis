"""
ml/evaluate.py
Model evaluation utilities: QWK, confusion matrix, per-class metrics.
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    confusion_matrix, classification_report, cohen_kappa_score
)

DR_LABELS = ["No DR", "Mild", "Moderate", "Severe", "Proliferative"]


def compute_qwk(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Quadratic Weighted Kappa — the standard DR competition metric.
    Penalises larger disagreements more heavily.
    """
    return cohen_kappa_score(y_true, y_pred, weights="quadratic")


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray,
                          save_path: str = None) -> None:
    """Render and optionally save a normalised confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues")
    plt.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(5), yticks=np.arange(5),
        xticklabels=DR_LABELS, yticklabels=DR_LABELS,
        xlabel="Predicted", ylabel="True",
        title="DR Classification — Normalised Confusion Matrix"
    )
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")

    for i in range(5):
        for j in range(5):
            ax.text(j, i, f"{cm_norm[i,j]:.2f}",
                    ha="center", va="center",
                    color="white" if cm_norm[i, j] > 0.5 else "black",
                    fontsize=9)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Confusion matrix saved: {save_path}")
    plt.show()


def print_classification_report(y_true: np.ndarray, y_pred: np.ndarray) -> None:
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=DR_LABELS))


def evaluate_model(model, val_ds) -> dict:
    """
    Full evaluation: accuracy, QWK, per-class metrics.

    Returns:
        dict with all evaluation metrics
    """
    y_pred_probs = model.predict(val_ds)
    y_pred = np.argmax(y_pred_probs, axis=1)
    y_true = np.concatenate([y for _, y in val_ds], axis=0)

    qwk = compute_qwk(y_true, y_pred)
    acc = float(np.mean(y_true == y_pred))

    print(f"Accuracy : {acc:.4f}")
    print(f"QWK      : {qwk:.4f}")
    print_classification_report(y_true, y_pred)
    plot_confusion_matrix(y_true, y_pred)

    return {"accuracy": acc, "qwk": qwk}
