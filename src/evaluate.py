from __future__ import annotations

from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

from src.config import CLASS_NAMES, SETTINGS
from src.data_loader import load_datasets
from src.visualize import plot_confusion_matrix


def evaluate_model(data_dir: Path, model_path: Path) -> dict[str, float]:
    _, _, test_ds = load_datasets(data_dir)
    model = tf.keras.models.load_model(model_path)

    probabilities = model.predict(test_ds).ravel()
    predictions = (probabilities >= 0.5).astype(int)
    actual = np.concatenate([labels.numpy().astype(int).ravel() for _, labels in test_ds])

    report_text = classification_report(actual, predictions, target_names=CLASS_NAMES)
    SETTINGS.report_path.parent.mkdir(parents=True, exist_ok=True)
    SETTINGS.report_path.write_text(report_text, encoding="utf-8")

    matrix = confusion_matrix(actual, predictions)
    plot_confusion_matrix(matrix)

    loss, accuracy, precision, recall, auc = model.evaluate(test_ds, verbose=0)
    metrics = {
        "loss": float(loss),
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "auc": float(auc),
    }

    print("Evaluation Metrics")
    for key, value in metrics.items():
        print(f"{key}: {value:.4f}")
    print(f"Classification report saved to: {SETTINGS.report_path}")
    print(f"Confusion matrix saved to: {SETTINGS.confusion_matrix_path}")
    return metrics

