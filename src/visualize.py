from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf

from src.config import CLASS_NAMES, SETTINGS


def plot_training_curves(history, output_path: Path = SETTINGS.training_plot_path) -> Path:
    history_dict = history.history
    epochs = range(1, len(history_dict["loss"]) + 1)

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(epochs, history_dict["loss"], label="Train Loss")
    plt.plot(epochs, history_dict["val_loss"], label="Val Loss")
    plt.title("Loss Curve")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(epochs, history_dict["accuracy"], label="Train Accuracy")
    plt.plot(epochs, history_dict["val_accuracy"], label="Val Accuracy")
    plt.title("Accuracy Curve")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    return output_path


def plot_confusion_matrix(
    matrix: np.ndarray, output_path: Path = SETTINGS.confusion_matrix_path
) -> Path:
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
    )
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    return output_path


def save_prediction_plot(
    image_array: np.ndarray,
    predicted_label: str,
    confidence: float,
    output_path: Path = SETTINGS.prediction_plot_path,
) -> Path:
    plt.figure(figsize=(5, 5))
    plt.imshow(image_array.astype("uint8"))
    plt.axis("off")
    plt.title(f"Prediction: {predicted_label}\nConfidence: {confidence:.2%}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    return output_path


def save_dataset_preview(
    data_dir: Path, output_path: Path = SETTINGS.preview_plot_path
) -> Path:
    train_dir = data_dir / "train"
    dataset = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        labels="inferred",
        label_mode="binary",
        class_names=CLASS_NAMES,
        image_size=SETTINGS.image_size,
        batch_size=9,
        shuffle=True,
        seed=SETTINGS.seed,
    )

    images, labels = next(iter(dataset))
    plt.figure(figsize=(9, 9))
    for index in range(9):
        plt.subplot(3, 3, index + 1)
        plt.imshow(images[index].numpy().astype("uint8"))
        class_name = CLASS_NAMES[int(labels[index].numpy()[0])]
        plt.title(class_name)
        plt.axis("off")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    return output_path

