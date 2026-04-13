from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    image_size: tuple[int, int] = (224, 224)
    batch_size: int = 16
    epochs: int = 8
    learning_rate: float = 1e-4
    seed: int = 42
    model_path: Path = Path("models/pneumonia_mobilenet.keras")
    history_path: Path = Path("outputs/reports/training_history.csv")
    report_path: Path = Path("outputs/reports/classification_report.txt")
    confusion_matrix_path: Path = Path("outputs/plots/confusion_matrix.png")
    training_plot_path: Path = Path("outputs/plots/training_curves.png")
    prediction_plot_path: Path = Path("outputs/plots/prediction_result.png")
    preview_plot_path: Path = Path("outputs/plots/dataset_preview.png")


SETTINGS = Settings()
CLASS_NAMES = ["NORMAL", "PNEUMONIA"]

