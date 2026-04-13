from __future__ import annotations

from pathlib import Path

import pandas as pd
import tensorflow as tf

from src.config import SETTINGS
from src.data_loader import count_images_by_split, load_datasets
from src.model import build_model
from src.utils import ensure_directories, save_json
from src.visualize import plot_training_curves


def train_pipeline(data_dir: Path) -> Path:
    ensure_directories()
    train_ds, val_ds, _ = load_datasets(data_dir)
    model = build_model()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=3, restore_best_weights=True
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=SETTINGS.model_path,
            monitor="val_accuracy",
            save_best_only=True,
        ),
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=SETTINGS.epochs,
        callbacks=callbacks,
        verbose=1,
    )

    pd.DataFrame(history.history).to_csv(SETTINGS.history_path, index=False)
    plot_training_curves(history)
    save_json(
        Path("outputs/reports/dataset_summary.json"),
        count_images_by_split(data_dir),
    )
    print(f"Model saved to: {SETTINGS.model_path}")
    print(f"Training history saved to: {SETTINGS.history_path}")
    return SETTINGS.model_path
