from __future__ import annotations

from pathlib import Path

import numpy as np
import tensorflow as tf

from src.config import CLASS_NAMES, SETTINGS
from src.visualize import save_prediction_plot


def preprocess_single_image(image_path: Path) -> tuple[np.ndarray, np.ndarray]:
    image = tf.keras.utils.load_img(image_path, target_size=SETTINGS.image_size)
    image_array = tf.keras.utils.img_to_array(image)
    batched_image = np.expand_dims(image_array, axis=0)
    return image_array, batched_image


def predict_single_image(
    image_path: Path, model_path: Path
) -> tuple[str, float, Path]:
    model = tf.keras.models.load_model(model_path)
    image_array, batched_image = preprocess_single_image(image_path)
    probability = float(model.predict(batched_image, verbose=0)[0][0])

    predicted_index = 1 if probability >= 0.5 else 0
    label = CLASS_NAMES[predicted_index]
    confidence = probability if predicted_index == 1 else 1 - probability
    output_path = save_prediction_plot(image_array, label, confidence)
    return label, confidence, output_path
