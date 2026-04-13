from __future__ import annotations

from pathlib import Path

import tensorflow as tf

from src.config import CLASS_NAMES, SETTINGS

AUTOTUNE = tf.data.AUTOTUNE


def _validate_dataset_dirs(data_dir: Path) -> tuple[Path, Path, Path]:
    train_dir = data_dir / "train"
    val_dir = data_dir / "val"
    test_dir = data_dir / "test"

    missing = [path for path in [train_dir, test_dir] if not path.exists()]
    if missing:
        missing_text = ", ".join(str(path) for path in missing)
        raise FileNotFoundError(
            f"Missing dataset directories: {missing_text}. "
            "Expected folders like data/raw/chest_xray/train/NORMAL and "
            "data/raw/chest_xray/train/PNEUMONIA."
        )

    return train_dir, val_dir, test_dir


def _configure_dataset(dataset: tf.data.Dataset, training: bool) -> tf.data.Dataset:
    if training:
        dataset = dataset.shuffle(1000, seed=SETTINGS.seed)
    return dataset.prefetch(AUTOTUNE)


def load_datasets(
    data_dir: Path,
) -> tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset]:
    train_dir, val_dir, test_dir = _validate_dataset_dirs(data_dir)

    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        labels="inferred",
        label_mode="binary",
        class_names=CLASS_NAMES,
        image_size=SETTINGS.image_size,
        batch_size=SETTINGS.batch_size,
        seed=SETTINGS.seed,
    )

    if val_dir.exists():
        val_ds = tf.keras.utils.image_dataset_from_directory(
            val_dir,
            labels="inferred",
            label_mode="binary",
            class_names=CLASS_NAMES,
            image_size=SETTINGS.image_size,
            batch_size=SETTINGS.batch_size,
            seed=SETTINGS.seed,
        )
    else:
        total_batches = tf.data.experimental.cardinality(train_ds).numpy()
        val_batches = max(1, int(total_batches * 0.2))
        val_ds = train_ds.take(val_batches)
        train_ds = train_ds.skip(val_batches)

    test_ds = tf.keras.utils.image_dataset_from_directory(
        test_dir,
        labels="inferred",
        label_mode="binary",
        class_names=CLASS_NAMES,
        image_size=SETTINGS.image_size,
        batch_size=SETTINGS.batch_size,
        shuffle=False,
    )

    return (
        _configure_dataset(train_ds, training=True),
        _configure_dataset(val_ds, training=False),
        _configure_dataset(test_ds, training=False),
    )


def count_images_by_split(data_dir: Path) -> dict[str, dict[str, int]]:
    counts: dict[str, dict[str, int]] = {}
    for split in ["train", "val", "test"]:
        split_dir = data_dir / split
        if not split_dir.exists():
            continue
        counts[split] = {}
        for class_name in CLASS_NAMES:
            class_dir = split_dir / class_name
            counts[split][class_name] = len(list(class_dir.glob("*")))
    return counts
