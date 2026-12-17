"""Refactored training script converted from train.ipynb.

This script follows Google Python style: ordered imports, constants,
small functions with docstrings and type annotations, and a ``main``
entrypoint. It reproduces the notebook's two-stage training and TFLite
export pipeline.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Tuple, Iterable, Union

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from tqdm import tqdm

# Ensure project root is reachable when running the script directly.
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

import model_test  # noqa: E402
from lib import AU, polt_improved  # noqa: E402


# Constants
IMG_SIZE = (160, 160)
AUTOTUNE = tf.data.AUTOTUNE
MODEL_DIR = str(PROJECT_ROOT / "train")
CACHE_DIR = str(PROJECT_ROOT / "cache")
BATCH_SIZE = 16


def prepare_datasets(base_dir: str, augment: bool = False, img_size: Tuple[int, int] = IMG_SIZE, batch_size: int = BATCH_SIZE, cache_tag: str = "train") -> Tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset, list]:
    """Prepare train/validation datasets from a directory.

    Args:
        base_dir: Root directory that contains `train` and `val` subfolders.
        augment: Whether to apply augmentation to training pipeline.
        img_size: Tuple of (height, width).
        batch_size: Number of samples per batch.
        cache_tag: Prefix for the training cache file so different stages use
            independent caches.

    Returns:
        A tuple (train_dataset, validation_dataset, validation_raw, class_names).
        ``validation_raw`` is kept uncached for TFLite calibration.
    """

    train_dir = os.path.join(base_dir, "train")
    valid_dir = os.path.join(base_dir, "val")

    train_raw = tf.keras.preprocessing.image_dataset_from_directory(
        train_dir, batch_size=batch_size, image_size=img_size
    )
    validation_raw = tf.keras.preprocessing.image_dataset_from_directory(
        valid_dir, batch_size=batch_size, image_size=img_size
    )

    class_names = train_raw.class_names

    train_cache = os.path.join(CACHE_DIR, f"{cache_tag}_cache")
    val_cache = os.path.join(CACHE_DIR, "val_cache")
    os.makedirs(CACHE_DIR, exist_ok=True)

    preprocess_fn = AU.preprocess_image_aug if augment else AU.preprocess_image

    # Cache raw (decoded/resized) images *before* mapping the augmentation so
    # that random augmentation is re-applied on every epoch.
    train_ds = (
        train_raw.cache(train_cache)
        .map(preprocess_fn, num_parallel_calls=AUTOTUNE)
        .shuffle(1000, reshuffle_each_iteration=True)
        .prefetch(AUTOTUNE)
    )

    val_ds = (
        validation_raw.cache(val_cache)
        .map(AU.preprocess_image, num_parallel_calls=AUTOTUNE)
        .prefetch(AUTOTUNE)
    )

    return train_ds, val_ds, validation_raw, class_names


def build_model(num_classes: int, model_type: str = "MobileNetV2", alpha: float = 0.35, img_size: Tuple[int, int] = IMG_SIZE, dropout_rate: float = 0.8, weights: str = "imagenet") -> tf.keras.Model:
    """Build and return a MobileNetV1 or V2-based classifier."""

    img_shape = img_size + (3,)

    if model_type == "MobileNetV1":
        base_model = tf.keras.applications.MobileNet(
            input_shape=img_shape, include_top=False, pooling="avg", alpha=alpha, weights=weights
        )
    else:
        base_model = tf.keras.applications.MobileNetV2(
            input_shape=img_shape, include_top=False, pooling="avg", alpha=alpha, weights=weights
        )

    model = tf.keras.Sequential(
        [
            # ImageNet MobileNetV1/V2 weights expect inputs scaled to [-1, 1].
            tf.keras.layers.Rescaling(1.0 / 127.5, offset=-1),
            base_model,
            tf.keras.layers.Dropout(dropout_rate),
            tf.keras.layers.Dense(num_classes, activation="softmax"),
        ]
    )

    model.build((None, *img_size, 3))
    return model


def train_model(model: tf.keras.Model, train_ds: tf.data.Dataset, val_ds: tf.data.Dataset, epochs: int = 20) -> tf.keras.callbacks.History:
    """Compile and train the model, returning the history."""

    lr_schedule = tf.keras.optimizers.schedules.ExponentialDecay(
        initial_learning_rate=1.5e-5, decay_steps=len(train_ds), decay_rate=0.99, staircase=True
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr_schedule),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=False),
        metrics=["accuracy"],
    )

    early_stopping = tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)

    history = model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=[early_stopping])
    return history


def export_tflite(model: tf.keras.Model, validation_raw: tf.data.Dataset, class_names: list, model_folder_path: str) -> str:
    """Export the provided Keras model to a quantized TFLite file and save labels."""

    def representative_dataset():
        # Calibrate on up to 500 batches from the uncached validation pipeline.
        calibration = (
            validation_raw.map(AU.preprocess_image, num_parallel_calls=AUTOTUNE).take(500).cache().prefetch(AUTOTUNE)
        )
        for images, _ in tqdm(calibration, desc="Calibration"):
            yield [tf.cast(images, tf.float32)]

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative_dataset
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.uint8
    converter.inference_output_type = tf.uint8

    tflite_model = converter.convert()

    # Save TFLite model
    tflite_name = "model.tflite"
    out_path = os.path.join(model_folder_path, tflite_name)
    with open(out_path, "wb") as f:
        f.write(tflite_model)

    # Save labels.txt
    labels_path = os.path.join(model_folder_path, "labels.txt")
    with open(labels_path, "w", encoding="utf-8") as f:
        for name in class_names:
            f.write(f"{name}\n")

    return out_path


def evaluate_confusion_matrix(model: tf.keras.Model, val_ds: tf.data.Dataset, class_names: Iterable[str], save_path: Union[str, None] = None) -> None:
    """Compute and plot confusion matrix on validation dataset."""

    y_pred_probs = model.predict(val_ds)
    y_pred = np.argmax(y_pred_probs, axis=1)
    y_true = np.concatenate([labels.numpy() for _, labels in val_ds])

    from sklearn.metrics import confusion_matrix

    cm = confusion_matrix(y_true, y_pred)
    plt.figure() # 移除 figsize
    sns.heatmap(cm, annot=True, cmap="Blues", fmt="d", xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.title("Confusion Matrix")
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Confusion matrix saved to: {save_path}")
    plt.close()

    # plt.show() # 注释掉以防止在子线程中导致的界面卡死


def parse_args(argv=None):
    """Parse command-line options for the training pipeline."""
    parser = argparse.ArgumentParser(description="Train, export and evaluate a MobileNet image classifier.")
    parser.add_argument("--base-dir", default="../Datasets/smartcar26_dataset",
                        help="Dataset root containing train/ and val/ (and optionally test/).")
    parser.add_argument("--epochs1", type=int, default=30, help="Epochs for stage 1.")
    parser.add_argument("--epochs2", type=int, default=10, help="Epochs for stage 2.")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE, help="Batch size.")
    parser.add_argument("--img-size", type=int, default=IMG_SIZE[0], help="Square input image size.")
    return parser.parse_args(argv)


def main() -> None:
    """Main training pipeline reproducing the notebook workflow."""

    args = parse_args()
    base_dir = args.base_dir
    epochs1 = args.epochs1
    epochs2 = args.epochs2
    img_size = (args.img_size, args.img_size)
    batch_size = args.batch_size

    os.makedirs(MODEL_DIR, exist_ok=True)
    # Remove stale caches from previous runs so they can never be reused.
    shutil.rmtree(CACHE_DIR, ignore_errors=True)

    # Create folder named with train and timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    model_folder_path = os.path.join(MODEL_DIR, f"train_{timestamp}")
    os.makedirs(model_folder_path, exist_ok=True)

    # Stage 1: train without augmentation
    train_ds, val_ds, validation_raw, class_names = prepare_datasets(
        base_dir, augment=False, img_size=img_size, batch_size=batch_size, cache_tag="stage1"
    )
    model = build_model(len(class_names), img_size=img_size)
    history1 = train_model(model, train_ds, val_ds, epochs=epochs1)

    stage1_path = os.path.join(model_folder_path, "stage1_model.h5")
    model.save(stage1_path)
    print(f"Stage 1 model saved to: {stage1_path}")

    # Stage 2: fine-tune with augmentation (independent cache file)
    train_ds2, _, _, _ = prepare_datasets(
        base_dir, augment=True, img_size=img_size, batch_size=batch_size, cache_tag="stage2"
    )
    history2 = train_model(model, train_ds2, val_ds, epochs=epochs2)

    stage2_path = os.path.join(model_folder_path, "stage2_model.h5")
    model.save(stage2_path)
    print(f"Stage 2 model saved to: {stage2_path}")

    # Export and evaluation
    tflite_path = export_tflite(model, validation_raw, class_names, model_folder_path)
    print(f"TFLite model saved to: {tflite_path}")

    cm_save_path = os.path.join(model_folder_path, "confusion_matrix.png")
    evaluate_confusion_matrix(model, val_ds, class_names, save_path=cm_save_path)

    # Combined curves
    polt_improved.plot_combined_curves_improved([history1, history2], save_dir=model_folder_path)

    # Test the model using model_test
    test_dir = os.path.join(base_dir, 'test')
    if os.path.exists(test_dir):
        print(f"\nStarting model test using model_test.py...")
        model_test.main(model_path=tflite_path, test_dir=test_dir)

    # Cleanup cache directory
    if os.path.exists(CACHE_DIR) and os.path.isdir(CACHE_DIR):
        try:
            shutil.rmtree(CACHE_DIR)
            print(f"Removed directory: {CACHE_DIR}")
        except Exception as exc:
            print(f"Failed to remove {CACHE_DIR}: {exc}")



if __name__ == "__main__":
    main()