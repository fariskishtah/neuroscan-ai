from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent
DATASET_DIR = PROJECT_DIR / "dataset"
MODEL_PATH = PROJECT_DIR / "app" / "saved_model" / "brain_tumor_model.h5"
KERAS_MODEL_PATH = PROJECT_DIR / "app" / "saved_model" / "brain_tumor_model.keras"
ASSETS_DIR = PROJECT_DIR / "app" / "static" / "assets"

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42
CLASS_NAMES = ["no_tumor", "tumor"]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif"}


class TrainingError(RuntimeError):
    """Raised for user-actionable training setup problems."""


def import_tensorflow():
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise TrainingError(
            "TensorFlow is not installed. Use Python 3.11, then run: pip install -r requirements.txt"
        ) from exc
    return tf


def import_matplotlib():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise TrainingError("matplotlib is not installed. Run: pip install -r requirements.txt") from exc
    return plt


def is_image_file(path: Path) -> bool:
    return path.is_file() and not path.name.startswith(".") and path.suffix.lower() in IMAGE_EXTENSIONS


def count_images(split: str) -> dict[str, int]:
    split_dir = DATASET_DIR / split
    return {
        class_name: sum(1 for path in (split_dir / class_name).rglob("*") if is_image_file(path))
        for class_name in CLASS_NAMES
    }


def validate_dataset() -> dict[str, dict[str, int]]:
    counts = {split: count_images(split) for split in ["train", "val", "test"]}
    train_total = sum(counts["train"].values())
    if train_total == 0:
        raise TrainingError("No training images found. Please run python download_dataset.py then python prepare_dataset.py")

    missing = [
        f"{split}/{class_name}"
        for split, split_counts in counts.items()
        for class_name, count in split_counts.items()
        if count == 0
    ]
    if missing:
        raise TrainingError(
            "Some required dataset folders are empty: "
            + ", ".join(missing)
            + ". Run python prepare_dataset.py after adding a dataset to dataset/raw/."
        )
    return counts


def print_dataset_counts(counts: dict[str, dict[str, int]]) -> None:
    print("\nDataset counts")
    print("--------------")
    for split in ["train", "val", "test"]:
        print(f"{split}/no_tumor: {counts[split]['no_tumor']}")
        print(f"{split}/tumor: {counts[split]['tumor']}")


def build_datasets(tf, batch_size: int = BATCH_SIZE):
    train_dir = DATASET_DIR / "train"
    val_dir = DATASET_DIR / "val"

    common_kwargs = {
        "labels": "inferred",
        "label_mode": "binary",
        "class_names": CLASS_NAMES,
        "image_size": IMAGE_SIZE,
        "color_mode": "rgb",
        "batch_size": batch_size,
    }
    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        shuffle=True,
        seed=SEED,
        **common_kwargs,
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        val_dir,
        shuffle=False,
        **common_kwargs,
    )

    autotune = tf.data.AUTOTUNE
    return train_ds.prefetch(autotune), val_ds.prefetch(autotune), train_ds.class_names


def compute_class_weights(counts: dict[str, dict[str, int]]) -> dict[int, float]:
    no_tumor_count = counts["train"]["no_tumor"]
    tumor_count = counts["train"]["tumor"]
    total = no_tumor_count + tumor_count
    weights = {
        0: total / (2.0 * no_tumor_count),
        1: total / (2.0 * tumor_count),
    }
    print(f"\nClass weights: {weights}")
    return weights


def build_feature_extractor(tf, backbone: str, weights: str):
    if backbone == "efficientnet":
        return tf.keras.applications.EfficientNetB0(
            weights=weights,
            include_top=False,
            input_shape=(*IMAGE_SIZE, 3),
        ), None, "EfficientNetB0"

    if backbone == "mobilenet":
        return tf.keras.applications.MobileNetV2(
            weights=weights,
            include_top=False,
            input_shape=(*IMAGE_SIZE, 3),
        ), tf.keras.layers.Rescaling(1.0 / 127.5, offset=-1.0, name="mobilenet_preprocess"), "MobileNetV2"

    raise TrainingError("Unsupported backbone. Use efficientnet or mobilenet.")


def build_model(tf, backbone: str = "efficientnet", weights: str = "imagenet"):
    data_augmentation = tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.08),
            tf.keras.layers.RandomZoom(0.12),
            tf.keras.layers.RandomContrast(0.12),
        ],
        name="mri_augmentation",
    )

    try:
        base_model, preprocessing_layer, backbone_name = build_feature_extractor(tf, backbone, weights)
    except Exception as exc:  # noqa: BLE001
        if backbone == "efficientnet":
            print(f"EfficientNetB0 could not be initialized ({exc}). Falling back to MobileNetV2.")
            base_model, preprocessing_layer, backbone_name = build_feature_extractor(tf, "mobilenet", weights)
        else:
            raise

    base_model.trainable = False

    inputs = tf.keras.Input(shape=(*IMAGE_SIZE, 3), name="mri_image")
    x = data_augmentation(inputs)
    if preprocessing_layer is not None:
        x = preprocessing_layer(x)
    x = base_model(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D(name="global_average_pooling")(x)
    x = tf.keras.layers.Dropout(0.35, name="head_dropout_1")(x)
    x = tf.keras.layers.Dense(128, activation="relu", name="clinical_dense")(x)
    x = tf.keras.layers.Dropout(0.25, name="head_dropout_2")(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid", name="tumor_probability")(x)

    model = tf.keras.Model(inputs, outputs, name=f"NeuroScan_{backbone_name}")
    compile_model(tf, model, learning_rate=1e-3)
    return model, backbone_name


def compile_model(tf, model, learning_rate: float) -> None:
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=[
            tf.keras.metrics.BinaryAccuracy(name="accuracy"),
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
            tf.keras.metrics.AUC(name="auc"),
        ],
    )


def callbacks(tf):
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    return [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_recall",
            mode="max",
            patience=6,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(MODEL_PATH),
            monitor="val_recall",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(KERAS_MODEL_PATH),
            monitor="val_recall",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.25,
            patience=3,
            min_lr=1e-6,
            verbose=1,
        ),
    ]


def merge_histories(*histories):
    merged: dict[str, list[float]] = {}
    for history in histories:
        if history is None:
            continue
        for key, values in history.history.items():
            merged.setdefault(key, []).extend([float(value) for value in values])
    return merged


def plot_training_curves(history: dict[str, list[float]]) -> None:
    plt = import_matplotlib()
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 5))
    plt.plot(history.get("accuracy", []), label="Training accuracy")
    plt.plot(history.get("val_accuracy", []), label="Validation accuracy")
    plt.title("Training and Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(ASSETS_DIR / "training_accuracy.png", dpi=160)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(history.get("loss", []), label="Training loss")
    plt.plot(history.get("val_loss", []), label="Validation loss")
    plt.title("Training and Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Binary crossentropy")
    plt.legend()
    plt.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(ASSETS_DIR / "training_loss.png", dpi=160)
    plt.close()

    (ASSETS_DIR / "training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")


def find_feature_extractor(tf, model):
    candidates = [
        layer
        for layer in model.layers
        if isinstance(layer, tf.keras.Model) and layer.name != "mri_augmentation" and len(layer.layers) > 20
    ]
    return candidates[0] if candidates else None


def fine_tune_model(tf, model, train_ds, val_ds, initial_epochs: int, fine_tune_epochs: int, class_weights):
    if fine_tune_epochs <= 0:
        print("Fine-tuning disabled.")
        return None

    base_model = find_feature_extractor(tf, model)
    if base_model is None:
        print("Feature extractor not found. Skipping fine-tuning.")
        return None

    base_model.trainable = True
    for layer in base_model.layers[:-35]:
        layer.trainable = False

    compile_model(tf, model, learning_rate=1e-5)
    print(f"\nFine-tuning top layers for {fine_tune_epochs} epochs.")
    return model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=initial_epochs + fine_tune_epochs,
        initial_epoch=initial_epochs,
        callbacks=callbacks(tf),
        class_weight=class_weights,
    )


def save_training_summary(backbone_name: str, class_names, counts, final_metrics) -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    summary = {
        "model_path": str(MODEL_PATH),
        "keras_model_path": str(KERAS_MODEL_PATH),
        "backbone": backbone_name,
        "class_names": list(class_names),
        "positive_class": "tumor",
        "image_size": IMAGE_SIZE,
        "dataset_counts": counts,
        "final_validation_metrics": final_metrics,
        "medical_note": "Recall/sensitivity should be carefully reviewed because false negatives can be clinically risky.",
    }
    (ASSETS_DIR / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def print_final_metrics(final_metrics: dict) -> None:
    print("\nFinal validation metrics")
    print("------------------------")
    for key, value in final_metrics.items():
        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Train NeuroScan AI brain MRI classifier.")
    parser.add_argument("--epochs", type=int, default=12, help="Initial frozen-base training epochs.")
    parser.add_argument("--fine-tune-epochs", type=int, default=8, help="Fine-tuning epochs for top backbone layers.")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE, help="Batch size.")
    parser.add_argument("--backbone", choices=["efficientnet", "mobilenet"], default="efficientnet")
    parser.add_argument("--weights", choices=["imagenet", "none"], default="imagenet")
    args = parser.parse_args()

    weights = None if args.weights == "none" else args.weights
    if sys.version_info >= (3, 13):
        print("Warning: TensorFlow may not support this Python version. Python 3.11 is recommended.")

    try:
        counts = validate_dataset()
        print_dataset_counts(counts)
        tf = import_tensorflow()
        train_ds, val_ds, class_names = build_datasets(tf, batch_size=args.batch_size)
        class_weights = compute_class_weights(counts)
        model, backbone_name = build_model(tf, backbone=args.backbone, weights=weights)
        model.summary()

        print(f"\nTraining {backbone_name} frozen-base model for {args.epochs} epochs.")
        initial_history = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=args.epochs,
            callbacks=callbacks(tf),
            class_weight=class_weights,
        )
        fine_tune_history = fine_tune_model(
            tf,
            model,
            train_ds,
            val_ds,
            args.epochs,
            args.fine_tune_epochs,
            class_weights,
        )
        history = merge_histories(initial_history, fine_tune_history)
        plot_training_curves(history)

        final_metrics = model.evaluate(val_ds, return_dict=True, verbose=0)
        final_metrics = {key: float(value) for key, value in final_metrics.items()}
        model.save(MODEL_PATH)
        model.save(KERAS_MODEL_PATH)
        save_training_summary(backbone_name, class_names, counts, final_metrics)
        print_final_metrics(final_metrics)
    except TrainingError as exc:
        print(f"\nTraining stopped: {exc}")
        return 1

    print(f"\nSaved trained model to {MODEL_PATH}")
    print(f"Saved Keras model to {KERAS_MODEL_PATH}")
    print("Next step: python evaluate_model.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

