from __future__ import annotations

import json
from pathlib import Path

import numpy as np


PROJECT_DIR = Path(__file__).resolve().parent
DATASET_DIR = PROJECT_DIR / "dataset"
MODEL_PATH = PROJECT_DIR / "app" / "saved_model" / "brain_tumor_model.h5"
ASSETS_DIR = PROJECT_DIR / "app" / "static" / "assets"
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
CLASS_NAMES = ["no_tumor", "tumor"]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif"}


class EvaluationError(RuntimeError):
    """Raised for user-actionable evaluation setup problems."""


def import_tensorflow():
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise EvaluationError(
            "TensorFlow is not installed. Use Python 3.11, then run: pip install -r requirements.txt"
        ) from exc
    return tf


def import_plotting():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise EvaluationError("matplotlib is not installed. Run: pip install -r requirements.txt") from exc
    return plt


def import_metrics():
    try:
        from sklearn.metrics import (
            accuracy_score,
            classification_report,
            confusion_matrix,
            f1_score,
            precision_score,
            recall_score,
            roc_auc_score,
            roc_curve,
        )
    except ImportError as exc:
        raise EvaluationError("scikit-learn is not installed. Run: pip install -r requirements.txt") from exc
    return {
        "accuracy_score": accuracy_score,
        "classification_report": classification_report,
        "confusion_matrix": confusion_matrix,
        "f1_score": f1_score,
        "precision_score": precision_score,
        "recall_score": recall_score,
        "roc_auc_score": roc_auc_score,
        "roc_curve": roc_curve,
    }


def is_image_file(path: Path) -> bool:
    return path.is_file() and not path.name.startswith(".") and path.suffix.lower() in IMAGE_EXTENSIONS


def count_test_images() -> dict[str, int]:
    test_dir = DATASET_DIR / "test"
    return {
        class_name: sum(1 for path in (test_dir / class_name).rglob("*") if is_image_file(path))
        for class_name in CLASS_NAMES
    }


def validate_inputs() -> dict[str, int]:
    if not MODEL_PATH.exists():
        raise EvaluationError("Model file not found. Please train the model first using python train_model.py.")
    counts = count_test_images()
    if sum(counts.values()) == 0:
        raise EvaluationError("No test images found. Run python prepare_dataset.py before evaluation.")
    empty = [class_name for class_name, count in counts.items() if count == 0]
    if empty:
        raise EvaluationError(
            "Test data is missing classes: " + ", ".join(empty) + ". Check dataset/test/tumor and dataset/test/no_tumor."
        )
    return counts


def load_test_dataset(tf):
    test_dir = DATASET_DIR / "test"
    dataset = tf.keras.utils.image_dataset_from_directory(
        test_dir,
        labels="inferred",
        label_mode="binary",
        class_names=CLASS_NAMES,
        image_size=IMAGE_SIZE,
        color_mode="rgb",
        batch_size=BATCH_SIZE,
        shuffle=False,
    )
    return dataset.prefetch(tf.data.AUTOTUNE), dataset.class_names


def collect_predictions(model, dataset):
    y_true = []
    probabilities = []
    for images, labels in dataset:
        preds = model.predict(images, verbose=0).ravel()
        probabilities.extend(preds.tolist())
        y_true.extend(labels.numpy().ravel().astype(int).tolist())
    probabilities = np.asarray(probabilities, dtype=np.float32)
    y_pred = (probabilities >= 0.5).astype(int)
    return np.asarray(y_true, dtype=int), y_pred, probabilities


def save_confusion_matrix(cm, class_names):
    plt = import_plotting()
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel="True label",
        xlabel="Predicted label",
        title="Confusion Matrix",
    )
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="#071A2D", fontweight="bold")
    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "confusion_matrix.png", dpi=170)
    plt.close(fig)


def save_roc_curve(metrics, y_true, probabilities):
    plt = import_plotting()
    fpr, tpr, _ = metrics["roc_curve"](y_true, probabilities)
    auc_value = metrics["roc_auc_score"](y_true, probabilities)
    plt.figure(figsize=(6.5, 5.5))
    plt.plot(fpr, tpr, label=f"ROC AUC = {auc_value:.3f}", color="#0EA5E9", linewidth=2.5)
    plt.plot([0, 1], [0, 1], linestyle="--", color="#94A3B8")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate / Recall")
    plt.title("ROC Curve")
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(ASSETS_DIR / "roc_curve.png", dpi=170)
    plt.close()
    return float(auc_value)


def specificity_from_cm(cm) -> float | None:
    if cm.shape != (2, 2):
        return None
    tn, fp, _, _ = cm.ravel()
    denominator = tn + fp
    if denominator == 0:
        return None
    return float(tn / denominator)


def main() -> int:
    print("NeuroScan AI model evaluation")
    print("-----------------------------")
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    try:
        counts = validate_inputs()
        print(f"Test counts: {counts}")
        tf = import_tensorflow()
        metrics = import_metrics()
        model = tf.keras.models.load_model(MODEL_PATH, compile=False)
        test_ds, class_names = load_test_dataset(tf)
        y_true, y_pred, probabilities = collect_predictions(model, test_ds)

        cm = metrics["confusion_matrix"](y_true, y_pred, labels=[0, 1])
        save_confusion_matrix(cm, class_names)
        roc_auc = save_roc_curve(metrics, y_true, probabilities)
        specificity = specificity_from_cm(cm)

        result = {
            "status": "evaluated",
            "accuracy": float(metrics["accuracy_score"](y_true, y_pred)),
            "precision": float(metrics["precision_score"](y_true, y_pred, zero_division=0)),
            "recall": float(metrics["recall_score"](y_true, y_pred, zero_division=0)),
            "sensitivity": float(metrics["recall_score"](y_true, y_pred, zero_division=0)),
            "specificity": specificity,
            "f1_score": float(metrics["f1_score"](y_true, y_pred, zero_division=0)),
            "roc_auc": roc_auc,
            "confusion_matrix": cm.tolist(),
            "classification_report": metrics["classification_report"](
                y_true,
                y_pred,
                labels=[0, 1],
                target_names=class_names,
                output_dict=True,
                zero_division=0,
            ),
            "test_counts": counts,
            "medical_note": "Recall/sensitivity is very important because false negatives are dangerous in medical screening.",
        }
        (ASSETS_DIR / "model_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    except EvaluationError as exc:
        print(f"\nEvaluation stopped: {exc}")
        return 1

    print(json.dumps(result, indent=2))
    print("\nMedical note: Recall/sensitivity is very important because false negatives are dangerous in medical screening.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

