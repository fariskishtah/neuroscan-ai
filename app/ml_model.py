from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from app.utils import MODEL_MISSING_MESSAGE, MODEL_PATH


IMAGE_SIZE = (224, 224)
TUMOR_LABEL = "Possible Tumor Pattern Detected"
NO_TUMOR_LABEL = "No Tumor Pattern Detected"

_MODEL: Any = None


class ModelUnavailableError(RuntimeError):
    """Raised when TensorFlow or the trained model file is unavailable."""


class PredictionError(RuntimeError):
    """Raised when model inference fails for a scan."""


def _import_tensorflow():
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise ModelUnavailableError(
            "TensorFlow is not installed. Please run pip install -r requirements.txt."
        ) from exc
    return tf


def model_file_exists() -> bool:
    return MODEL_PATH.exists()


def load_model():
    """Load the trained Keras model lazily and cache it for future predictions."""
    global _MODEL
    if _MODEL is not None:
        return _MODEL

    if not MODEL_PATH.exists():
        raise ModelUnavailableError(MODEL_MISSING_MESSAGE)

    tf = _import_tensorflow()
    try:
        _MODEL = tf.keras.models.load_model(MODEL_PATH, compile=False)
    except Exception as exc:  # noqa: BLE001 - report a clean medical-app message.
        raise ModelUnavailableError(
            "The model file could not be loaded. Please retrain or replace app/saved_model/brain_tumor_model.h5."
        ) from exc
    return _MODEL


def preprocess_image(image_path: Path | str) -> np.ndarray:
    """Load an MRI image as raw 224x224 RGB float input for the trained model."""
    with Image.open(image_path) as image:
        image = image.convert("RGB").resize(IMAGE_SIZE)
        array = np.asarray(image, dtype=np.float32)
    return np.expand_dims(array, axis=0)


def classify_probability(probability: float) -> tuple[str, float, str]:
    """Convert tumor probability into label, confidence, and clinical-support risk language."""
    probability = float(np.clip(probability, 0.0, 1.0))
    if probability >= 0.5:
        label = TUMOR_LABEL
        confidence = probability
        risk = "High AI suspicion" if confidence >= 0.70 else "Moderate AI suspicion"
    else:
        label = NO_TUMOR_LABEL
        confidence = 1.0 - probability
        risk = "Low AI suspicion"
    return label, confidence, risk


def predict_image(image_path: Path | str) -> dict[str, float | str]:
    """Run AI-assisted inference and return a safe clinical decision support result."""
    model = load_model()
    image_batch = preprocess_image(image_path)
    try:
        raw_prediction = model.predict(image_batch, verbose=0)
    except Exception as exc:  # noqa: BLE001
        raise PredictionError("AI analysis failed for this scan. Please try another image.") from exc

    probability = float(np.ravel(raw_prediction)[0])
    label, confidence, risk_level = classify_probability(probability)
    return {
        "tumor_probability": probability,
        "prediction_label": label,
        "confidence_score": confidence,
        "risk_level": risk_level,
    }
