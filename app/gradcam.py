from __future__ import annotations

from pathlib import Path
from uuid import uuid4

import numpy as np
from PIL import Image

from app.ml_model import IMAGE_SIZE, load_model, preprocess_image
from app.utils import HEATMAP_DIR, ensure_directories


class GradCAMError(RuntimeError):
    """Raised when a Grad-CAM heatmap cannot be generated."""


def _import_cv2_and_tf():
    try:
        import cv2
        import tensorflow as tf
    except ImportError as exc:
        raise GradCAMError(
            "Heatmap explanation could not be generated because OpenCV or TensorFlow is unavailable."
        ) from exc
    return cv2, tf


def _call_layer(layer, tensor):
    try:
        return layer(tensor, training=False)
    except TypeError:
        return layer(tensor)


def build_gradcam_model(model, tf):
    """Rebuild a forward graph and capture the last 4D activation tensor.

    Keras application backbones are nested models. Their stored `.output` tensor
    can be disconnected from the outer model inputs after saving/loading, so we
    call each top-level layer again with the same weights and keep the latest
    4D tensor produced along the way.
    """
    inputs = model.inputs
    x = inputs[0]
    last_conv_output = None

    for layer in model.layers:
        if isinstance(layer, tf.keras.layers.InputLayer):
            continue
        x = _call_layer(layer, x)
        output_shape = getattr(x, "shape", None)
        if output_shape is not None and len(output_shape) == 4:
            last_conv_output = x

    if last_conv_output is None:
        raise GradCAMError("No convolutional activation tensor was found for Grad-CAM.")
    return tf.keras.models.Model(inputs=inputs, outputs=[last_conv_output, x])


def generate_gradcam(image_path: Path | str) -> str:
    """Generate a Grad-CAM overlay for a saved MRI image and return its static URL."""
    ensure_directories()
    cv2, tf = _import_cv2_and_tf()
    model = load_model()

    try:
        grad_model = build_gradcam_model(model, tf)
        image_batch = preprocess_image(image_path)
        input_name = model.inputs[0].name.split(":")[0]
        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model({input_name: image_batch}, training=False)
            loss = predictions[:, 0]
        grads = tape.gradient(loss, conv_outputs)
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        conv_outputs = conv_outputs[0]
        heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)
        heatmap = np.maximum(heatmap, 0)
        max_value = np.max(heatmap)
        if max_value == 0:
            raise GradCAMError("Grad-CAM heatmap had no usable activation.")
        heatmap = heatmap / max_value
    except Exception as exc:  # noqa: BLE001
        if isinstance(exc, GradCAMError):
            raise
        raise GradCAMError("Heatmap explanation could not be generated for this scan.") from exc

    with Image.open(image_path) as image:
        original = image.convert("RGB")
        original_size = original.size
        original_array = np.asarray(original)

    heatmap_resized = cv2.resize(np.asarray(heatmap), original_size)
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    colored = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(original_array, 0.62, colored, 0.38, 0)

    output_name = f"heatmap_{uuid4().hex}.jpg"
    output_path = HEATMAP_DIR / output_name
    Image.fromarray(overlay).resize(IMAGE_SIZE).save(output_path, format="JPEG", quality=92)
    return f"/static/heatmaps/{output_name}"
