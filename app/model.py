import io
import numpy as np
import tensorflow as tf
from PIL import Image

CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
IMG_DIMS = (512, 512)


def load_model(path: str) -> tf.keras.Model:
    return tf.keras.models.load_model(path)


def preprocess(image_bytes: bytes) -> np.ndarray:
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img = img.resize(IMG_DIMS)
    arr = np.array(img, dtype=np.float32)
    return np.expand_dims(arr, axis=0)


def predict(model: tf.keras.Model, image_bytes: bytes) -> dict:
    arr = preprocess(image_bytes)
    preds = model.predict(arr, verbose=0)[0]
    pred_idx = int(np.argmax(preds))
    return {
        "class": CLASSES[pred_idx],
        "confidence": float(preds[pred_idx]),
        "scores": {cls: float(score) for cls, score in zip(CLASSES, preds)},
    }
