"""Unit tests for bonus TFLite optimization and reproducibility helpers."""
from pathlib import Path

import numpy as np
import tensorflow as tf

from src.models import build_model_a
from src.optimize_model import _tflite_predict_batch, convert_to_tflite


def test_tflite_fp32_and_int8_conversion_matches_keras(tmp_path: Path):
    tf.keras.utils.set_random_seed(42)
    model = build_model_a(16)
    X = np.random.default_rng(0).normal(size=(32, 16)).astype("float32")
    p_keras = model(X, training=False).numpy().ravel()

    fp32_path = convert_to_tflite(model, tmp_path / "m_fp32.tflite", quantize_int8=False)
    int8_path = convert_to_tflite(model, tmp_path / "m_int8.tflite", quantize_int8=True)

    assert fp32_path.exists() and fp32_path.stat().st_size > 0
    assert int8_path.exists() and int8_path.stat().st_size > 0

    p_fp32 = _tflite_predict_batch(tf.lite.Interpreter(model_path=str(fp32_path)), X)
    p_int8 = _tflite_predict_batch(tf.lite.Interpreter(model_path=str(int8_path)), X)

    np.testing.assert_allclose(p_fp32, p_keras, atol=1e-5)
    np.testing.assert_allclose(p_int8, p_keras, atol=1e-2)
