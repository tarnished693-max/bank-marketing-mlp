"""Bonus: Model-size and inference-speed optimization via TensorFlow Lite.

Converts the frozen Keras model (``models/final_mlp.keras``) to:
  1. **TFLite FP32** (``models/final_mlp_fp32.tflite``) — graph-stripped flatbuffer.
  2. **TFLite Dynamic-Range INT8** (``models/final_mlp_int8.tflite``) — post-training
     weight quantization.

Measures on the **VALIDATION split only** (preserving test-set discipline):
  * Disk size (KB) and compression ratio vs. ``.keras``
  * Single-sample inference latency (median, mean, p95 in ms) and speedup
  * Batch inference latency (ms/sample)
  * Metric parity (Validation ROC-AUC, PR-AUC, F1 at frozen threshold, and max
    absolute probability drift vs. Keras FP32)

Outputs:
  * ``models/final_mlp_fp32.tflite``
  * ``models/final_mlp_int8.tflite``
  * ``experiments/optimization_benchmark.csv``
  * ``experiments/curves/tflite_size_speed_optimization.png``

Usage::

    python -m src.optimize_model
    python -m src.optimize_model --n-runs 300
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf

from src import evaluate as ev
from src.data import load_config, prepare_data

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
EXP_DIR = ROOT / "experiments"
CURVES_DIR = EXP_DIR / "curves"

KERAS_MODEL_PATH = MODELS_DIR / "final_mlp.keras"
TFLITE_FP32_PATH = MODELS_DIR / "final_mlp_fp32.tflite"
TFLITE_INT8_PATH = MODELS_DIR / "final_mlp_int8.tflite"
THRESHOLD_PATH = MODELS_DIR / "threshold.json"
OUT_CSV = EXP_DIR / "optimization_benchmark.csv"
OUT_PLOT = CURVES_DIR / "tflite_size_speed_optimization.png"


def convert_to_tflite(model: tf.keras.Model, out_path: Path, quantize_int8: bool = False) -> Path:
    """Export a Keras MLP to a TFLite flatbuffer (FP32 or dynamic-range INT8).

    Extracts frozen Dense layer weights as ``tf.constant`` tensors so TFLite
    MLIR conversion is 100% immune to Keras 3 ``ReadVariableOp`` tracing issues.
    """
    input_dim = int(model.input_shape[-1])
    dense_specs = []
    for layer in model.layers:
        if isinstance(layer, tf.keras.layers.Dense):
            w, b = layer.get_weights()
            act_name = getattr(layer.activation, "__name__", "linear")
            dense_specs.append((tf.constant(w, dtype=tf.float32), tf.constant(b, dtype=tf.float32), act_name))

    @tf.function(input_signature=[tf.TensorSpec(shape=[None, input_dim], dtype=tf.float32)])
    def serving_fn(x):
        h = x
        for w, b, act_name in dense_specs:
            h = tf.matmul(h, w) + b
            if act_name == "relu":
                h = tf.nn.relu(h)
            elif act_name == "tanh":
                h = tf.nn.tanh(h)
            elif act_name == "sigmoid":
                h = tf.nn.sigmoid(h)
        return h

    concrete_fn = serving_fn.get_concrete_function()
    converter = tf.lite.TFLiteConverter.from_concrete_functions([concrete_fn])
    if quantize_int8:
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_bytes = converter.convert()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(tflite_bytes)
    return out_path


def _tflite_predict_batch(interpreter: tf.lite.Interpreter, X: np.ndarray) -> np.ndarray:
    """Run batch inference through a TFLite interpreter."""
    inp = interpreter.get_input_details()[0]
    out = interpreter.get_output_details()[0]
    X32 = np.asarray(X, dtype=np.float32)
    interpreter.resize_tensor_input(inp["index"], X32.shape)
    interpreter.allocate_tensors()
    interpreter.set_tensor(inp["index"], X32)
    interpreter.invoke()
    return np.asarray(interpreter.get_tensor(out["index"]), dtype=np.float64).ravel()


def _benchmark_tflite(tflite_path: Path, X_val: np.ndarray, n_runs: int = 200) -> tuple[np.ndarray, Dict[str, float]]:
    """Measure single-sample and batch latency + full validation probabilities for TFLite."""
    interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
    inp = interpreter.get_input_details()[0]
    out = interpreter.get_output_details()[0]

    X32 = np.asarray(X_val, dtype=np.float32)
    n_bench = min(n_runs, len(X32))

    # Single-sample latency
    interpreter.resize_tensor_input(inp["index"], [1, X32.shape[1]])
    interpreter.allocate_tensors()
    # Warm-up
    interpreter.set_tensor(inp["index"], X32[0:1])
    interpreter.invoke()

    times = []
    for i in range(n_bench):
        t0 = time.perf_counter()
        interpreter.set_tensor(inp["index"], X32[i : i + 1])
        interpreter.invoke()
        _ = interpreter.get_tensor(out["index"])
        times.append((time.perf_counter() - t0) * 1000.0)

    # Full validation batch latency + probabilities
    t0 = time.perf_counter()
    probs = _tflite_predict_batch(interpreter, X32)
    batch_ms_per_sample = ((time.perf_counter() - t0) * 1000.0) / len(X32)

    return probs, {
        "latency_ms_median": float(np.median(times)),
        "latency_ms_mean": float(np.mean(times)),
        "latency_ms_p95": float(np.percentile(times, 95)),
        "batch_ms_per_sample": float(batch_ms_per_sample),
    }


def _benchmark_keras(model: tf.keras.Model, X_val: np.ndarray, n_runs: int = 200) -> tuple[np.ndarray, Dict[str, float]]:
    """Measure single-sample and batch latency + full validation probabilities for Keras."""
    X32 = np.asarray(X_val, dtype=np.float32)
    n_bench = min(n_runs, len(X32))

    # Warm-up
    _ = model(X32[0:1], training=False).numpy()

    times = []
    for i in range(n_bench):
        t0 = time.perf_counter()
        _ = model(X32[i : i + 1], training=False).numpy()
        times.append((time.perf_counter() - t0) * 1000.0)

    t0 = time.perf_counter()
    probs = model(X32, training=False).numpy().astype(np.float64).ravel()
    batch_ms_per_sample = ((time.perf_counter() - t0) * 1000.0) / len(X32)

    return probs, {
        "latency_ms_median": float(np.median(times)),
        "latency_ms_mean": float(np.mean(times)),
        "latency_ms_p95": float(np.percentile(times, 95)),
        "batch_ms_per_sample": float(batch_ms_per_sample),
    }


def plot_optimization(df: pd.DataFrame, out_path: Path = OUT_PLOT) -> Path:
    """Save a 3-panel comparison chart: disk size, single-sample latency, and Val PR-AUC."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    labels = df["variant"].tolist()
    colors = ["#4A90E2", "#50C878", "#F5A623"]

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.8))

    # Panel 1: Disk Size (KB)
    bars0 = axes[0].bar(labels, df["size_kb"], color=colors)
    axes[0].set_title("Model Size on Disk (KB)")
    axes[0].set_ylabel("Kilobytes (lower is better)")
    axes[0].grid(axis="y", alpha=0.3)
    for b, v in zip(bars0, df["size_kb"]):
        axes[0].text(b.get_x() + b.get_width() / 2, v, f"{v:.1f} KB", ha="center", va="bottom", fontsize=8.5)

    # Panel 2: Single-Sample Median Latency (ms)
    bars1 = axes[1].bar(labels, df["latency_ms_median"], color=colors)
    axes[1].set_title("Single-Sample Latency (ms)")
    axes[1].set_ylabel("Median ms / sample (lower is better)")
    axes[1].grid(axis="y", alpha=0.3)
    for b, v in zip(bars1, df["latency_ms_median"]):
        axes[1].text(b.get_x() + b.get_width() / 2, v, f"{v:.3f} ms", ha="center", va="bottom", fontsize=8.5)

    # Panel 3: Validation PR-AUC & ROC-AUC parity
    x = np.arange(len(labels))
    w = 0.35
    b_pr = axes[2].bar(x - w / 2, df["val_pr_auc"], w, label="Val PR-AUC", color="#4A90E2")
    b_roc = axes[2].bar(x + w / 2, df["val_roc_auc"], w, label="Val ROC-AUC", color="#2C3E50")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels)
    axes[2].set_ylim(0, 1.15)
    axes[2].set_title("Validation Metric Parity")
    axes[2].set_ylabel("Score")
    axes[2].legend(fontsize=8, loc="upper right")
    axes[2].grid(axis="y", alpha=0.3)
    for b, v in zip(b_pr, df["val_pr_auc"]):
        axes[2].text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.4f}", ha="center", va="bottom", fontsize=7.5)
    for b, v in zip(b_roc, df["val_roc_auc"]):
        axes[2].text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.4f}", ha="center", va="bottom", fontsize=7.5)

    fig.suptitle("Bonus: Model-Size & Inference-Speed Optimization (Keras vs. TFLite)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def run_optimization(
    keras_path: Path = KERAS_MODEL_PATH,
    n_runs: int = 200,
    out_csv: Path = OUT_CSV,
    out_plot: Path = OUT_PLOT,
) -> pd.DataFrame:
    """Convert final model to TFLite FP32 & INT8 and benchmark on validation split."""
    if not keras_path.exists():
        raise FileNotFoundError(f"Final Keras model not found at {keras_path}. Run `python -m src.reproduce` first.")

    cfg = load_config()
    prepared = prepare_data(cfg, save=False)
    X_val, y_val = prepared.X_val, prepared.y_val

    threshold = 0.5
    if THRESHOLD_PATH.exists():
        threshold = float(json.loads(THRESHOLD_PATH.read_text(encoding="utf-8"))["threshold"])

    model = tf.keras.models.load_model(keras_path)
    convert_to_tflite(model, TFLITE_FP32_PATH, quantize_int8=False)
    convert_to_tflite(model, TFLITE_INT8_PATH, quantize_int8=True)

    p_keras, lat_keras = _benchmark_keras(model, X_val, n_runs=n_runs)
    p_fp32, lat_fp32 = _benchmark_tflite(TFLITE_FP32_PATH, X_val, n_runs=n_runs)
    p_int8, lat_int8 = _benchmark_tflite(TFLITE_INT8_PATH, X_val, n_runs=n_runs)

    keras_kb = keras_path.stat().st_size / 1024.0
    keras_lat = lat_keras["latency_ms_median"]

    rows: List[Dict[str, object]] = []
    variants = [
        ("Keras FP32", keras_path, p_keras, lat_keras),
        ("TFLite FP32", TFLITE_FP32_PATH, p_fp32, lat_fp32),
        ("TFLite INT8", TFLITE_INT8_PATH, p_int8, lat_int8),
    ]
    for label, path, probs, lat in variants:
        size_kb = path.stat().st_size / 1024.0
        m = ev.compute_metrics(y_val, probs, threshold=threshold)
        max_drift = float(np.max(np.abs(probs - p_keras)))
        rows.append(
            {
                "variant": label,
                "artifact": path.name,
                "size_kb": round(size_kb, 2),
                "size_reduction_pct": round((1.0 - size_kb / keras_kb) * 100.0, 1),
                "latency_ms_median": round(lat["latency_ms_median"], 4),
                "latency_ms_mean": round(lat["latency_ms_mean"], 4),
                "latency_ms_p95": round(lat["latency_ms_p95"], 4),
                "speedup_vs_keras": round(keras_lat / max(lat["latency_ms_median"], 1e-6), 2),
                "batch_ms_per_sample": round(lat["batch_ms_per_sample"], 5),
                "val_roc_auc": round(m["roc_auc"], 4),
                "val_pr_auc": round(m["pr_auc"], 4),
                "val_f1_tuned": round(m["f1_yes"], 4),
                "max_prob_drift": round(max_drift, 6),
            }
        )

    df = pd.DataFrame(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    plot_optimization(df, out_plot)
    print(df.to_string(index=False))
    print(f"\n[*] Saved optimization benchmark -> {out_csv}")
    print(f"[*] Saved optimization chart     -> {out_plot}")
    return df


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, default=KERAS_MODEL_PATH)
    ap.add_argument("--n-runs", type=int, default=200)
    args = ap.parse_args()
    run_optimization(keras_path=args.model, n_runs=args.n_runs)


if __name__ == "__main__":
    main()
