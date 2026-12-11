"""Validation comparison of baselines and neural models (Models A, B, and C).

This module:
  1. Verifies layer-by-layer hand parameter counts against ``model.summary()``
     for Model A, Model B, and Model C, exporting ``experiments/hand_param_counts.csv``.
  2. Compares both baselines (Trivial Majority-Class and Balanced Logistic
     Regression) against all three Keras MLP models (Model A, Model B, Model C)
     strictly on the **validation split**.
  3. Saves the validation comparison table, grouped metric bar chart, ROC/PR
     curve overlay, and per-model validation confusion matrices.

Test-set discipline: the held-out test split is never touched here.

Usage::

    python -m src.compare_models
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf

from src import evaluate as ev
from src.baselines import evaluate_trivial_baseline
from src.data import prepare_data, resolve_path
from src.models import (
    build_model_a,
    build_model_b,
    build_model_c,
    check_against_summary,
    hand_param_counts,
)

ROOT = Path(__file__).resolve().parents[1]
EXP_DIR = ROOT / "experiments"
CURVE_DIR = EXP_DIR / "curves"
EVAL_DIR = EXP_DIR / "eval"
MODELS_DIR = ROOT / "models"


def verify_hand_param_counts(input_dim: int) -> pd.DataFrame:
    """Verify hand-computed parameter counts against Keras for Models A, B, C.

    Returns a DataFrame with one row per layer and writes
    ``experiments/hand_param_counts.csv``.
    """
    specs = [
        ("Model A (Shallow MLP)", build_model_a(input_dim), (32,), 0.0, False),
        ("Model B (Deeper MLP + Dropout 0.3)", build_model_b(input_dim), (128, 64, 32), 0.3, False),
        ("Model C (Tuned MLP + Dropout 0.5)", build_model_c(input_dim), (64, 32), 0.5, False),
    ]
    records = []
    for label, model, units, drop, bn in specs:
        rows = hand_param_counts(input_dim, hidden_units=units, dropout=drop, use_batchnorm=bn)
        matched = check_against_summary(model, rows)
        assert matched, f"Hand parameter count mismatch for {label}"
        hand_total = sum(r["params"] for r in rows)
        for idx, (r, layer) in enumerate(zip(rows, model.layers), start=1):
            records.append({
                "model": label,
                "layer_idx": idx,
                "layer": r["layer"],
                "output_shape": str(r["shape"]),
                "hand_params": int(r["params"]),
                "keras_params": int(layer.count_params()),
                "layer_match": int(r["params"]) == int(layer.count_params()),
                "model_total_params": int(hand_total),
                "total_match": bool(matched),
            })

    df = pd.DataFrame(records)
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = EXP_DIR / "hand_param_counts.csv"
    df.to_csv(out_csv, index=False)
    print(f"[*] Verified hand parameter counts for Models A/B/C -> {out_csv}")
    return df


def plot_val_comparison(table: pd.DataFrame, out_path: Path) -> None:
    """Save grouped bar chart comparing validation F1, Recall, ROC-AUC, PR-AUC."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    metrics = [
        ("f1_yes", "Val F1 (Yes)"),
        ("recall_yes", "Val Recall (Yes)"),
        ("roc_auc", "Val ROC-AUC"),
        ("pr_auc", "Val PR-AUC"),
    ]
    labels = table["model"].tolist()
    x = np.arange(len(labels))
    width = 0.19

    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    for i, (col, title) in enumerate(metrics):
        offset = (i - 1.5) * width
        bars = ax.bar(x + offset, table[col].to_numpy(), width, label=title)
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.2f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=12, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Validation Score (threshold = 0.50)")
    ax.set_title("Validation Comparison: Baselines vs Neural Models (A, B, C)")
    ax.legend(ncol=4, loc="upper left", fontsize=8.5)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def compare_on_validation() -> pd.DataFrame:
    """Evaluate baselines and trained Models A/B/C on the validation split only."""
    d = prepare_data(save=False)
    input_dim = d.X_train.shape[1]
    verify_hand_param_counts(input_dim)

    rows = []
    probs_for_curves: Dict[str, np.ndarray] = {}

    # 1. Trivial Majority-Class Baseline
    triv = evaluate_trivial_baseline(d.y_train, d.y_val)
    rows.append({
        "model": "Trivial Baseline",
        "params": 0,
        "threshold": 0.5,
        "accuracy": triv["accuracy"],
        "precision_yes": triv["precision"],
        "recall_yes": triv["recall"],
        "f1_yes": triv["f1"],
        "macro_f1": triv["macro_f1"],
        "roc_auc": triv["roc_auc"],
        "pr_auc": triv["pr_auc"],
        "best_val_thr": 0.5,
        "f1_yes_tuned": triv["f1"],
        "recall_yes_tuned": triv["recall"],
    })

    # 2. Logistic Regression Baseline
    logreg_path = MODELS_DIR / "baseline_logreg.joblib"
    if not logreg_path.exists():
        raise FileNotFoundError(
            f"{logreg_path} not found. Run `python -m src.baselines` first."
        )
    clf = joblib.load(logreg_path)
    p_lr = clf.predict_proba(d.X_val)[:, 1]
    probs_for_curves["Logistic Regression"] = p_lr
    m_lr = ev.compute_metrics(d.y_val, p_lr, threshold=0.5)
    thr_lr = ev.best_threshold(d.y_val, p_lr, metric="f1")
    m_lr_tuned = ev.compute_metrics(d.y_val, p_lr, threshold=thr_lr)
    lr_params = int(clf.coef_.size + clf.intercept_.size)
    rows.append({
        "model": "Logistic Regression",
        "params": lr_params,
        "threshold": 0.5,
        "accuracy": m_lr["accuracy"],
        "precision_yes": m_lr["precision_yes"],
        "recall_yes": m_lr["recall_yes"],
        "f1_yes": m_lr["f1_yes"],
        "macro_f1": m_lr["macro_f1"],
        "roc_auc": m_lr["roc_auc"],
        "pr_auc": m_lr["pr_auc"],
        "best_val_thr": thr_lr,
        "f1_yes_tuned": m_lr_tuned["f1_yes"],
        "recall_yes_tuned": m_lr_tuned["recall_yes"],
    })

    # 3. Neural Models A, B, and C
    neural_specs = [
        ("Model A (Shallow MLP)", "model_a", MODELS_DIR / "model_a.keras"),
        ("Model B (Deeper MLP)", "model_b", MODELS_DIR / "model_b.keras"),
        ("Model C (Tuned MLP)", "model_c", MODELS_DIR / "model_c.keras"),
    ]
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    for display_name, slug, model_path in neural_specs:
        if not model_path.exists():
            raise FileNotFoundError(
                f"{model_path} not found. Train it first with `python -m src.train --config configs/{slug}.yaml --save-model`."
            )
        mdl = tf.keras.models.load_model(model_path)
        p_val = mdl.predict(d.X_val, batch_size=2048, verbose=0).ravel()
        probs_for_curves[display_name] = p_val

        m = ev.compute_metrics(d.y_val, p_val, threshold=0.5)
        thr = ev.best_threshold(d.y_val, p_val, metric="f1")
        m_tuned = ev.compute_metrics(d.y_val, p_val, threshold=thr)

        ev.plot_confusion_matrix(
            d.y_val, p_val, 0.5, f"{display_name} [Validation]",
            EVAL_DIR / f"cm_val_{slug}.png",
        )
        rows.append({
            "model": display_name,
            "params": int(mdl.count_params()),
            "threshold": 0.5,
            "accuracy": m["accuracy"],
            "precision_yes": m["precision_yes"],
            "recall_yes": m["recall_yes"],
            "f1_yes": m["f1_yes"],
            "macro_f1": m["macro_f1"],
            "roc_auc": m["roc_auc"],
            "pr_auc": m["pr_auc"],
            "best_val_thr": thr,
            "f1_yes_tuned": m_tuned["f1_yes"],
            "recall_yes_tuned": m_tuned["recall_yes"],
        })

    table = pd.DataFrame(rows).round(4)
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = EXP_DIR / "week11_val_comparison.csv"
    table.to_csv(out_csv, index=False)

    plot_val_comparison(table, CURVE_DIR / "models_val_comparison.png")
    ev.plot_roc_pr(
        d.y_val,
        probs_for_curves,
        "Validation ROC & Precision-Recall Curves",
        EVAL_DIR / "roc_pr_val_week11.png",
    )

    print("\n" + "=" * 78)
    print(" Validation Comparison (Baselines vs Models A, B, C)")
    print("=" * 78)
    cols = ["model", "params", "accuracy", "precision_yes", "recall_yes", "f1_yes", "roc_auc", "pr_auc", "f1_yes_tuned"]
    print(table[cols].to_string(index=False))
    print("=" * 78)
    print(f"[*] Saved table -> {out_csv}")
    print(f"[*] Saved bar plot -> {CURVE_DIR / 'models_val_comparison.png'}")
    print(f"[*] Saved ROC/PR plot -> {EVAL_DIR / 'roc_pr_val_week11.png'}")
    return table


if __name__ == "__main__":
    compare_on_validation()
