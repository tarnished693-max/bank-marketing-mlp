"""Controlled neural-network class-imbalance ablation on the validation split.

Compares three class-imbalance treatments on the same fixed reference MLP
architecture and hyperparameters (changing only the training-set handling):
  1. ``no_handling``   - unweighted binary cross-entropy on the raw imbalanced train split
  2. ``class_weights`` - balanced Keras ``class_weight`` computed from ``y_train`` only
  3. ``oversampling``  - random minority oversampling applied to the train split only

Every run is logged to ``experiments/experiment_log.csv`` via
:mod:`src.experiment_tracker`, per-class recall and ranking metrics are saved
to ``experiments/imbalance_mlp_ablation.csv``, learning curves are written to
``experiments/curves/``, and a grouped comparison chart is saved to
``experiments/curves/ablation_imbalance.png``.

Test-set discipline: only training and validation splits are used here.

Usage::

    python -m src.imbalance_ablation
    python -m src.imbalance_ablation --author "Esraa Gamal"
"""
from __future__ import annotations

import argparse
import getpass
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)

from src.data import (
    get_class_weights,
    load_config as load_data_config,
    oversample_minority,
    prepare_data,
)
from src.experiment_tracker import log_run as append_experiment_log
from src.models import build_mlp
from src.train import CURVE_DIR, LOG_PATH, ROOT, make_optimizer, plot_curves, set_seed

EXP_DIR = ROOT / "experiments"

REFERENCE_CFG = {
    "model": "mlp",
    "hidden_units": [64, 32],
    "dropout": 0.3,
    "activation": "relu",
    "use_batchnorm": False,
    "initializer": "he_normal",
    "l2": 0.0,
    "optimizer": "adam",
    "learning_rate": 0.001,
    "batch_size": 256,
    "epochs": 100,
    "patience": 8,
    "seed": 42,
}


def compute_imbalance_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict:
    """Compute per-class recall plus positive-class and ranking metrics."""
    y_true = np.asarray(y_true).astype(int).ravel()
    y_prob = np.asarray(y_prob, dtype=float).ravel()
    y_pred = (y_prob >= threshold).astype(int)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1], zero_division=0
    )
    return {
        "recall_no": round(float(rec[0]), 4),
        "recall_yes": round(float(rec[1]), 4),
        "precision_yes": round(float(prec[1]), 4),
        "f1_yes": round(float(f1[1]), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "val_roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "val_pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
    }


def plot_imbalance_ablation(df: pd.DataFrame, out_path: Path) -> Path:
    """Plot per-class recall, positive F1, and PR-AUC across imbalance methods."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    metrics = [
        ("recall_no", "Recall (No)"),
        ("recall_yes", "Recall (Yes)"),
        ("precision_yes", "Precision (Yes)"),
        ("f1_yes", "F1 (Yes)"),
        ("val_pr_auc", "Val PR-AUC"),
    ]
    labels = df["variant"].tolist()
    x = np.arange(len(labels))
    width = 0.16

    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    for i, (col, title) in enumerate(metrics):
        offset = (i - 2.0) * width
        bars = ax.bar(x + offset, df[col].to_numpy(), width, label=title)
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
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Validation Score (threshold = 0.50)")
    ax.set_title("Class-Imbalance Ablation on Reference MLP [64, 32] (Validation)")
    ax.legend(ncol=5, loc="upper center", fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def run_imbalance_ablation(
    author: str | None = None,
    seed: int = 42,
    save_outputs: bool = True,
) -> pd.DataFrame:
    """Train three reference MLPs (none / class weights / oversampling) on train/val."""
    data_cfg = load_data_config()
    d = prepare_data(data_cfg, save=False)
    ov_seed = int(data_cfg.get("imbalance", {}).get("oversample_seed", seed))

    X_ov, y_ov = oversample_minority(d.X_train, d.y_train, seed=ov_seed)
    variants = [
        ("no_handling", d.X_train, d.y_train, None),
        ("class_weights", d.X_train, d.y_train, get_class_weights(d.y_train)),
        ("oversampling", X_ov, y_ov, None),
    ]

    summary_rows = []
    for variant, X_tr, y_tr, cw in variants:
        cfg = dict(REFERENCE_CFG)
        cfg["seed"] = seed
        cfg["imbalance_strategy"] = variant
        cfg["use_class_weights"] = cw is not None

        set_seed(seed)
        model = build_mlp(
            X_tr.shape[1],
            hidden_units=cfg["hidden_units"],
            dropout=cfg["dropout"],
            activation=cfg["activation"],
            use_batchnorm=cfg["use_batchnorm"],
            initializer=cfg["initializer"],
            l2=cfg["l2"],
            name=f"mlp_imb_{variant}",
        )
        model.compile(
            optimizer=make_optimizer(cfg["optimizer"], cfg["learning_rate"]),
            loss="binary_crossentropy",
            metrics=[
                tf.keras.metrics.AUC(name="auc"),
                tf.keras.metrics.AUC(curve="PR", name="pr_auc"),
            ],
        )
        stop = tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=cfg["patience"], restore_best_weights=True
        )

        t0 = time.time()
        hist = model.fit(
            X_tr,
            y_tr,
            validation_data=(d.X_val, d.y_val),
            epochs=cfg["epochs"],
            batch_size=cfg["batch_size"],
            class_weight=cw,
            callbacks=[stop],
            verbose=0,
        )
        elapsed = time.time() - t0

        p_tr = model.predict(X_tr, batch_size=2048, verbose=0).ravel()
        p_val = model.predict(d.X_val, batch_size=2048, verbose=0).ravel()
        m = compute_imbalance_metrics(d.y_val, p_val, threshold=0.5)
        tr_auc = float(roc_auc_score(y_tr, p_tr))
        best = int(np.argmin(hist.history["val_loss"]))

        log_row = {
            "author": author or getpass.getuser(),
            "study": "ablation_imbalance",
            "model": cfg["model"],
            "hyperparameters": json.dumps(cfg),
            "seed": seed,
            "train_time_s": round(elapsed, 1),
            "params": int(model.count_params()),
            "epochs_run": len(hist.history["loss"]),
            "train_loss": round(float(hist.history["loss"][best]), 4),
            "val_loss": round(float(hist.history["val_loss"][best]), 4),
            "train_auc": round(tr_auc, 4),
            "val_auc": m["val_roc_auc"],
            "val_recall": m["recall_yes"],
            "val_precision": m["precision_yes"],
            "val_f1": m["f1_yes"],
            "notes": (
                f"val_pr_auc={m['val_pr_auc']:.4f} | "
                f"imbalance={variant} | recall_no={m['recall_no']:.4f}"
            ),
        }

        run_id = "DRY"
        if save_outputs:
            run_id = append_experiment_log(str(LOG_PATH), log_row)
            plot_curves(
                hist.history,
                run_id,
                f"{run_id} | ablation_imbalance={variant} | seed {seed}",
                tag=f"imbalance={variant}",
            )

        summary_rows.append({
            "run_id": run_id,
            "variant": variant,
            "train_rows": int(len(y_tr)),
            "epochs_run": len(hist.history["loss"]),
            "train_time_s": round(elapsed, 1),
            **m,
        })
        print(
            f"[{run_id}] imbalance={variant:<14} train_rows={len(y_tr):<6d} "
            f"recall_no={m['recall_no']:.4f} recall_yes={m['recall_yes']:.4f} "
            f"prec_yes={m['precision_yes']:.4f} f1_yes={m['f1_yes']:.4f} "
            f"val_ROC-AUC={m['val_roc_auc']:.4f} val_PR-AUC={m['val_pr_auc']:.4f}"
        )

    df = pd.DataFrame(summary_rows)
    if save_outputs:
        EXP_DIR.mkdir(parents=True, exist_ok=True)
        out_csv = EXP_DIR / "imbalance_mlp_ablation.csv"
        df.to_csv(out_csv, index=False)
        out_png = plot_imbalance_ablation(df, CURVE_DIR / "ablation_imbalance.png")
        print(f"[*] Saved MLP imbalance ablation table -> {out_csv}")
        print(f"[*] Saved MLP imbalance ablation plot  -> {out_png}")
    return df


def main() -> None:
    """Command-line entry point."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--author", default=None, help="author name recorded in experiment_log.csv")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    run_imbalance_ablation(author=args.author, seed=args.seed, save_outputs=True)


if __name__ == "__main__":
    main()
