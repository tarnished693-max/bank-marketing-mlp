"""Training loop, callbacks, experiment logging and one-factor-at-a-time studies.

Owner: Ahmed Abdelsalam (Role 5, Experimentation Engineer).

Usage
-----
Single run::

    python -m src.train --config configs/baseline.yaml [--seed 123]

One-factor-at-a-time study from the fixed reference configuration::

    python -m src.train --config configs/baseline.yaml --study lr
    python -m src.train --config configs/baseline.yaml --study all

Every run is appended to ``experiments/experiment_log.csv`` and its learning
curves are saved to ``experiments/curves/<run_id>.png``. Only the training and
validation splits are touched here; the test set is never used by this file.
"""
from __future__ import annotations

import argparse
import copy
import csv
import getpass
import json
import time
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
import yaml
from sklearn.metrics import (average_precision_score, f1_score,
                             precision_score, recall_score, roc_auc_score)

ROOT = Path(__file__).resolve().parent.parent
LOG_PATH = ROOT / "experiments" / "experiment_log.csv"
CURVE_DIR = ROOT / "experiments" / "curves"

LOG_COLUMNS = [
    "run_id", "date", "author", "study", "factor", "factor_value", "model",
    "hyperparameters", "seed", "train_time_s", "n_params", "epochs_run",
    "train_loss", "val_loss", "train_f1", "val_f1", "val_precision",
    "val_recall", "val_pr_auc", "val_roc_auc",
]

# One factor at a time: each study varies exactly one key of the reference config.
STUDIES = {
    "lr": ("learning_rate", [1e-4, 1e-3, 1e-2]),
    "batch": ("batch_size", [64, 256, 1024]),
    "optimizer": ("optimizer", ["sgd", "sgd_momentum", "adam"]),
    "depth": ("hidden_units", [[64], [64, 32], [128, 64, 32]]),
}


# --------------------------------------------------------------------------- #
# Config, seeds, data and model adapters
# --------------------------------------------------------------------------- #
def load_config(path: str | Path) -> dict:
    """Read a YAML experiment configuration."""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    """Fix Python, NumPy and TensorFlow randomness for reproducibility."""
    tf.keras.utils.set_random_seed(seed)


def get_data(cfg: dict, seed: int):
    """Return preprocessed (X_train, y_train, X_val, y_val, class_weight).

    Delegates to ``src.data.load_splits`` (Data Engineer's module) so that
    preprocessing is never duplicated here. Expected contract::

        load_splits(csv_path, seed) -> dict with keys
            X_train, y_train, X_val, y_val, class_weight
        (X_test / y_test may also be present; they are ignored here.)
    """
    from src import data as data_module

    out = data_module.load_splits(str(ROOT / cfg["data_path"]), seed)
    cw = out.get("class_weight") if cfg.get("use_class_weight", True) else None
    return out["X_train"], out["y_train"], out["X_val"], out["y_val"], cw


def build_model(cfg: dict, input_dim: int) -> tf.keras.Model:
    """Build the MLP via ``src.models.build_mlp`` (Model Architect's module).

    Expected contract::

        build_mlp(input_dim, hidden_units, dropout, activation, l2) -> keras.Model
        (uncompiled, single sigmoid output unit)
    """
    from src import models as models_module

    return models_module.build_mlp(
        input_dim=input_dim,
        hidden_units=cfg["hidden_units"],
        dropout=cfg["dropout"],
        activation=cfg.get("activation", "relu"),
        l2=cfg.get("l2", 0.0),
    )


def make_optimizer(name: str, lr: float) -> tf.keras.optimizers.Optimizer:
    """Create one of the three optimizers compared in the project."""
    if name == "sgd":
        return tf.keras.optimizers.SGD(learning_rate=lr)
    if name == "sgd_momentum":
        return tf.keras.optimizers.SGD(learning_rate=lr, momentum=0.9)
    if name == "adam":
        return tf.keras.optimizers.Adam(learning_rate=lr)
    raise ValueError(f"Unknown optimizer: {name}")


# --------------------------------------------------------------------------- #
# Metrics, logging and plots
# --------------------------------------------------------------------------- #
def binary_metrics(y_true, prob, threshold: float = 0.5) -> dict:
    """Positive-class metrics (the project's primary metrics)."""
    y_true = np.asarray(y_true).ravel()
    prob = np.asarray(prob).ravel()
    pred = (prob >= threshold).astype(int)
    return {
        "f1": f1_score(y_true, pred, zero_division=0),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "pr_auc": average_precision_score(y_true, prob),
        "roc_auc": roc_auc_score(y_true, prob),
    }


def next_run_id() -> str:
    """Sequential run ID based on the number of rows already logged."""
    n = 0
    if LOG_PATH.exists():
        with open(LOG_PATH, "r", encoding="utf-8") as f:
            n = max(sum(1 for _ in f) - 1, 0)
    return f"run_{n + 1:03d}"


def log_run(row: dict) -> None:
    """Append one run to the experiment CSV, creating it with a header if needed."""
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    new_file = not LOG_PATH.exists()
    with open(LOG_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_COLUMNS)
        if new_file:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in LOG_COLUMNS})


def plot_curves(history: dict, run_id: str, title: str) -> Path:
    """Save training vs validation loss (left) and PR-AUC (right) curves."""
    CURVE_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    axes[0].plot(history["loss"], label="train")
    axes[0].plot(history["val_loss"], label="validation")
    axes[0].set(title="Loss", xlabel="epoch", ylabel="binary cross-entropy")
    axes[0].legend()
    if "pr_auc" in history:
        axes[1].plot(history["pr_auc"], label="train")
        axes[1].plot(history["val_pr_auc"], label="validation")
        axes[1].set(title="PR-AUC", xlabel="epoch")
        axes[1].legend()
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    path = CURVE_DIR / f"{run_id}.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_study(study: str, factor: str, results: list) -> Path:
    """Bar chart of validation F1 / PR-AUC (mean over seeds) for one study."""
    labels = [str(v) for v, _ in results]
    f1 = [m["val_f1"] for _, m in results]
    pr = [m["val_pr_auc"] for _, m in results]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.bar(x - 0.2, f1, 0.4, label="val F1")
    ax.bar(x + 0.2, pr, 0.4, label="val PR-AUC")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set(title=f"Study: {factor}", xlabel=factor, ylim=(0, 1))
    ax.legend()
    fig.tight_layout()
    path = CURVE_DIR / f"study_{study}.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def train_one(cfg: dict, seed: int, study: str = "single", factor: str = "",
              factor_value="", author: str | None = None, data=None) -> dict:
    """Train one configuration, log it, plot curves and return its metrics.

    Model selection uses validation data only: early stopping monitors
    ``val_loss`` and restores the best weights.
    """
    set_seed(seed)
    X_tr, y_tr, X_val, y_val, class_weight = data or get_data(cfg, seed)

    model = build_model(cfg, X_tr.shape[1])
    model.compile(
        optimizer=make_optimizer(cfg["optimizer"], cfg["learning_rate"]),
        loss="binary_crossentropy",
        metrics=[tf.keras.metrics.AUC(curve="PR", name="pr_auc")],
    )
    callbacks = [tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=cfg.get("patience", 8),
        restore_best_weights=True)]

    start = time.time()
    hist = model.fit(
        X_tr, y_tr, validation_data=(X_val, y_val),
        epochs=cfg.get("epochs", 100), batch_size=cfg["batch_size"],
        class_weight=class_weight, callbacks=callbacks, verbose=0)
    elapsed = time.time() - start

    p_tr = model.predict(X_tr, batch_size=2048, verbose=0)
    p_val = model.predict(X_val, batch_size=2048, verbose=0)
    tr, val = binary_metrics(y_tr, p_tr), binary_metrics(y_val, p_val)
    best = int(np.argmin(hist.history["val_loss"]))

    run_id = next_run_id()
    hyper = {k: cfg[k] for k in ("hidden_units", "dropout", "activation",
                                 "optimizer", "learning_rate", "batch_size",
                                 "use_class_weight") if k in cfg}
    row = {
        "run_id": run_id, "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "author": author or getpass.getuser(), "study": study,
        "factor": factor, "factor_value": factor_value,
        "model": cfg.get("model_name", "MLP"),
        "hyperparameters": json.dumps(hyper), "seed": seed,
        "train_time_s": round(elapsed, 1), "n_params": model.count_params(),
        "epochs_run": len(hist.history["loss"]),
        "train_loss": round(hist.history["loss"][best], 4),
        "val_loss": round(hist.history["val_loss"][best], 4),
        "train_f1": round(tr["f1"], 4), "val_f1": round(val["f1"], 4),
        "val_precision": round(val["precision"], 4),
        "val_recall": round(val["recall"], 4),
        "val_pr_auc": round(val["pr_auc"], 4),
        "val_roc_auc": round(val["roc_auc"], 4),
    }
    log_run(row)
    plot_curves(hist.history, run_id,
                f"{run_id} | {study} {factor}={factor_value} | seed {seed}")
    print(f"[{run_id}] {study} {factor}={factor_value} seed={seed} "
          f"val_F1={row['val_f1']} val_PR-AUC={row['val_pr_auc']} "
          f"epochs={row['epochs_run']} time={row['train_time_s']}s")
    return row


def run_study(cfg: dict, study: str, seeds: list, author: str | None) -> None:
    """Vary one factor of the reference config; everything else stays fixed."""
    factor, values = STUDIES[study]
    results = []
    for value in values:
        run_cfg = copy.deepcopy(cfg)
        run_cfg[factor] = value
        shown = json.dumps(value) if isinstance(value, list) else value
        rows = [train_one(run_cfg, s, study, factor, shown, author) for s in seeds]
        mean = {k: float(np.mean([r[k] for r in rows]))
                for k in ("val_f1", "val_pr_auc")}
        results.append((shown, mean))
    plot_study(study, factor, results)


def main() -> None:
    """Command-line entry point."""
    ap = argparse.ArgumentParser(description="Train MLPs and run tuning studies.")
    ap.add_argument("--config", required=True, help="YAML reference configuration")
    ap.add_argument("--seed", type=int, default=None, help="override the config seed")
    ap.add_argument("--study", choices=[*STUDIES, "all"], default=None,
                    help="run a one-factor-at-a-time study instead of a single run")
    ap.add_argument("--author", default=None, help="name written to the log")
    args = ap.parse_args()

    cfg = load_config(args.config)
    seed = args.seed if args.seed is not None else cfg.get("seed", 42)
    if args.study is None:
        train_one(cfg, seed, author=args.author)
        return
    names = list(STUDIES) if args.study == "all" else [args.study]
    for name in names:
        run_study(cfg, name, [seed], args.author)


if __name__ == "__main__":
    main()
