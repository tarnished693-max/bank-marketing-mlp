"""Training loop, callbacks, experiment logging and one-factor-at-a-time studies.

Unified training entry point supporting both named architectures
(``model_a``, ``model_b``, ``model_c``) and flexible ``build_mlp`` configs,
plus one-factor-at-a-time tuning sweeps (``--study``).

Usage
-----
Train a configured model (single seed or multi-seed)::

    python -m src.train --config configs/model_a.yaml --save-model
    python -m src.train --config configs/model_c.yaml --seeds 42 7 123

One-factor-at-a-time study from the fixed reference configuration::

    python -m src.train --config configs/baseline.yaml --study lr
    python -m src.train --config configs/baseline.yaml --study all

Every run is appended to ``experiments/experiment_log.csv`` using the shared
18-column schema in :mod:`src.experiment_tracker`, and learning curves are
saved to ``experiments/curves/``. Only the training and validation splits are
touched here; the test set is never used by this file.
"""
from __future__ import annotations

import argparse
import copy
import getpass
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
import yaml
from sklearn.metrics import (average_precision_score, f1_score,
                             precision_score, recall_score, roc_auc_score)

from src.experiment_tracker import log_run as append_experiment_log

ROOT = Path(__file__).resolve().parent.parent
LOG_PATH = ROOT / "experiments" / "experiment_log.csv"
CURVE_DIR = ROOT / "experiments" / "curves"
MODELS_DIR = ROOT / "models"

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


def get_data(cfg: dict, seed: int, save_preprocessor: bool = False):
    """Return preprocessed ``(X_train, y_train, X_val, y_val, class_weight)``.

    Delegates to ``src.data.prepare_data`` (Data Engineer's module) so that
    preprocessing is never duplicated here. The test split is never returned.
    """
    from src import data as data_module

    data_cfg = data_module.load_config()
    if cfg.get("data_path"):
        data_cfg["paths"]["raw_csv"] = cfg["data_path"]
    d = data_module.prepare_data(data_cfg, save=save_preprocessor)
    use_cw = cfg.get("use_class_weight", cfg.get("use_class_weights", True))
    cw = d.class_weights if use_cw else None
    return d.X_train, d.y_train, d.X_val, d.y_val, cw


def build_model(cfg: dict, input_dim: int) -> tf.keras.Model:
    """Build a Keras MLP using ``src.models``.

    Supports named architectures (``model_a``, ``model_b``, ``model_c``) as
    well as generic ``build_mlp`` hyperparameter configs (e.g. for sweeps).
    """
    from src import models as models_module

    arch = str(cfg.get("architecture", "mlp")).lower()
    if arch == "model_a":
        return models_module.build_model_a(input_dim)
    if arch == "model_b":
        overrides = {
            k: cfg[k]
            for k in ("hidden_units", "dropout", "activation", "use_batchnorm", "initializer", "l2")
            if k in cfg
        }
        return models_module.build_model_b(input_dim, **overrides)
    if arch == "model_c":
        overrides = {
            k: cfg[k]
            for k in ("hidden_units", "dropout", "activation", "use_batchnorm", "initializer", "l2")
            if k in cfg
        }
        return models_module.build_model_c(input_dim, best_config=overrides or None)

    return models_module.build_mlp(
        input_dim=input_dim,
        hidden_units=cfg["hidden_units"],
        dropout=cfg.get("dropout", 0.3),
        activation=cfg.get("activation", "relu"),
        use_batchnorm=cfg.get("use_batchnorm", False),
        initializer=cfg.get("initializer", "he_normal"),
        l2=cfg.get("l2", 0.0),
        name=cfg.get("model_name", "mlp"),
    )


def make_optimizer(name: str, lr: float) -> tf.keras.optimizers.Optimizer:
    """Create one of the three optimizers compared in the project."""
    name = name.lower()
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
    """Positive-class and ranking metrics (the project's primary metrics)."""
    y_true = np.asarray(y_true).ravel()
    prob = np.asarray(prob).ravel()
    pred = (prob >= threshold).astype(int)
    return {
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "pr_auc": float(average_precision_score(y_true, prob)),
        "roc_auc": float(roc_auc_score(y_true, prob)),
    }


def plot_curves(history: dict, run_id: str, title: str, tag: str = "") -> Path:
    """Save training vs validation Loss, ROC-AUC, and PR-AUC learning curves."""
    CURVE_DIR.mkdir(parents=True, exist_ok=True)
    panels = [("loss", "Loss (Binary Cross-Entropy)")]
    if "auc" in history:
        panels.append(("auc", "ROC-AUC"))
    if "pr_auc" in history:
        panels.append(("pr_auc", "PR-AUC"))

    fig, axes = plt.subplots(1, len(panels), figsize=(4.6 * len(panels), 3.6))
    if len(panels) == 1:
        axes = [axes]
    for ax, (key, label) in zip(axes, panels):
        ax.plot(history[key], label="train")
        if f"val_{key}" in history:
            ax.plot(history[f"val_{key}"], label="validation")
        ax.set(title=label, xlabel="epoch", ylabel=key)
        ax.legend()
        ax.grid(alpha=0.3)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    suffix = f"_{tag}" if tag else ""
    path = CURVE_DIR / f"{run_id}{suffix}.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def plot_study(study: str, factor: str, results: list) -> Path:
    """Bar chart of validation F1 / PR-AUC (mean over seeds) for one study."""
    CURVE_DIR.mkdir(parents=True, exist_ok=True)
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
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    slug_map = {
        "lr": "learning_rate",
        "batch": "batch_size",
        "optimizer": "optimizer",
        "depth": "architecture_depth",
    }
    path = CURVE_DIR / f"sweep_{slug_map.get(study, study)}.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def train_one(
    cfg: dict,
    seed: int,
    study: str | None = None,
    factor: str = "",
    factor_value="",
    author: str | None = None,
    data=None,
    save_model: bool = False,
) -> dict:
    """Train one configuration, log to the shared CSV, plot curves, return metrics.

    Model selection uses validation data only: early stopping monitors
    ``val_loss`` and restores the best weights.
    """
    set_seed(seed)
    X_tr, y_tr, X_val, y_val, class_weight = data or get_data(
        cfg, seed, save_preprocessor=save_model
    )

    model = build_model(cfg, X_tr.shape[1])
    model.compile(
        optimizer=make_optimizer(cfg["optimizer"], float(cfg["learning_rate"])),
        loss="binary_crossentropy",
        metrics=[
            tf.keras.metrics.AUC(name="auc"),
            tf.keras.metrics.AUC(curve="PR", name="pr_auc"),
        ],
    )
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=int(cfg.get("patience", 8)),
            restore_best_weights=True,
        )
    ]

    start = time.time()
    hist = model.fit(
        X_tr,
        y_tr,
        validation_data=(X_val, y_val),
        epochs=int(cfg.get("epochs", 100)),
        batch_size=int(cfg["batch_size"]),
        class_weight=class_weight,
        callbacks=callbacks,
        verbose=0,
    )
    elapsed = time.time() - start

    p_tr = model.predict(X_tr, batch_size=2048, verbose=0).ravel()
    p_val = model.predict(X_val, batch_size=2048, verbose=0).ravel()
    tr, val = binary_metrics(y_tr, p_tr), binary_metrics(y_val, p_val)
    best = int(np.argmin(hist.history["val_loss"]))

    study_name = study or cfg.get("study", "single")
    model_name = cfg.get("model_name", cfg.get("architecture", "mlp"))
    hyper_keys = (
        "architecture", "hidden_units", "dropout", "activation",
        "use_batchnorm", "initializer", "l2", "optimizer",
        "learning_rate", "batch_size", "epochs", "patience",
        "use_class_weight", "use_class_weights",
    )
    hyper = {k: cfg[k] for k in hyper_keys if k in cfg}

    note_parts = [f"val_pr_auc={val['pr_auc']:.4f}"]
    if factor:
        note_parts.append(f"{factor}={factor_value}")

    row = {
        "author": author or getpass.getuser(),
        "study": study_name,
        "model": model_name,
        "hyperparameters": json.dumps(hyper),
        "seed": seed,
        "train_time_s": round(elapsed, 1),
        "params": int(model.count_params()),
        "epochs_run": len(hist.history["loss"]),
        "train_loss": round(float(hist.history["loss"][best]), 4),
        "val_loss": round(float(hist.history["val_loss"][best]), 4),
        "train_auc": round(float(tr["roc_auc"]), 4),
        "val_auc": round(float(val["roc_auc"]), 4),
        "val_recall": round(float(val["recall"]), 4),
        "val_precision": round(float(val["precision"]), 4),
        "val_f1": round(float(val["f1"]), 4),
        "notes": " | ".join(note_parts),
    }
    run_id = append_experiment_log(str(LOG_PATH), row)
    row["run_id"] = run_id
    # Also return extended metrics in memory for studies/callers without altering CSV schema
    row["val_pr_auc"] = round(float(val["pr_auc"]), 4)
    row["train_f1"] = round(float(tr["f1"]), 4)

    tag = (
        f"{factor}={factor_value}".replace(" ", "")
        if factor
        else f"{model_name}_seed{seed}"
    )
    title = (
        f"{run_id} | {study_name} {factor}={factor_value} | seed {seed}"
        if factor
        else f"{run_id} | {model_name} | seed {seed}"
    )
    plot_curves(hist.history, run_id, title, tag=tag)

    if save_model:
        save_rel = cfg.get("save_path", f"models/{model_name}.keras")
        save_path = Path(save_rel)
        if not save_path.is_absolute():
            save_path = ROOT / save_path
        save_path.parent.mkdir(parents=True, exist_ok=True)
        model.save(save_path)
        row["model_path"] = str(save_path)
        print(f"    Saved model -> {save_path}")

    print(
        f"[{run_id}] {model_name} ({study_name}) seed={seed} params={row['params']} "
        f"val_AUC={row['val_auc']} val_PR-AUC={row['val_pr_auc']} "
        f"val_F1={row['val_f1']} val_Recall={row['val_recall']} "
        f"epochs={row['epochs_run']} time={row['train_time_s']}s"
    )
    return row


def run_study(cfg: dict, study: str, seeds: list[int], author: str | None) -> list[dict]:
    """Vary one factor of the reference config; everything else stays fixed."""
    factor, values = STUDIES[study]
    results = []
    all_rows = []
    data = get_data(cfg, seeds[0], save_preprocessor=False)
    for value in values:
        run_cfg = copy.deepcopy(cfg)
        run_cfg[factor] = value
        shown = json.dumps(value) if isinstance(value, list) else value
        rows = [
            train_one(run_cfg, s, study=study, factor=factor, factor_value=shown,
                      author=author, data=data)
            for s in seeds
        ]
        all_rows.extend(rows)
        mean = {
            k: float(np.mean([r[k] for r in rows]))
            for k in ("val_f1", "val_pr_auc")
        }
        results.append((shown, mean))
    plot_study(study, factor, results)
    return all_rows


def main() -> None:
    """Command-line entry point."""
    ap = argparse.ArgumentParser(description="Train MLPs and run tuning studies.")
    ap.add_argument("--config", required=True, help="YAML experiment configuration")
    ap.add_argument("--seed", type=int, default=None, help="override the config seed")
    ap.add_argument("--seeds", type=int, nargs="+", default=None,
                    help="run multiple seeds and report mean +/- std")
    ap.add_argument("--study", choices=[*STUDIES, "all"], default=None,
                    help="run a one-factor-at-a-time study instead of a single run")
    ap.add_argument("--author", default=None, help="name written to the log")
    ap.add_argument("--save-model", action="store_true",
                    help="save trained Keras model and fitted preprocessor to models/")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.seeds is not None:
        seeds = list(args.seeds)
    elif args.seed is not None:
        seeds = [args.seed]
    else:
        seeds = [int(cfg.get("seed", 42))]

    if args.study is None:
        rows = []
        data = get_data(cfg, seeds[0], save_preprocessor=args.save_model)
        for s in seeds:
            save_flag = args.save_model and (s == seeds[-1])
            rows.append(train_one(cfg, s, author=args.author, data=data, save_model=save_flag))
        if len(rows) > 1:
            print("\nMulti-seed Validation Summary (mean +/- std):")
            for metric in ("val_auc", "val_pr_auc", "val_f1", "val_recall", "val_precision"):
                vals = [r[metric] for r in rows]
                print(f"  {metric:<14}: {np.mean(vals):.4f} +/- {np.std(vals, ddof=1):.4f}")
        return

    names = list(STUDIES) if args.study == "all" else [args.study]
    for name in names:
        run_study(cfg, name, seeds, args.author)


if __name__ == "__main__":
    main()
