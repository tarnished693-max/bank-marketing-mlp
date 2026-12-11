"""Single-command reproducibility script for the frozen final model.

Reproduces the final model's held-out test metrics from scratch:
  1. Builds leak-free Train / Validation / Test splits and saves
     ``models/preprocessor.joblib`` via :mod:`src.data`.
  2. Trains the frozen final architecture defined in ``configs/final_model.yaml``
     (selected strictly on 3-seed validation in ``experiments/final_selection.json``)
     and saves ``models/final_mlp.keras``.
  3. Evaluates the frozen model and both baselines (Trivial Majority & Balanced
     Logistic Regression) ONCE on the held-out test split via :mod:`src.evaluate`,
     writing ``experiments/evaluation/test/`` and logging the access to
     ``experiments/test_access_log.txt``.

Usage::

    python -m src.reproduce
    python -m src.reproduce --skip-train    # evaluate existing models/final_mlp.keras
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import tensorflow as tf

from src import evaluate as ev
from src.train import MODELS_DIR, ROOT, build_model, get_data, load_config, make_optimizer, set_seed

FINAL_CONFIG = ROOT / "configs" / "final_model.yaml"
FINAL_MODEL_PATH = MODELS_DIR / "final_mlp.keras"


def train_final_model(config_path: Path = FINAL_CONFIG, out_path: Path = FINAL_MODEL_PATH) -> Path:
    """Train the frozen final model from YAML config on Train/Val only and save it."""
    cfg = load_config(config_path)
    seed = int(cfg["seed"])
    X_tr, y_tr, X_val, y_val, class_weight = get_data(cfg, seed=seed, save_preprocessor=True)

    set_seed(seed)
    model = build_model(cfg, X_tr.shape[1])
    model.compile(
        optimizer=make_optimizer(cfg["optimizer"], float(cfg["learning_rate"])),
        loss="binary_crossentropy",
        metrics=[
            tf.keras.metrics.AUC(name="auc"),
            tf.keras.metrics.AUC(curve="PR", name="pr_auc"),
        ],
    )
    stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=int(cfg.get("patience", 8)),
        restore_best_weights=True,
    )
    model.fit(
        X_tr,
        y_tr,
        validation_data=(X_val, y_val),
        epochs=int(cfg.get("epochs", 100)),
        batch_size=int(cfg["batch_size"]),
        class_weight=class_weight,
        callbacks=[stop],
        verbose=0,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(out_path)
    print(f"[*] Saved reproducible final model -> {out_path} ({model.count_params():,} params, seed={seed})")
    return out_path


def reproduce(config_path: Path = FINAL_CONFIG, skip_train: bool = False) -> dict:
    """Reproduce the frozen final model and its held-out test-set evaluation."""
    if not skip_train or not FINAL_MODEL_PATH.exists():
        train_final_model(config_path=config_path, out_path=FINAL_MODEL_PATH)

    metrics = ev.run(FINAL_MODEL_PATH, split="test", final=True, with_baselines=True)
    cols = ["accuracy", "precision_yes", "recall_yes", "f1_yes", "macro_f1", "roc_auc", "pr_auc", "fp", "fn"]
    print("\n" + "=" * 86)
    print(" Held-Out Test Set Evaluation (Final Frozen Model vs. Baselines)")
    print("=" * 86)
    print(pd.DataFrame(metrics).T[cols].round(4).to_string())
    print("=" * 86)
    return metrics


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=FINAL_CONFIG)
    ap.add_argument("--skip-train", action="store_true", help="reuse existing models/final_mlp.keras")
    args = ap.parse_args()
    reproduce(config_path=args.config, skip_train=args.skip_train)


if __name__ == "__main__":
    main()
