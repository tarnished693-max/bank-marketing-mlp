"""Validation-only 3-seed stability study and final model selection.

Evaluates candidate MLP architectures (Model A, Model B, Model C) across
multiple random seeds (default: ``42, 7, 123``) strictly on the **validation
split** — the held-out test set is never loaded or touched here.

Outputs:
  * Appends every run to ``experiments/experiment_log.csv`` using the shared
    18-column schema in :mod:`src.experiment_tracker`.
  * Aggregates ``mean +/- std`` across seeds and selects the winning model
    strictly by highest mean validation PR-AUC (tie-breaking on validation F1
    and ROC-AUC).
  * Saves the winning model to ``models/final_mlp.keras``, its validation-tuned
    F1 decision threshold to ``models/threshold.json``, its reproducible config
    to ``configs/final_model.yaml``, summary tables to
    ``experiments/final_3seed_val_summary.csv`` and
    ``experiments/final_3seed_runs.csv``, and a mean +/- std comparison plot to
    ``experiments/curves/multiseed_stability_comparison.png``.

Usage::

    python -m src.select_final_model
    python -m src.select_final_model --seeds 42 7 123
"""
from __future__ import annotations

import argparse
import getpass
import json
import time
from pathlib import Path
from typing import Dict, List, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
import yaml

from src import evaluate as ev
from src.experiment_tracker import log_run as append_experiment_log
from src.train import (
    CURVE_DIR,
    LOG_PATH,
    MODELS_DIR,
    ROOT,
    binary_metrics,
    build_model,
    get_data,
    load_config,
    make_optimizer,
    plot_curves,
    set_seed,
)

CONFIGS_DIR = ROOT / "configs"
EXP_DIR = ROOT / "experiments"

CANDIDATE_CONFIGS = [
    ("model_a", "Model A (Shallow MLP)", CONFIGS_DIR / "model_a.yaml"),
    ("model_b", "Model B (Deeper MLP)", CONFIGS_DIR / "model_b.yaml"),
    ("model_c", "Model C (Tuned MLP)", CONFIGS_DIR / "model_c.yaml"),
]


def aggregate_seed_runs(runs_df: pd.DataFrame) -> pd.DataFrame:
    """Compute mean and sample std across seeds for each candidate model."""
    metrics = [
        "val_f1",
        "val_f1_tuned",
        "val_recall",
        "val_precision",
        "val_roc_auc",
        "val_pr_auc",
        "best_val_thr",
        "epochs_run",
        "train_time_s",
    ]
    rows = []
    for (slug, label), grp in runs_df.groupby(["model_slug", "model_label"], sort=False):
        rec: Dict[str, object] = {
            "model_slug": slug,
            "model_label": label,
            "params": int(grp["params"].iloc[0]),
            "n_seeds": int(len(grp)),
            "seeds": ",".join(str(s) for s in grp["seed"].tolist()),
        }
        for col in metrics:
            vals = grp[col].to_numpy(dtype=float)
            rec[f"{col}_mean"] = round(float(np.mean(vals)), 4)
            rec[f"{col}_std"] = round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 4)
        rows.append(rec)

    summary = pd.DataFrame(rows)
    summary = summary.sort_values(
        by=["val_pr_auc_mean", "val_f1_mean", "val_roc_auc_mean"],
        ascending=False,
    ).reset_index(drop=True)
    return summary


def plot_3seed_stability(summary: pd.DataFrame, out_path: Path) -> Path:
    """Plot mean +/- std validation metrics across seeds for Models A, B, and C."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    order = ["model_a", "model_b", "model_c"]
    df = summary.set_index("model_slug").reindex([m for m in order if m in set(summary["model_slug"])]).reset_index()

    metrics = [
        ("val_f1", "Val F1 (thr=0.50)"),
        ("val_f1_tuned", "Val F1 (tuned thr)"),
        ("val_roc_auc", "Val ROC-AUC"),
        ("val_pr_auc", "Val PR-AUC"),
    ]
    x = np.arange(len(df))
    width = 0.19

    fig, ax = plt.subplots(figsize=(9.8, 4.5))
    for i, (m, label) in enumerate(metrics):
        means = df[f"{m}_mean"].to_numpy()
        stds = df[f"{m}_std"].to_numpy()
        offset = (i - 1.5) * width
        bars = ax.bar(x + offset, means, width, yerr=stds, capsize=3, label=label)
        for bar, mean, std in zip(bars, means, stds):
            ax.annotate(
                f"{mean:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, mean + std),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(df["model_label"].tolist())
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Validation Score (mean +/- std over 3 seeds)")
    ax.set_title("Multi-Seed Validation Stability: Models A, B, and C")
    ax.legend(ncol=4, loc="upper left", fontsize=8.5)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def run_3seed_selection(
    seeds: Sequence[int] = (42, 7, 123),
    author: str | None = None,
    save_artifacts: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Train Models A/B/C across ``seeds`` on train/val and freeze the best candidate.

    Returns ``(summary_df, runs_df, selection_info)``.
    """
    ref_cfg = load_config(CANDIDATE_CONFIGS[0][2])
    data = get_data(ref_cfg, seeds[0], save_preprocessor=save_artifacts)
    X_tr, y_tr, X_val, y_val, class_weight = data

    runs: List[dict] = []
    # Keep track of the trained Keras model with the highest val PR-AUC per candidate
    best_model_per_slug: Dict[str, tuple[float, int, float, tf.keras.Model, dict]] = {}

    for slug, label, cfg_path in CANDIDATE_CONFIGS:
        cfg = load_config(cfg_path)
        for seed in seeds:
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
            callbacks = [
                tf.keras.callbacks.EarlyStopping(
                    monitor="val_loss",
                    patience=int(cfg.get("patience", 8)),
                    restore_best_weights=True,
                )
            ]

            t0 = time.time()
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
            elapsed = time.time() - t0

            p_tr = model.predict(X_tr, batch_size=2048, verbose=0).ravel()
            p_val = model.predict(X_val, batch_size=2048, verbose=0).ravel()
            tr_m = binary_metrics(y_tr, p_tr, threshold=0.5)
            val_m = binary_metrics(y_val, p_val, threshold=0.5)
            thr = ev.best_threshold(y_val, p_val, metric="f1")
            val_tuned = binary_metrics(y_val, p_val, threshold=thr)
            best_ep = int(np.argmin(hist.history["val_loss"]))

            hyper_keys = (
                "architecture", "hidden_units", "dropout", "activation",
                "use_batchnorm", "initializer", "l2", "optimizer",
                "learning_rate", "batch_size", "epochs", "patience",
                "use_class_weight",
            )
            hyper = {k: cfg[k] for k in hyper_keys if k in cfg}
            log_row = {
                "author": author or getpass.getuser(),
                "study": "week12_3seed",
                "model": slug,
                "hyperparameters": json.dumps(hyper),
                "seed": int(seed),
                "train_time_s": round(elapsed, 1),
                "params": int(model.count_params()),
                "epochs_run": len(hist.history["loss"]),
                "train_loss": round(float(hist.history["loss"][best_ep]), 4),
                "val_loss": round(float(hist.history["val_loss"][best_ep]), 4),
                "train_auc": round(float(tr_m["roc_auc"]), 4),
                "val_auc": round(float(val_m["roc_auc"]), 4),
                "val_recall": round(float(val_m["recall"]), 4),
                "val_precision": round(float(val_m["precision"]), 4),
                "val_f1": round(float(val_m["f1"]), 4),
                "notes": f"val_pr_auc={val_m['pr_auc']:.4f} | thr_f1={thr:.4f} | val_f1_tuned={val_tuned['f1']:.4f}",
            }
            run_id = append_experiment_log(str(LOG_PATH), log_row)
            plot_curves(
                hist.history,
                run_id,
                f"{run_id} | week12_3seed {slug} | seed {seed}",
                tag=f"{slug}_seed{seed}",
            )

            run_record = {
                "run_id": run_id,
                "model_slug": slug,
                "model_label": label,
                "seed": int(seed),
                "params": int(model.count_params()),
                "epochs_run": len(hist.history["loss"]),
                "train_time_s": round(elapsed, 1),
                "val_loss": round(float(hist.history["val_loss"][best_ep]), 4),
                "val_roc_auc": round(float(val_m["roc_auc"]), 4),
                "val_pr_auc": round(float(val_m["pr_auc"]), 4),
                "val_precision": round(float(val_m["precision"]), 4),
                "val_recall": round(float(val_m["recall"]), 4),
                "val_f1": round(float(val_m["f1"]), 4),
                "best_val_thr": round(float(thr), 4),
                "val_f1_tuned": round(float(val_tuned["f1"]), 4),
                "val_recall_tuned": round(float(val_tuned["recall"]), 4),
            }
            runs.append(run_record)
            print(
                f"[{run_id}] {slug} seed={seed:<3d} "
                f"val_ROC-AUC={run_record['val_roc_auc']:.4f} "
                f"val_PR-AUC={run_record['val_pr_auc']:.4f} "
                f"val_F1={run_record['val_f1']:.4f} "
                f"val_F1(tuned)={run_record['val_f1_tuned']:.4f} "
                f"(thr={run_record['best_val_thr']:.2f})"
            )

            prev = best_model_per_slug.get(slug)
            if prev is None or val_m["pr_auc"] > prev[0]:
                best_model_per_slug[slug] = (val_m["pr_auc"], int(seed), float(thr), model, cfg)

    runs_df = pd.DataFrame(runs)
    summary_df = aggregate_seed_runs(runs_df)
    winner_row = summary_df.iloc[0]
    winner_slug = str(winner_row["model_slug"])
    best_pr_auc, best_seed, best_thr, winner_model, winner_cfg = best_model_per_slug[winner_slug]

    selection_info = {
        "selected_model": winner_slug,
        "selected_label": str(winner_row["model_label"]),
        "selection_criterion": "highest mean validation PR-AUC over 3 seeds (test set untouched)",
        "seeds": [int(s) for s in seeds],
        "best_seed": int(best_seed),
        "val_pr_auc_mean": float(winner_row["val_pr_auc_mean"]),
        "val_pr_auc_std": float(winner_row["val_pr_auc_std"]),
        "val_roc_auc_mean": float(winner_row["val_roc_auc_mean"]),
        "val_roc_auc_std": float(winner_row["val_roc_auc_std"]),
        "val_f1_mean": float(winner_row["val_f1_mean"]),
        "val_f1_std": float(winner_row["val_f1_std"]),
        "val_f1_tuned_mean": float(winner_row["val_f1_tuned_mean"]),
        "val_f1_tuned_std": float(winner_row["val_f1_tuned_std"]),
        "threshold": round(float(best_thr), 4),
    }

    if save_artifacts:
        EXP_DIR.mkdir(parents=True, exist_ok=True)
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        runs_df.to_csv(EXP_DIR / "final_3seed_runs.csv", index=False)
        summary_df.to_csv(EXP_DIR / "final_3seed_val_summary.csv", index=False)
        plot_3seed_stability(summary_df, CURVE_DIR / "multiseed_stability_comparison.png")

        # Save winning candidate model and validation-tuned threshold for predict.py & demo.py
        final_model_path = MODELS_DIR / "final_mlp.keras"
        winner_model.save(final_model_path)
        (MODELS_DIR / "threshold.json").write_text(
            json.dumps(
                {
                    "threshold": round(float(best_thr), 4),
                    "model": winner_slug,
                    "seed": int(best_seed),
                    "criterion": "max_val_f1",
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        (EXP_DIR / "final_selection.json").write_text(
            json.dumps(selection_info, indent=2),
            encoding="utf-8",
        )

        # Save reproducible YAML config for the winning architecture
        final_cfg = dict(winner_cfg)
        final_cfg["model_name"] = "final_mlp"
        final_cfg["study"] = "final_3seed"
        final_cfg["seed"] = int(best_seed)
        final_cfg["save_path"] = "models/final_mlp.keras"
        with open(CONFIGS_DIR / "final_model.yaml", "w", encoding="utf-8") as fh:
            fh.write(
                f"# Selected Final Model ({winner_row['model_label']}) — chosen strictly on 3-seed validation\n"
            )
            yaml.safe_dump(final_cfg, fh, sort_keys=False)

        print(f"\n[*] Selected final candidate: {winner_row['model_label']} (best seed={best_seed})")
        print(f"    Saved model     -> {final_model_path}")
        print(f"    Saved threshold -> {MODELS_DIR / 'threshold.json'} (thr={best_thr:.4f})")
        print(f"    Saved config    -> {CONFIGS_DIR / 'final_model.yaml'}")
        print(f"    Saved summary   -> {EXP_DIR / 'final_3seed_val_summary.csv'}")
        print(f"    Saved plot      -> {CURVE_DIR / 'multiseed_stability_comparison.png'}")

    print("\n" + "=" * 86)
    print(" Multi-Seed Validation Summary (Mean +/- Std across 3 Seeds)")
    print("=" * 86)
    for _, r in summary_df.iterrows():
        print(
            f"{r['model_label']:<24} | params={r['params']:<6d} | "
            f"PR-AUC={r['val_pr_auc_mean']:.4f}+/-{r['val_pr_auc_std']:.4f} | "
            f"ROC-AUC={r['val_roc_auc_mean']:.4f}+/-{r['val_roc_auc_std']:.4f} | "
            f"F1={r['val_f1_mean']:.4f}+/-{r['val_f1_std']:.4f} | "
            f"F1(tuned)={r['val_f1_tuned_mean']:.4f}+/-{r['val_f1_tuned_std']:.4f}"
        )
    print("=" * 86)
    return summary_df, runs_df, selection_info


def main() -> None:
    """Command-line entry point for the 3-seed stability study."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 7, 123])
    ap.add_argument("--author", default=None)
    args = ap.parse_args()
    run_3seed_selection(seeds=args.seeds, author=args.author, save_artifacts=True)


if __name__ == "__main__":
    main()
