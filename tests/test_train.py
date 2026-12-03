"""Unit tests for the unified src/train.py pipeline and YAML configs."""
import csv
from pathlib import Path

import numpy as np
import pytest

from src import experiment_tracker as tracker
from src import train as tr

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("cfg_name", [
    "baseline.yaml",
    "model_a.yaml",
    "model_b.yaml",
    "model_c.yaml",
])
def test_yaml_configs_load_and_build(cfg_name):
    cfg = tr.load_config(ROOT / "configs" / cfg_name)
    model = tr.build_model(cfg, input_dim=51)
    assert model.output_shape == (None, 1)
    assert model.count_params() > 0


def test_make_optimizer_supports_all_three():
    for name in ("sgd", "sgd_momentum", "adam"):
        opt = tr.make_optimizer(name, 1e-3)
        assert opt is not None
    with pytest.raises(ValueError):
        tr.make_optimizer("rmsprop", 1e-3)


def test_train_one_uses_shared_csv_schema_and_saves_model(tmp_path, monkeypatch):
    monkeypatch.setattr(tr, "LOG_PATH", tmp_path / "experiment_log.csv")
    monkeypatch.setattr(tr, "CURVE_DIR", tmp_path / "curves")

    rng = np.random.default_rng(42)
    X_tr = rng.normal(size=(160, 12)).astype("float32")
    y_tr = (X_tr[:, 0] > 0.8).astype("int32")
    X_val = rng.normal(size=(40, 12)).astype("float32")
    y_val = (X_val[:, 0] > 0.8).astype("int32")
    cw = {0: 0.6, 1: 2.5}

    save_path = tmp_path / "model_a.keras"
    cfg = {
        "model_name": "model_a",
        "architecture": "model_a",
        "study": "unit_test",
        "optimizer": "adam",
        "learning_rate": 0.01,
        "batch_size": 32,
        "epochs": 2,
        "patience": 2,
        "save_path": str(save_path),
    }
    row = tr.train_one(
        cfg,
        seed=42,
        author="TestRunner",
        data=(X_tr, y_tr, X_val, y_val, cw),
        save_model=True,
    )

    assert row["run_id"] == "R001"
    assert save_path.exists()
    assert list((tmp_path / "curves").glob("R001_*.png"))

    with open(tmp_path / "experiment_log.csv", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == tracker.FIELDS
        rows = list(reader)
    assert len(rows) == 1
    assert rows[0]["model"] == "model_a"
    assert "val_pr_auc=" in rows[0]["notes"]


def test_aggregate_seed_runs_computes_mean_std_and_ranks():
    import pandas as pd
    from src.select_final_model import aggregate_seed_runs

    df = pd.DataFrame([
        {"model_slug": "model_a", "model_label": "Model A", "seed": 42, "params": 1697,
         "val_f1": 0.43, "val_f1_tuned": 0.48, "val_recall": 0.61, "val_precision": 0.33,
         "val_roc_auc": 0.79, "val_pr_auc": 0.44, "best_val_thr": 0.62, "epochs_run": 50, "train_time_s": 20.0},
        {"model_slug": "model_a", "model_label": "Model A", "seed": 7, "params": 1697,
         "val_f1": 0.45, "val_f1_tuned": 0.50, "val_recall": 0.63, "val_precision": 0.35,
         "val_roc_auc": 0.80, "val_pr_auc": 0.46, "best_val_thr": 0.64, "epochs_run": 54, "train_time_s": 22.0},
        {"model_slug": "model_b", "model_label": "Model B", "seed": 42, "params": 17025,
         "val_f1": 0.46, "val_f1_tuned": 0.51, "val_recall": 0.64, "val_precision": 0.36,
         "val_roc_auc": 0.81, "val_pr_auc": 0.47, "best_val_thr": 0.65, "epochs_run": 40, "train_time_s": 25.0},
        {"model_slug": "model_b", "model_label": "Model B", "seed": 7, "params": 17025,
         "val_f1": 0.46, "val_f1_tuned": 0.51, "val_recall": 0.64, "val_precision": 0.36,
         "val_roc_auc": 0.81, "val_pr_auc": 0.47, "best_val_thr": 0.65, "epochs_run": 42, "train_time_s": 27.0},
    ])
    summary = aggregate_seed_runs(df)
    assert summary.iloc[0]["model_slug"] == "model_b"
    assert summary.iloc[0]["val_pr_auc_mean"] == 0.47
    assert summary.iloc[0]["val_pr_auc_std"] == 0.0
    row_a = summary[summary["model_slug"] == "model_a"].iloc[0]
    assert np.isclose(row_a["val_f1_mean"], 0.44)
    assert row_a["val_f1_std"] > 0.0

