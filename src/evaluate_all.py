"""Week 12 evaluation of EVERY model on the VALIDATION split.

For the trivial baseline, the logistic-regression baseline and Models A, B, C
this module produces:

* a metric table at the default 0.50 threshold and at the validation-tuned
  F1 threshold (accuracy, precision/recall/F1 of "yes", macro-F1, ROC-AUC,
  PR-AUC and the raw confusion counts);
* a per-class precision / recall / F1 table;
* a confusion-matrix figure per model and one ROC / PR overlay;
* the 20 most confidently wrong validation clients per model, grouped into
  failure categories (reuses :mod:`src.evaluate`);
* the most common confusion per model and a tested fix (decision-threshold
  re-tuning with F1 / F2 / a cost ratio), compared on validation only;
* a short Markdown report, ``experiments/eval/week12/week12_error_report.md``.

Test-set discipline: this module never calls ``split="test"``. Thresholds are
chosen on validation and only reported on validation.

Usage::

    python -m src.evaluate_all                # baselines + A, B, C (+ final_mlp if present)
    python -m src.evaluate_all --skip-neural  # baselines only (no TensorFlow needed)
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional

import joblib
import numpy as np
import pandas as pd

from src import evaluate as ev
from src.data import drop_duplicate_rows, load_config, load_raw, prepare_data, split_data

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
OUT_DIR = ROOT / "experiments" / "eval" / "week12"

# display name -> (slug used in file names, model file)
NEURAL_SPECS = {
    "Model A (Shallow MLP)": ("model_a", MODELS_DIR / "model_a.keras"),
    "Model B (Deeper MLP)": ("model_b", MODELS_DIR / "model_b.keras"),
    "Model C (Tuned MLP)": ("model_c", MODELS_DIR / "model_c.keras"),
    "Final candidate (Model A, seed 7)": ("final_mlp", MODELS_DIR / "final_mlp.keras"),
}


# --------------------------------------------------------------------------- #
# Thresholds and the proposed fix
# --------------------------------------------------------------------------- #
def cost_threshold(y_true, y_prob, cost_fn: float = 5.0, cost_fp: float = 1.0) -> float:
    """Threshold that minimises ``cost_fn * FN + cost_fp * FP`` on validation.

    A missed subscriber (FN) loses a term deposit; a wasted call (FP) only
    costs agent time, so ``cost_fn > cost_fp``. The 5:1 default is an
    ASSUMPTION to be agreed with the client, not something the data gives us.
    """
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    cands = np.unique(np.quantile(y_prob, np.linspace(0.01, 0.99, 197)))
    costs = [cost_fn * ((y_prob < t) & (y_true == 1)).sum()
             + cost_fp * ((y_prob >= t) & (y_true == 0)).sum() for t in cands]
    return float(cands[int(np.argmin(costs))])


def most_common_confusion(y_true, y_prob, threshold: float) -> Dict[str, object]:
    """Name the larger error type (FN vs FP) at ``threshold`` with its counts."""
    m = ev.compute_metrics(y_true, y_prob, threshold)
    kind = "false_positive" if m["fp"] >= m["fn"] else "false_negative"
    return {"most_common": kind, "fp": m["fp"], "fn": m["fn"],
            "share": round(max(m["fp"], m["fn"]) / max(m["fp"] + m["fn"], 1), 4)}


def threshold_fix_table(y_true, y_prob) -> pd.DataFrame:
    """Compare decision thresholds for ONE model, on validation only.

    ``0.50`` is the untouched default; the others are the proposed fix. Class
    weights shift predicted probabilities, so 0.50 is rarely the best cut-off.
    """
    options = {
        "default 0.50": 0.5,
        "max-F1 (val)": ev.best_threshold(y_true, y_prob, "f1"),
        "max-F2 (val, recall-weighted)": ev.best_threshold(y_true, y_prob, "f2"),
        "min-cost 5:1 FN:FP (val)": cost_threshold(y_true, y_prob, 5.0, 1.0),
    }
    rows = []
    for name, thr in options.items():
        m = ev.compute_metrics(y_true, y_prob, thr)
        rows.append({"strategy": name, **{k: m[k] for k in
                     ("threshold", "precision_yes", "recall_yes", "f1_yes", "fp", "fn")},
                     "cost_5to1": 5 * m["fn"] + m["fp"]})
    return pd.DataFrame(rows).round(4)


# --------------------------------------------------------------------------- #
# Data and probabilities
# --------------------------------------------------------------------------- #
def load_validation(cfg: Optional[dict] = None):
    """Return ``(prepared, raw_val)``; ``raw_val`` is the unscaled val frame.

    ``raw_val`` has the same row order as ``prepared.X_val`` (both come from
    the same seeded split) and is *cleaned* so failure categories can use
    ``previously_contacted``-style flags exactly as the model saw them.
    """
    cfg = cfg or load_config()
    prepared = prepare_data(cfg, save=False)
    raw = load_raw(cfg)
    df, _ = drop_duplicate_rows(raw) if cfg["cleaning"]["drop_duplicates"] else (raw, 0)
    raw_val = split_data(df, cfg).X_val
    assert len(raw_val) == len(prepared.X_val), "raw / processed validation rows misaligned"
    return prepared, raw_val


def collect_probabilities(prepared, include_neural: bool = True) -> Dict[str, np.ndarray]:
    """Validation probabilities for every available model (skips missing files)."""
    probs: Dict[str, np.ndarray] = {
        "Trivial Baseline": np.zeros(len(prepared.y_val), dtype=float)}
    lr_path = MODELS_DIR / "baseline_logreg.joblib"
    if lr_path.exists():
        probs["Logistic Regression"] = joblib.load(lr_path).predict_proba(prepared.X_val)[:, 1]
    else:
        print(f"[!] {lr_path.name} not found - run `python -m src.baselines` first; skipping.")
    if include_neural:
        for name, (_, path) in NEURAL_SPECS.items():
            if path.exists():
                probs[name] = ev.predict_proba_any(ev.load_model(path), prepared.X_val)
            else:
                print(f"[!] {path.name} not found - skipping {name}.")
    return probs


def slugify(name: str) -> str:
    """File-name-safe version of a model display name."""
    known = {"Trivial Baseline": "trivial", "Logistic Regression": "logreg"}
    known.update({n: s for n, (s, _) in NEURAL_SPECS.items()})
    return known.get(name, "".join(c if c.isalnum() else "_" for c in name.lower()))


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def run(include_neural: bool = True, out_dir: Path = OUT_DIR) -> Dict[str, pd.DataFrame]:
    """Evaluate every model on validation and write all Week 12 artefacts."""
    out_dir.mkdir(parents=True, exist_ok=True)
    prepared, raw_val = load_validation()
    y = prepared.y_val
    probs = collect_probabilities(prepared, include_neural)

    metric_rows, class_rows, fix_rows, conf_rows = [], [], [], []
    for name, p in probs.items():
        slug = slugify(name)
        thr_tuned = ev.best_threshold(y, p) if np.ptp(p) > 0 else 0.5
        for label, thr in (("0.50", 0.5), ("val-tuned", thr_tuned)):
            metric_rows.append({"model": name, "threshold_rule": label,
                                **ev.compute_metrics(y, p, thr)})
        ev.plot_confusion_matrix(y, p, thr_tuned, f"{name} [validation]",
                                 out_dir / f"cm_val_{slug}_tuned.png")
        ev.plot_confusion_matrix(y, p, 0.5, f"{name} [validation]",
                                 out_dir / f"cm_val_{slug}_default.png")
        rep = ev.per_class_report(y, p, thr_tuned).reset_index(names="class")
        rep.insert(0, "model", name)
        class_rows.append(rep)
        conf = most_common_confusion(y, p, thr_tuned)
        conf_rows.append({"model": name, "threshold": round(thr_tuned, 4), **conf})

        if np.ptp(p) > 0:  # trivial baseline has no ranking -> no failure analysis
            fix = threshold_fix_table(y, p)
            fix.insert(0, "model", name)
            fix_rows.append(fix)
            wrong = ev.all_errors(raw_val, y, p, thr_tuned)
            ev.error_analysis(raw_val, y, p, thr_tuned, n=20).to_csv(
                out_dir / f"errors_val_{slug}.csv", index=False)
            ev.category_summary(wrong).to_csv(
                out_dir / f"error_categories_val_{slug}.csv", index=False)

    ev.plot_roc_pr(y, {n: p for n, p in probs.items() if np.ptp(p) > 0},
                   "Validation ROC / PR - all models", out_dir / "roc_pr_val_week12.png")

    tables = {
        "metrics": pd.DataFrame(metric_rows).round(4),
        "per_class": pd.concat(class_rows, ignore_index=True),
        "confusion": pd.DataFrame(conf_rows),
        "threshold_fix": pd.concat(fix_rows, ignore_index=True) if fix_rows else pd.DataFrame(),
    }
    for key, df in tables.items():
        df.to_csv(out_dir / f"{key}_val_week12.csv", index=False)
    write_report(tables, out_dir)
    print(tables["metrics"][["model", "threshold_rule", "precision_yes", "recall_yes",
                             "f1_yes", "roc_auc", "pr_auc", "fp", "fn"]].to_string(index=False))
    print(f"[*] Artefacts written to {out_dir}")
    return tables


def write_report(tables: Dict[str, pd.DataFrame], out_dir: Path) -> Path:
    """Write ``week12_error_report.md`` from the computed tables (numbers only
    come from the CSVs, so the report is reproducible)."""
    lines: List[str] = ["# Week 12 - validation error report", "",
                        "All numbers are on the VALIDATION split; the test split is untouched.", ""]
    conf = tables["confusion"]
    lines += ["## Most common confusion per model (val-tuned threshold)", "",
              "| Model | Threshold | FP | FN | Dominant error | Share |", "|---|---|---|---|---|---|"]
    for r in conf.itertuples():
        lines.append(f"| {r.model} | {r.threshold} | {r.fp} | {r.fn} | {r.most_common} | {r.share:.0%} |")
    if not tables["threshold_fix"].empty:
        lines += ["", "## Proposed fix: re-tune the decision threshold (validation only)", "",
                  "Class-weighted training pushes probabilities up, so the default 0.50 cut-off is "
                  "not the operating point the client wants. Rows below show the trade-off.", ""]
        for model, g in tables["threshold_fix"].groupby("model", sort=False):
            lines += [f"**{model}**", "", "| Strategy | Thr | Precision | Recall | F1 | FP | FN | 5:1 cost |",
                      "|---|---|---|---|---|---|---|---|"]
            for r in g.itertuples():
                lines.append(f"| {r.strategy} | {r.threshold} | {r.precision_yes} | {r.recall_yes} | "
                             f"{r.f1_yes} | {r.fp} | {r.fn} | {r.cost_5to1} |")
            lines.append("")
    path = out_dir / "week12_error_report.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skip-neural", action="store_true", help="baselines only (no TensorFlow)")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    a = ap.parse_args()
    run(include_neural=not a.skip_neural, out_dir=a.out_dir)
