"""Evaluation utilities, ROC/PR curves, threshold selection, and error analysis.

Framework-agnostic: every function works on ``y_true`` and predicted
probabilities, so the same code evaluates the baselines (scikit-learn) and
Models A/B/C (Keras).

Test-set discipline
-------------------
Thresholds and models are chosen on the VALIDATION split only. The test split
can only be scored when ``final=True`` (CLI: ``--final``) and every such call
is appended to ``experiments/test_access_log.txt`` so the team can prove the
test set was used once, at the end.

CLI
---
    python -m src.evaluate --model models/baseline_logreg.joblib --split val
    python -m src.evaluate --model models/final_mlp.keras --split test --final
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.dummy import DummyClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT / "experiments" / "eval"
OUT_ROOT = ROOT / "experiments" / "evaluation"
TEST_LOG = ROOT / "experiments" / "test_access_log.txt"
PREPROCESSOR_PATH = ROOT / "models" / "preprocessor.joblib"
THRESHOLD_PATH = ROOT / "models" / "threshold.json"
SEED = 42
CLASS_NAMES = ["no", "yes"]

# Thresholds for the rule-based failure categories.
BORDERLINE_MARGIN = 0.10  # |p - threshold| below this -> borderline
CONFIDENT_ERROR = 0.85    # confidence in the wrong class above this -> confident error

CATEGORY_EXPLANATIONS = {
    "Confident error": (
        "Model was very sure and wrong. The call outcome depends on things the pre-call "
        "features do not capture (client mood, offer fit), i.e. irreducible label noise."
    ),
    "Borderline": (
        "Probability sits within the margin of the decision threshold; the model had no "
        "clear signal, so small feature changes flip the outcome."
    ),
    "Atypical segment (student/retired/60+)": (
        "Small, behaviourally different group with few training examples, so the learned "
        "decision boundary is unreliable for it."
    ),
    "Low-information record (contact unknown)": (
        "Contact channel is 'unknown', so the record carries little campaign signal."
    ),
    "Prior-campaign outcome misleading": (
        "The previous campaign outcome (poutcome) pointed one way but the client behaved "
        "the other way."
    ),
    "Other": "No distinct pattern in the available features.",
}


# --------------------------------------------------------------------------- #
# Data integration
# --------------------------------------------------------------------------- #
@dataclass
class Splits:
    """Preprocessed matrices plus the raw (human-readable) rows of val/test."""

    X_train: np.ndarray
    X_val: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    raw_val: pd.DataFrame
    raw_test: pd.DataFrame


def _load_src_data_bundle():
    """Load config, raw splits, and fitted preprocessor via ``src/data.py``."""
    from src import data as data_mod

    cfg = data_mod.load_config()
    raw = data_mod.load_raw(cfg)
    df, _ = (
        data_mod.drop_duplicate_rows(raw)
        if cfg["cleaning"]["drop_duplicates"]
        else (raw, 0)
    )
    splits = data_mod.split_data(df, cfg)
    pre_path = data_mod.resolve_path(cfg["paths"]["preprocessor"])
    if pre_path.exists():
        preprocessor = data_mod.load_preprocessor(cfg)
    else:
        preprocessor = data_mod.prepare_data(cfg, save=False).preprocessor
    return data_mod, cfg, splits, preprocessor


def load_splits() -> Splits:
    """Return Train/Val/Test matrices and raw val/test DataFrames via ``src/data.py``."""
    data_mod, cfg, splits, preprocessor = _load_src_data_bundle()
    return Splits(
        X_train=data_mod.preprocess_raw(splits.X_train, preprocessor, cfg),
        X_val=data_mod.preprocess_raw(splits.X_val, preprocessor, cfg),
        X_test=data_mod.preprocess_raw(splits.X_test, preprocessor, cfg),
        y_train=splits.y_train.to_numpy(),
        y_val=splits.y_val.to_numpy(),
        y_test=splits.y_test.to_numpy(),
        raw_val=splits.X_val.reset_index(drop=True),
        raw_test=splits.X_test.reset_index(drop=True),
    )


def _default_load_split(name: str):
    """ADAPTER to the team's ``src/data.py``.

    Returns ``(X_processed, y, raw_df_unscaled)`` for ``"train"``, ``"val"``,
    or ``"test"``.
    """
    if name not in ("train", "val", "test"):
        raise ValueError(f"Unknown split {name!r}; expected 'train', 'val', or 'test'.")
    data_mod, cfg, splits, preprocessor = _load_src_data_bundle()
    raw_df = getattr(splits, f"X_{name}")
    y = getattr(splits, f"y_{name}").to_numpy()
    X_processed = data_mod.preprocess_raw(raw_df, preprocessor, cfg)
    return X_processed, y, raw_df


# --------------------------------------------------------------------------- #
# Metrics & Threshold Selection
# --------------------------------------------------------------------------- #
def predict_proba_any(model, X) -> np.ndarray:
    """Positive-class probability from a Keras model or an sklearn estimator."""
    if hasattr(model, "predict_proba"):
        return np.asarray(model.predict_proba(X), dtype=float)[:, 1]
    out = np.asarray(model.predict(X, verbose=0), dtype=float)
    return out[:, -1] if out.ndim == 2 and out.shape[1] > 1 else out.ravel()


def predict_proba(model, X: np.ndarray) -> np.ndarray:
    """Positive-class probabilities from a Keras model or any ``predict`` object."""
    if hasattr(model, "predict_proba"):
        return np.asarray(model.predict_proba(X), dtype="float64")[:, 1]
    try:
        out = model.predict(X, verbose=0)
    except TypeError:
        out = model.predict(X)
    out = np.asarray(out, dtype="float64")
    return out[:, -1] if out.ndim == 2 and out.shape[1] > 1 else out.ravel()


def compute_metrics(y_true, y_prob, threshold: float = 0.5) -> Dict[str, float]:
    """Full binary-classification metric set at a given decision threshold.

    Positive-class precision/recall/F1 are the primary metrics (the data is
    ~88.3 % "no"); accuracy is reported only for completeness.
    """
    y_true = np.asarray(y_true).astype(int).ravel()
    y_prob = np.asarray(y_prob, dtype=float).ravel()
    y_pred = (y_prob >= threshold).astype(int)
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1], zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    both = len(np.unique(y_true)) == 2
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_no": float(p[0]),
        "recall_no": float(recall_score(y_true, y_pred, pos_label=0, zero_division=0)),
        "f1_no": float(f[0]),
        "support_no": int(s[0]),
        "precision_yes": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall_yes": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_yes": float(f1_score(y_true, y_pred, zero_division=0)),
        "support_yes": int(s[1]),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)) if both else float("nan"),
        "pr_auc": float(average_precision_score(y_true, y_prob)) if both else float("nan"),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def select_threshold(y_val, p_val, beta: float = 1.0) -> float:
    """Pick the F-beta-optimal threshold on the VALIDATION set (beta=1 -> F1)."""
    prec, rec, thr = precision_recall_curve(np.asarray(y_val).astype(int), p_val)
    prec, rec = prec[:-1], rec[:-1]
    b2 = beta ** 2
    fb = (1 + b2) * prec * rec / np.maximum(b2 * prec + rec, 1e-12)
    return float(thr[int(np.argmax(fb))])


def best_threshold(y_val, p_val, metric: str = "f1") -> float:
    """Pick the decision threshold that maximises F1 (or F2) on VALIDATION.

    Class-weighted training shifts probabilities, so 0.5 is rarely optimal.
    ``metric`` is ``"f1"`` or ``"f2"`` (recall-weighted, matching the cost
    argument that a missed subscriber is dearer than a wasted call).
    """
    beta = {"f1": 1.0, "f2": 2.0}[metric]
    return select_threshold(y_val, p_val, beta=beta)


def per_class_report(y_true, y_prob, threshold: float = 0.5) -> pd.DataFrame:
    """Per-class precision / recall / F1 / support as a DataFrame."""
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)
    rep = classification_report(
        y_true, y_pred, target_names=CLASS_NAMES, output_dict=True, zero_division=0
    )
    return pd.DataFrame(rep).T.round(4)


# --------------------------------------------------------------------------- #
# Plots
# --------------------------------------------------------------------------- #
def plot_confusion_matrix(y_true, y_prob, threshold, title, path: Optional[Path] = None):
    """Counts + row-normalised confusion matrix side by side."""
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    cmn = cm / np.clip(cm.sum(axis=1, keepdims=True), 1, None)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    for ax, data, fmt, sub in zip(axes, (cm, cmn), ("d", ".2f"), ("Counts", "Row-normalised")):
        ax.imshow(data, cmap="Blues")
        ax.set_xticks([0, 1], CLASS_NAMES)
        ax.set_yticks([0, 1], CLASS_NAMES)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(sub)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, format(data[i, j], fmt), ha="center", va="center",
                        color="white" if data[i, j] > data.max() / 2 else "black")
    fig.suptitle(f"{title} (threshold={threshold:.2f})")
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusion_from_metrics(m: dict, title: str, path: Path) -> None:
    """Save a confusion matrix annotated with counts and row percentages."""
    cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    pct = cm / np.clip(cm.sum(axis=1, keepdims=True), 1, None)
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ax.imshow(pct, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}\n({pct[i, j]:.1%})", ha="center", va="center",
                    color="white" if pct[i, j] > 0.5 else "black")
    ax.set_xticks([0, 1], [f"pred {c}" for c in CLASS_NAMES])
    ax.set_yticks([0, 1], [f"true {c}" for c in CLASS_NAMES])
    ax.set_title(f"{title} (thr={m['threshold']:.2f})", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_roc_pr(y_true, probs: Dict[str, np.ndarray], title: str, path: Optional[Path] = None):
    """Overlay ROC and precision-recall curves for several models."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
    for name, p in probs.items():
        fpr, tpr, _ = roc_curve(y_true, p)
        a1.plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y_true, p):.3f})")
        pr, rc, _ = precision_recall_curve(y_true, p)
        a2.plot(rc, pr, label=f"{name} (AP={average_precision_score(y_true, p):.3f})")
    a1.plot([0, 1], [0, 1], "k--", lw=0.8)
    a1.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC")
    a2.axhline(float(np.mean(y_true)), color="k", ls="--", lw=0.8, label="prevalence")
    a2.set(xlabel="Recall", ylabel="Precision", title="Precision-Recall")
    a1.legend(fontsize=8)
    a2.legend(fontsize=8)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Error analysis
# --------------------------------------------------------------------------- #
def categorise_error(row: pd.Series, threshold: float) -> str:
    """Assign one failure category to a misclassified raw-feature row.

    Rules are deliberately simple and explainable in the defense; they are
    evaluated in order and the first match wins.
    """
    p, y = row["p_yes"], row["y_true"]
    if abs(p - threshold) < 0.10:
        return "borderline (score within 0.10 of threshold)"
    if y == 1:  # false negative
        if row.get("pdays", -1) in (-1, 999) and row.get("poutcome") in ("unknown", "nonexistent"):
            return "FN: first-time contact, no history to signal interest"
        if row.get("balance", 0) < 0:
            return "FN: subscribed despite negative account balance (atypical)"
        return "FN: other (rare positive profile)"
    # false positive
    if row.get("poutcome") == "failure":
        return "FP: previous campaign failed but profile looks like a subscriber"
    if row.get("poutcome") == "success":
        return "FP: previous success but declined this time"
    return "FP: other (profile resembles subscribers)"


def all_errors(raw_df: pd.DataFrame, y_true, y_prob, threshold: float) -> pd.DataFrame:
    """Every misclassified row with probability, error type and category."""
    df = raw_df.reset_index(drop=True).copy()
    df["y_true"] = np.asarray(y_true).astype(int)
    df["p_yes"] = np.asarray(y_prob, dtype=float)
    df["y_pred"] = (df["p_yes"] >= threshold).astype(int)
    df["error_size"] = (df["p_yes"] - df["y_true"]).abs()
    wrong = df[df["y_pred"] != df["y_true"]].copy()
    wrong["error_type"] = np.where(wrong["y_true"] == 1, "false_negative", "false_positive")
    wrong["category"] = wrong.apply(categorise_error, axis=1, threshold=threshold)
    return wrong


def error_analysis(raw_df: pd.DataFrame, y_true, y_prob, threshold: float,
                   n: int = 20) -> pd.DataFrame:
    """Return ``n`` most confidently wrong samples, split ~evenly FN / FP.

    ``raw_df`` must be the UNSCALED rows (same order as ``y_true``) so the
    failures can be read by a human.
    """
    wrong = all_errors(raw_df, y_true, y_prob, threshold)
    fn_all = wrong[wrong.error_type == "false_negative"].sort_values("error_size", ascending=False)
    fp_all = wrong[wrong.error_type == "false_positive"].sort_values("error_size", ascending=False)
    k_fn = min(len(fn_all), n - min(len(fp_all), n // 2))
    k_fp = min(len(fp_all), n - k_fn)
    return pd.concat([fn_all.head(k_fn), fp_all.head(k_fp)]).sort_values("error_size", ascending=False)


def category_summary(wrong_all: pd.DataFrame) -> pd.DataFrame:
    """Count of all errors per failure category (for the report table)."""
    return (wrong_all.groupby(["error_type", "category"]).size()
            .rename("count").reset_index().sort_values("count", ascending=False))


def categorize_error(row: pd.Series, threshold: float) -> str:
    """Assign one failure category using simple, explainable rules (priority order)."""
    conf = row["prob_yes"] if row["y_pred"] == 1 else 1 - row["prob_yes"]
    if conf >= CONFIDENT_ERROR:
        return "Confident error"
    if abs(row["prob_yes"] - threshold) <= BORDERLINE_MARGIN:
        return "Borderline"
    if row.get("job") in ("student", "retired") or row.get("age", 0) >= 60:
        return "Atypical segment (student/retired/60+)"
    if row.get("contact") == "unknown":
        return "Low-information record (contact unknown)"
    if (row["error_type"] == "FN" and row.get("poutcome") == "failure") or \
       (row["error_type"] == "FP" and row.get("poutcome") == "success"):
        return "Prior-campaign outcome misleading"
    return "Other"


def build_error_table(raw: pd.DataFrame, y_true, y_prob, threshold: float) -> pd.DataFrame:
    """Every misclassified row with its probability, severity and failure category."""
    df = raw.reset_index(drop=True).copy()
    df["y_true"] = np.asarray(y_true).astype(int)
    df["prob_yes"] = np.asarray(y_prob, dtype=float)
    df["y_pred"] = (df["prob_yes"] >= threshold).astype(int)
    err = df[df["y_true"] != df["y_pred"]].copy()
    err["error_type"] = np.where(err["y_true"] == 1, "FN", "FP")
    err["severity"] = (err["y_true"] - err["prob_yes"]).abs()
    err["category"] = err.apply(categorize_error, axis=1, threshold=threshold)
    err["explanation"] = err["category"].map(CATEGORY_EXPLANATIONS)
    return err


def select_examples(err: pd.DataFrame, n: int = 20) -> pd.DataFrame:
    """Pick ``n`` examples round-robin across (error type, category), worst first."""
    groups = {k: g.sort_values("severity", ascending=False)
              for k, g in err.groupby(["error_type", "category"])}
    order = sorted(groups, key=lambda k: -len(groups[k]))
    picked, depth = [], 0
    while len(picked) < min(n, len(err)):
        for k in order:
            if depth < len(groups[k]) and len(picked) < n:
                picked.append(groups[k].iloc[depth])
        depth += 1
    return pd.DataFrame(picked).reset_index(drop=True)


def write_error_report(err: pd.DataFrame, m_default: dict, m_tuned: dict, thr: float,
                       path: Path) -> None:
    """Markdown summary: failure categories, most common confusion and the tested fix."""
    fn, fp = m_default["fn"], m_default["fp"]
    common = ("false positives (predicted subscribe, did not)" if fp >= fn
              else "false negatives (missed a client who would subscribe)")
    cat = (err.groupby(["error_type", "category"]).size().rename("count").reset_index()
           .sort_values("count", ascending=False))
    lines = [
        "# Error analysis", "",
        f"- Errors at threshold 0.50: **{fp} FP**, **{fn} FN** -> most common confusion: {common}.",
        f"- Proposed fix: decision threshold tuned on the validation set (thr = {thr:.3f}) -> "
        f"errors become **{m_tuned['fp']} FP**, **{m_tuned['fn']} FN**.",
        "- Failure categories and `failure_cases.csv` below use the tuned (deployed) threshold.",
        "", "| Metric | thr = 0.50 | tuned |", "|---|---|---|",
    ]
    for k in ("precision_yes", "recall_yes", "f1_yes", "macro_f1", "accuracy"):
        lines.append(f"| {k} | {m_default[k]:.3f} | {m_tuned[k]:.3f} |")
    lines += ["", "## Failure categories (all errors at tuned threshold)", "",
              "| Type | Category | Count |", "|---|---|---|"]
    lines += [f"| {r.error_type} | {r.category} | {r['count']} |" for _, r in cat.iterrows()]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def evaluate_models(y_true, probs: Dict[str, np.ndarray], thresholds: Dict[str, float],
                    tag: str, out_dir: Path = EVAL_DIR) -> pd.DataFrame:
    """Metric table + confusion matrices + ROC/PR overlay for several models."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, p in probs.items():
        thr = thresholds.get(name, 0.5)
        rows.append({"model": name, **compute_metrics(y_true, p, thr)})
        plot_confusion_matrix(y_true, p, thr, f"{name} [{tag}]",
                              out_dir / f"cm_{tag}_{name}.png")
    plot_roc_pr(y_true, probs, f"ROC / PR [{tag}]", out_dir / f"roc_pr_{tag}.png")
    table = pd.DataFrame(rows).round(4)
    table.to_csv(out_dir / f"metrics_{tag}.csv", index=False)
    return table


def log_test_access(model_name: str) -> None:
    """Append an audit line each time the test split is scored."""
    TEST_LOG.parent.mkdir(parents=True, exist_ok=True)
    with TEST_LOG.open("a", encoding="utf-8") as f:
        f.write(f"{dt.datetime.now().isoformat(timespec='seconds')}\t{model_name}\n")


def load_model(path: Path):
    """Load a ``.keras`` / ``.h5`` Keras model or a ``.joblib`` sklearn model."""
    path = Path(path)
    if path.suffix == ".joblib":
        import joblib
        return joblib.load(path)
    import tensorflow as tf  # imported lazily: not needed for sklearn baselines
    return tf.keras.models.load_model(path)


def evaluate_split(model_path: Path, load_split: Callable[[str], tuple],
                   split: str = "val", final: bool = False,
                   threshold: Optional[float] = None) -> pd.DataFrame:
    """Evaluate one saved model on ``split``.

    ``load_split(name)`` must return ``(X_processed, y, raw_df)`` for the named
    split ("train" | "val" | "test").
    """
    if split == "test":
        if not final:
            raise PermissionError("Test split is locked. Pass final=True (CLI: --final) "
                                  "only for the frozen final model.")
        log_test_access(Path(model_path).name)
    model = load_model(model_path)
    name = Path(model_path).stem
    Xv, yv, _ = load_split("val")
    thr = threshold if threshold is not None else best_threshold(yv, predict_proba_any(model, Xv))
    X, y, raw = load_split(split)
    p = predict_proba_any(model, X)
    table = evaluate_models(y, {name: p}, {name: thr}, tag=f"{split}_{name}")
    print(table.T)
    print(per_class_report(y, p, thr))
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    error_analysis(raw, y, p, thr, n=20).to_csv(EVAL_DIR / f"errors_{split}_{name}.csv", index=False)
    category_summary(all_errors(raw, y, p, thr)).to_csv(
        EVAL_DIR / f"error_categories_{split}_{name}.csv", index=False)
    return table


def baseline_probs(data: Splits, split_X: np.ndarray) -> dict:
    """Trivial (majority) and simple learned (logistic) baselines, fitted on TRAIN only."""
    maj = DummyClassifier(strategy="most_frequent").fit(data.X_train, data.y_train)
    log = LogisticRegression(max_iter=1000, class_weight="balanced").fit(data.X_train, data.y_train)
    return {"majority": maj.predict_proba(split_X)[:, 1],
            "logistic": log.predict_proba(split_X)[:, 1]}


def run(model_path: Path, split: str, final: bool, with_baselines: bool = True,
        out_root: Path = OUT_ROOT, beta: float = 1.0, data: Splits | None = None,
        model=None) -> dict:
    """Evaluate one model on ``split`` and write metrics, plots and error analysis."""
    if split == "test" and not final:
        raise SystemExit("Refusing to touch the test set without --final "
                         "(test is used once, after the model is frozen).")
    if split == "test" and data is None:
        log_test_access(Path(model_path).name)
    data = data or load_splits()
    if model is None:
        model = load_model(model_path)
    name = Path(model_path).stem
    out = Path(out_root) / split
    out.mkdir(parents=True, exist_ok=True)

    X, y, raw = ((data.X_val, data.y_val, data.raw_val) if split == "val"
                 else (data.X_test, data.y_test, data.raw_test))
    thr = select_threshold(data.y_val, predict_proba(model, data.X_val), beta)  # validation only
    probs = {name: predict_proba(model, X)}
    if with_baselines:
        probs.update(baseline_probs(data, X))

    rows, metrics = [], {}
    for k, p in probs.items():
        t = thr if k == name else 0.5
        metrics[k] = compute_metrics(y, p, t)
        rows.append({"model": k, **metrics[k]})
        plot_confusion_from_metrics(metrics[k], k, out / f"confusion_{k}.png")
    pd.DataFrame(rows).to_csv(out / "metrics_table.csv", index=False)
    plot_roc_pr(y, probs, f"ROC / PR [{split}]", out / "roc_pr.png")

    m_default = compute_metrics(y, probs[name], 0.5)
    err = build_error_table(raw, y, probs[name], thr)
    select_examples(err, 20).to_csv(out / "failure_cases.csv", index=False)
    (err.groupby(["error_type", "category"]).size().rename("count").reset_index()
        .to_csv(out / "failure_categories.csv", index=False))
    write_error_report(err, m_default, metrics[name], thr, out / "error_analysis.md")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    if final:
        THRESHOLD_PATH.parent.mkdir(parents=True, exist_ok=True)
        THRESHOLD_PATH.write_text(json.dumps(
            {"threshold": thr, "selected_on": "validation", "beta": beta, "model": name}, indent=2),
            encoding="utf-8")
    return metrics


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, default=ROOT / "models" / "final_mlp.keras")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--final", action="store_true", help="unlock the test split")
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--no-baselines", action="store_true")
    ap.add_argument("--beta", type=float, default=1.0, help="F-beta used to pick the threshold")
    ap.add_argument("--out-dir", type=Path, default=OUT_ROOT)
    a = ap.parse_args()
    if a.threshold is not None:
        evaluate_split(a.model, _default_load_split, a.split, a.final, a.threshold)
    else:
        metrics = run(a.model, a.split, a.final, not a.no_baselines, a.out_dir, a.beta)
        cols = ["accuracy", "precision_yes", "recall_yes", "f1_yes", "macro_f1", "roc_auc", "pr_auc"]
        print(pd.DataFrame(metrics).T[cols].round(3).to_string())


if __name__ == "__main__":
    main()
