"""Unit tests for src/evaluate_all.py (synthetic scores, no TensorFlow, no dataset)."""
import numpy as np
import pandas as pd

from src import evaluate_all as ea


def skewed_scores(n=4000, seed=0):
    """~10 % positives whose scores overlap the negatives' (like class-weighted MLPs)."""
    r = np.random.default_rng(seed)
    y = (r.random(n) < 0.1).astype(int)
    p = np.clip(0.35 + 0.25 * y + r.normal(0, 0.15, n), 0, 1)
    return y, p


def test_cost_threshold_minimises_its_own_cost():
    y, p = skewed_scores()
    thr = ea.cost_threshold(y, p, cost_fn=5, cost_fp=1)
    cost = lambda t: 5 * ((p < t) & (y == 1)).sum() + ((p >= t) & (y == 0)).sum()  # noqa: E731
    assert cost(thr) <= cost(0.5) and cost(thr) <= cost(0.9)


def test_higher_fn_cost_lowers_threshold():
    y, p = skewed_scores()
    assert ea.cost_threshold(y, p, 10, 1) <= ea.cost_threshold(y, p, 1, 1)


def test_most_common_confusion_counts_match_metrics():
    y = np.array([0, 0, 0, 0, 1, 1])
    p = np.array([0.9, 0.8, 0.7, 0.1, 0.2, 0.9])
    c = ea.most_common_confusion(y, p, 0.5)
    assert (c["fp"], c["fn"]) == (3, 1) and c["most_common"] == "false_positive"
    assert c["share"] == 0.75


def test_threshold_fix_table_has_default_row_and_consistent_cost():
    y, p = skewed_scores()
    t = ea.threshold_fix_table(y, p)
    assert t.iloc[0]["strategy"] == "default 0.50" and len(t) == 4
    assert (t["cost_5to1"] == 5 * t["fn"] + t["fp"]).all()
    assert t["f1_yes"].max() >= t.iloc[0]["f1_yes"]  # tuning never hurts val F1


def test_write_report_contains_every_model(tmp_path):
    y, p = skewed_scores()
    fix = ea.threshold_fix_table(y, p)
    fix.insert(0, "model", "Model X")
    conf = pd.DataFrame([{"model": "Model X", "threshold": 0.5, **ea.most_common_confusion(y, p, 0.5)}])
    path = ea.write_report({"confusion": conf, "threshold_fix": fix}, tmp_path)
    text = path.read_text(encoding="utf-8")
    assert "Model X" in text and "VALIDATION" in text and "min-cost" in text


def test_slugify_known_and_unknown_names():
    assert ea.slugify("Model B (Deeper MLP)") == "model_b"
    assert ea.slugify("Logistic Regression") == "logreg"
    assert ea.slugify("Some New Model!") == "some_new_model_"
