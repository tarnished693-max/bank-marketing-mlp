"""Unit tests for src/evaluate.py and src/predict.py (synthetic data, no TensorFlow)."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import data as D
from src import evaluate as ev
from src import predict as pr
from src.predict import Predictor

NUM = ["age", "campaign", "pdays", "previous", "emp.var.rate"]
CAT = ["job", "poutcome"]


def make_df(n=2000, seed=0):
    r = np.random.default_rng(seed)
    df = pd.DataFrame({
        "age": r.integers(18, 90, n), "campaign": r.integers(1, 20, n),
        "pdays": r.choice([999, 3, 6], n), "previous": r.integers(0, 4, n),
        "emp.var.rate": r.normal(0, 1.5, n),
        "job": r.choice(["admin.", "services", "retired"], n),
        "poutcome": r.choice(["nonexistent", "failure", "success"], n),
        "duration": r.integers(5, 900, n),
    })
    logit = -2.2 + 1.5 * (df.poutcome == "success") - 0.4 * df["emp.var.rate"]
    df["y"] = (r.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return df


@pytest.fixture()
def fitted(tmp_path):
    df = make_df()
    pre = ColumnTransformer([("n", StandardScaler(), NUM),
                             ("c", OneHotEncoder(handle_unknown="ignore"), CAT)])
    X = pre.fit_transform(df[NUM + CAT])
    clf = LogisticRegression(max_iter=500, class_weight="balanced").fit(X, df.y)
    joblib.dump(pre, tmp_path / "pre.joblib")
    joblib.dump(clf, tmp_path / "m.joblib")
    return df, pre, clf, tmp_path


class SkModel:
    """Keras-like wrapper: ``predict(X, verbose=0)`` returns (n, 1) probabilities."""

    def __init__(self, clf):
        self.clf = clf

    def predict(self, X, verbose=0):
        return self.clf.predict_proba(X)[:, [1]]


def _synthetic_bank_full(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "age": rng.integers(18, 90, n), "balance": rng.integers(-500, 20000, n),
        "day": rng.integers(1, 29, n), "campaign": rng.integers(1, 10, n),
        "pdays": rng.choice([-1, 90, 200], n), "previous": rng.integers(0, 5, n),
    })
    for col, cats in pr.CATEGORICAL_FIELDS.items():
        df[col] = rng.choice(cats, n)
    df = df[pr.FIELD_ORDER]
    logit = -2.3 + 0.9 * (df.poutcome == "success") + 0.6 * (df.job == "student") \
        + 0.0002 * df.balance + rng.normal(0, 1.2, n)
    return df, (logit > 0).astype(int).to_numpy()


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    df, y = _synthetic_bank_full()
    idx = np.arange(len(df))
    tr, rest = train_test_split(idx, test_size=0.3, stratify=y, random_state=1)
    va, te = train_test_split(rest, test_size=0.5, stratify=y[rest], random_state=1)
    prep = ColumnTransformer([
        ("num", StandardScaler(), list(pr.NUMERIC_FIELDS)),
        ("cat", OneHotEncoder(handle_unknown="ignore"), list(pr.CATEGORICAL_FIELDS)),
    ]).fit(df.iloc[tr])

    def mat(i):
        return np.asarray(prep.transform(df.iloc[i]), dtype="float32")

    data = ev.Splits(mat(tr), mat(va), mat(te), y[tr], y[va], y[te],
                     df.iloc[va].reset_index(drop=True), df.iloc[te].reset_index(drop=True))
    clf = MLPClassifier((16,), max_iter=300, random_state=0).fit(data.X_train, data.y_train)
    return data, SkModel(clf), prep, tmp_path_factory.mktemp("out")


# --------------------------------------------------------------------------- #
# Existing evaluation & predictor tests
# --------------------------------------------------------------------------- #
def test_metrics_perfect_and_keys():
    y = np.array([0, 0, 1, 1])
    m = ev.compute_metrics(y, np.array([0.1, 0.2, 0.8, 0.9]))
    assert m["f1_yes"] == 1 and m["roc_auc"] == 1 and m["fn"] == 0 and m["fp"] == 0


def test_majority_baseline_has_zero_recall():
    y = np.array([0] * 90 + [1] * 10)
    m = ev.compute_metrics(y, np.zeros(100) + np.linspace(0, 0.01, 100))
    assert m["accuracy"] == 0.9 and m["recall_yes"] == 0


def test_best_threshold_beats_default_on_skewed_scores():
    r = np.random.default_rng(1)
    y = (r.random(3000) < 0.1).astype(int)
    p = np.clip(0.05 + 0.2 * y + r.normal(0, 0.05, 3000), 0, 1)  # scores never reach 0.5
    thr = ev.best_threshold(y, p)
    assert ev.compute_metrics(y, p, thr)["f1_yes"] > ev.compute_metrics(y, p, 0.5)["f1_yes"]


def test_error_analysis_returns_20_with_categories():
    df = make_df(3000)
    p = np.random.default_rng(2).random(3000)
    out = ev.error_analysis(df, df.y, p, 0.5, n=20)
    assert len(out) == 20 and out["category"].notna().all()
    assert set(out.error_type) == {"false_negative", "false_positive"}


def test_test_split_is_locked(tmp_path, monkeypatch):
    monkeypatch.setattr(ev, "TEST_LOG", tmp_path / "log.txt")
    with pytest.raises(PermissionError):
        ev.evaluate_split(tmp_path / "m.joblib", lambda s: None, split="test", final=False)
    assert not (tmp_path / "log.txt").exists()


def test_predict_raw_row_drops_leaky_and_returns_confidence(fitted, tmp_path):
    df, _, _, d = fitted
    pr_obj = Predictor(d / "m.joblib", d / "pre.joblib", threshold_file=d / "none.json")
    row = df.iloc[0].drop("y").to_dict()  # still contains 'duration'
    res = pr_obj.predict(row)[0]
    assert res["prediction"] in {"yes", "no"} and 0.5 <= res["confidence"] <= 1
    assert pr_obj.predict(df.drop(columns="y").head(5)).__len__() == 5


def test_predict_matches_training_pipeline(fitted):
    df, pre, clf, d = fitted
    pr_obj = Predictor(d / "m.joblib", d / "pre.joblib", threshold_file=d / "none.json")
    got = [r["p_subscribe"] for r in pr_obj.predict(df.head(50))]
    want = clf.predict_proba(pre.transform(df.head(50)[NUM + CAT]))[:, 1]
    np.testing.assert_allclose(got, want, atol=1e-4)  # no train/inference skew


def test_predict_missing_field_raises(fitted):
    df, _, _, d = fitted
    pr_obj = Predictor(d / "m.joblib", d / "pre.joblib", threshold_file=d / "none.json")
    with pytest.raises(ValueError):
        pr_obj.predict(df.head(1).drop(columns=["age"]))


def test_threshold_file_is_used(fitted):
    _, _, _, d = fitted
    (d / "t.json").write_text(json.dumps({"threshold": 0.3}))
    assert Predictor(d / "m.joblib", d / "pre.joblib", threshold_file=d / "t.json").threshold == 0.3


# --------------------------------------------------------------------------- #
# Week 11 evaluation, error-report, validation & benchmark tests
# --------------------------------------------------------------------------- #
def test_metrics_known_values():
    m = ev.compute_metrics([0, 0, 1, 1], [0.1, 0.6, 0.4, 0.9], 0.5)
    assert (m["tn"], m["fp"], m["fn"], m["tp"]) == (1, 1, 1, 1)
    assert m["accuracy"] == 0.5 and m["recall_yes"] == 0.5 and m["precision_yes"] == 0.5
    assert m["roc_auc"] == 0.75


def test_threshold_chosen_on_validation_improves_f1(world):
    data, model, _, _ = world
    p = ev.predict_proba(model, data.X_val)
    thr = ev.select_threshold(data.y_val, p)
    assert ev.compute_metrics(data.y_val, p, thr)["f1_yes"] >= \
        ev.compute_metrics(data.y_val, p, 0.5)["f1_yes"] - 1e-9


def test_test_split_requires_final_flag(world):
    data, model, _, out = world
    with pytest.raises(SystemExit):
        ev.run(Path("m.keras"), "test", final=False, out_root=out, data=data, model=model)


def test_full_run_writes_artifacts_and_20_failures(world, monkeypatch):
    data, model, _, out = world
    monkeypatch.setattr(ev, "THRESHOLD_PATH", out / "threshold.json")
    metrics = ev.run(Path("final_mlp.keras"), "test", final=True, out_root=out, data=data, model=model)
    d = out / "test"
    for f in ("metrics_table.csv", "roc_pr.png", "confusion_final_mlp.png", "failure_cases.csv",
              "failure_categories.csv", "error_analysis.md", "metrics.json"):
        assert (d / f).exists(), f
    fc = pd.read_csv(d / "failure_cases.csv")
    assert len(fc) == 20 and {"prob_yes", "category", "explanation", "error_type"} <= set(fc.columns)
    assert set(metrics) == {"final_mlp", "majority", "logistic"}
    assert metrics["majority"]["recall_yes"] == 0.0
    assert metrics["final_mlp"]["roc_auc"] > metrics["majority"]["roc_auc"]
    assert 0 < json.loads((out / "threshold.json").read_text())["threshold"] < 1


def test_every_error_gets_a_category(world):
    data, model, _, _ = world
    p = ev.predict_proba(model, data.X_test)
    err = ev.build_error_table(data.raw_test, data.y_test, p, 0.5)
    assert err["category"].isin(ev.CATEGORY_EXPLANATIONS).all()
    assert len(err) == int(((p >= 0.5).astype(int) != data.y_test).sum())


def test_predict_returns_label_and_confidence(world, tmp_path):
    data, model, prep, _ = world
    pred = Predictor(model=model, preprocessor=prep, threshold_path=tmp_path / "none.json")
    rec = json.loads(pr.SAMPLE_PATH.read_text()) if pr.SAMPLE_PATH.exists() else \
        data.raw_val.iloc[0].to_dict()
    res = pred.predict(rec)[0]
    assert res["label"] in ("yes", "no") and 0.5 <= res["confidence"] <= 1
    train_path = ev.predict_proba(
        model, np.asarray(prep.transform(pd.DataFrame([rec])[pr.FIELD_ORDER]), dtype="float32")
    )[0]
    assert abs(res["probability_yes"] - train_path) < 1e-3


def test_predict_ignores_duration_and_rejects_bad_input(world, tmp_path):
    data, model, prep, _ = world
    pred = Predictor(model=model, preprocessor=prep, threshold_path=tmp_path / "none.json")
    rec = data.raw_val.iloc[0].to_dict()
    with_leak = pred.predict({**rec, "duration": 999, "y": "yes"})[0]
    assert with_leak["probability_yes"] == pred.predict(rec)[0]["probability_yes"]
    with pytest.raises(ValueError, match="missing field 'age'"):
        pred.predict({k: v for k, v in rec.items() if k != "age"})
    with pytest.raises(ValueError, match="not one of"):
        pred.predict({**rec, "job": "astronaut"})
    with pytest.raises(ValueError, match="must be a number"):
        pred.predict({**rec, "age": "abc"})


def test_benchmark_reports_latency_and_size(world, tmp_path):
    data, model, prep, _ = world
    pred = Predictor(model=model, preprocessor=prep, threshold_path=tmp_path / "none.json")
    b = pred.benchmark(data.raw_val.iloc[0].to_dict(), n=20)
    assert b["latency_ms_median"] > 0 and b["latency_ms_p95"] >= b["latency_ms_median"]


def test_predict_uses_src_data_clean_features(tmp_path):
    cfg = D.load_config()
    df, y = _synthetic_bank_full(400, seed=7)
    clean_df = D.clean_features(df, cfg)
    prep = D.build_preprocessor(clean_df).fit(clean_df)
    X = D.preprocess_raw(df, prep, cfg)
    clf = LogisticRegression(max_iter=500, class_weight="balanced").fit(X, y)
    pred = Predictor(model=clf, preprocessor=prep, threshold_path=tmp_path / "none.json", data_cfg=cfg)
    assert pred.uses_data_cleaning is True
    rec = df.iloc[0].to_dict()
    got = pred.predict({**rec, "duration": 420, "y": "yes"})[0]["p_subscribe"]
    want = float(clf.predict_proba(D.preprocess_raw(pd.DataFrame([rec]), prep, cfg))[0, 1])
    assert abs(got - want) < 1e-4
