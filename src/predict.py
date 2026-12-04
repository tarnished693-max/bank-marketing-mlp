"""Single-sample / batch inference on RAW input.

Re-uses the preprocessing object fitted at training time (saved with joblib)
and ``src.data.clean_features``, so no preprocessing logic is duplicated
between training and inference.

CLI:
    python -m src.predict --input configs/sample_client.json
    python -m src.predict --csv clients.csv --model models/final_mlp.keras
    python -m src.predict --benchmark

Python:
    from src.predict import Predictor, predict
    result = Predictor().predict({...raw client fields...})
"""
from __future__ import annotations

import argparse
import json
import time
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Union

import joblib
import numpy as np
import pandas as pd

from src.data import PREVIOUSLY_CONTACTED, clean_features, load_config

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
DEFAULT_MODEL = MODELS_DIR / "final_mlp.keras"
DEFAULT_PREPROCESSOR = MODELS_DIR / "preprocessor.joblib"
THRESHOLD_FILE = MODELS_DIR / "threshold.json"  # {"threshold": 0.37}, chosen on validation
SAMPLE_PATH = ROOT / "configs" / "sample_client.json"
BENCHMARK_PATH = ROOT / "experiments" / "inference_benchmark.json"
LEAKY_COLUMNS = ("duration", "y")  # unknown before a call / the target itself

# Raw input schema of UCI bank-full.csv after dropping the post-call `duration` column.
NUMERIC_FIELDS = {  # name: (min, max)
    "age": (17, 120), "balance": (-100000, 1000000), "day": (1, 31),
    "campaign": (1, 100), "pdays": (-1, 1000), "previous": (0, 300),
}
CATEGORICAL_FIELDS = {
    "job": ["admin.", "blue-collar", "entrepreneur", "housemaid", "management", "retired",
            "self-employed", "services", "student", "technician", "unemployed", "unknown"],
    "marital": ["divorced", "married", "single"],
    "education": ["primary", "secondary", "tertiary", "unknown"],
    "default": ["no", "yes"],
    "housing": ["no", "yes"],
    "loan": ["no", "yes"],
    "contact": ["cellular", "telephone", "unknown"],
    "month": ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"],
    "poutcome": ["failure", "other", "success", "unknown"],
}
FIELD_ORDER = ["age", "job", "marital", "education", "default", "balance", "housing", "loan",
               "contact", "day", "month", "campaign", "pdays", "previous", "poutcome"]


def validate_record(record: dict) -> dict:
    """Check one raw record and return a clean copy; raise ``ValueError`` with a clear message.

    The post-call ``duration`` field (and the target ``y``) are ignored if supplied,
    because they are not available before a call is placed.
    """
    clean, problems = {}, []
    for name in FIELD_ORDER:
        if name not in record or record[name] in (None, ""):
            problems.append(f"missing field '{name}'")
            continue
        value = record[name]
        if name in NUMERIC_FIELDS:
            try:
                value = float(value)
            except (TypeError, ValueError):
                problems.append(f"'{name}' must be a number, got {value!r}")
                continue
            lo, hi = NUMERIC_FIELDS[name]
            if not lo <= value <= hi:
                problems.append(f"'{name}'={value} outside plausible range [{lo}, {hi}]")
                continue
        else:
            value = str(value).strip().lower()
            if value not in CATEGORICAL_FIELDS[name]:
                problems.append(f"'{name}'={value!r} not one of {CATEGORICAL_FIELDS[name]}")
                continue
        clean[name] = value
    if problems:
        raise ValueError("Invalid client record: " + "; ".join(problems))
    return clean


class Predictor:
    """Loads model + preprocessor once; scores raw client records."""

    def __init__(self, model_path: Path = DEFAULT_MODEL,
                 preprocessor_path: Path = DEFAULT_PREPROCESSOR,
                 threshold_file: Path = THRESHOLD_FILE,
                 data_cfg: Dict = None,
                 threshold_path: Path = None,
                 model=None,
                 preprocessor=None):
        self.model_path = Path(model_path)
        self.preprocessor_path = Path(preprocessor_path)
        self.preprocessor = preprocessor if preprocessor is not None else joblib.load(self.preprocessor_path)
        self.required = list(getattr(self.preprocessor, "feature_names_in_", FIELD_ORDER))
        self.uses_data_cleaning = PREVIOUSLY_CONTACTED in self.required
        self.enforce_schema = self.uses_data_cleaning or set(FIELD_ORDER).issubset(self.required)
        self.data_cfg = data_cfg or load_config()
        thr_path = Path(threshold_path if threshold_path is not None else threshold_file)
        self.threshold = 0.5
        if thr_path.exists():
            self.threshold = float(json.loads(thr_path.read_text(encoding="utf-8"))["threshold"])
        if model is not None:
            self.model = model
        elif self.model_path.suffix == ".joblib":
            self.model = joblib.load(self.model_path)
        else:
            import tensorflow as tf
            self.model = tf.keras.models.load_model(self.model_path)

    def _to_frame(self, raw: Union[Dict, List[Dict], pd.DataFrame]) -> pd.DataFrame:
        if self.enforce_schema:
            records = [raw] if isinstance(raw, dict) else (
                raw.to_dict("records") if isinstance(raw, pd.DataFrame) else list(raw)
            )
            df = pd.DataFrame([validate_record(r) for r in records])
        else:
            df = pd.DataFrame([raw]) if isinstance(raw, dict) else pd.DataFrame(raw)
        if self.uses_data_cleaning:
            df = clean_features(df, self.data_cfg)
        else:
            df = df.drop(columns=[c for c in LEAKY_COLUMNS if c in df.columns])
        missing = [c for c in self.required if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required fields: {missing}")
        return df[self.required]

    def _proba(self, X) -> np.ndarray:
        if hasattr(self.model, "predict_proba"):
            return np.asarray(self.model.predict_proba(X), dtype="float64")[:, 1]
        try:
            out = self.model.predict(X, verbose=0)
        except TypeError:
            out = self.model.predict(X)
        out = np.asarray(out, dtype="float64")
        return out[:, -1] if out.ndim == 2 and out.shape[1] > 1 else out.ravel()

    def predict(self, raw: Union[Dict, List[Dict], pd.DataFrame]) -> List[Dict]:
        """Return one result dict per input row.

        Keys: ``prediction`` ("yes"/"no"), ``label`` ("yes"/"no"),
        ``p_subscribe``, ``probability_yes``, ``confidence``
        (probability of the predicted label), ``threshold``, ``latency_ms``
        (per-sample: validation + preprocessing + forward pass).
        """
        t0 = time.perf_counter()
        df = self._to_frame(raw)
        X = self.preprocessor.transform(df)
        if hasattr(X, "toarray"):
            X = X.toarray()
        p = self._proba(np.asarray(X, dtype="float32"))
        ms = (time.perf_counter() - t0) * 1000 / len(df)
        out = []
        for pi in p:
            yes = pi >= self.threshold
            label = "yes" if yes else "no"
            prob = round(float(pi), 4)
            out.append({
                "prediction": label,
                "label": label,
                "p_subscribe": prob,
                "probability_yes": prob,
                "confidence": round(float(pi if yes else 1 - pi), 4),
                "threshold": round(self.threshold, 4),
                "latency_ms": round(ms, 3),
            })
        return out

    def benchmark(self, raw: Union[Dict, pd.DataFrame], n: int = 200) -> Dict[str, float]:
        """Single-sample latency (median/mean/p95) and model + preprocessor size on disk."""
        if isinstance(raw, pd.DataFrame):
            rows = raw.sample(min(n, len(raw)), random_state=0).to_dict("records")
        else:
            rows = [raw] * n
        self.predict(rows[0])  # warm-up
        times = []
        for r in rows:
            t0 = time.perf_counter()
            self.predict(r)
            times.append((time.perf_counter() - t0) * 1000)
        size_bytes = sum(
            p.stat().st_size for p in (self.model_path, self.preprocessor_path) if p.exists()
        )
        return {
            "n_runs": len(rows),
            "latency_ms_median": round(float(np.median(times)), 3),
            "latency_ms_mean": round(float(np.mean(times)), 3),
            "latency_ms_p95": round(float(np.percentile(times, 95)), 3),
            "size_on_disk_kb": round(size_bytes / 1024, 1),
            "model_size_mb": round(self.model_path.stat().st_size / 1e6, 4)
            if self.model_path.exists() else None,
            "preprocessor_size_mb": round(self.preprocessor_path.stat().st_size / 1e6, 4)
            if self.preprocessor_path.exists() else None,
            "total_size_mb": round(size_bytes / 1e6, 4),
        }


@lru_cache(maxsize=1)
def _default_predictor() -> Predictor:
    return Predictor()


def predict(records: Union[Dict, List[Dict], pd.DataFrame]) -> Union[Dict, List[Dict]]:
    """Single entry point: raw record(s) in, prediction + confidence out."""
    out = _default_predictor().predict(records)
    return out[0] if isinstance(records, dict) else out


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description="Predict term-deposit subscription.")
    ap.add_argument("--input", type=Path, help=".json (one client or list)")
    ap.add_argument("--csv", type=Path, help=".csv file with raw client rows")
    ap.add_argument("--benchmark", action="store_true", help="measure latency and artifact size")
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--preprocessor", type=Path, default=DEFAULT_PREPROCESSOR)
    a = ap.parse_args()
    pred = Predictor(a.model, a.preprocessor)
    if a.benchmark:
        record = json.loads(SAMPLE_PATH.read_text(encoding="utf-8"))
        result = pred.benchmark(record)
        BENCHMARK_PATH.parent.mkdir(parents=True, exist_ok=True)
        BENCHMARK_PATH.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result, indent=2))
    elif a.csv:
        raw = pd.read_csv(a.csv, sep=None, engine="python")
        res = pred.predict(raw)
        print(json.dumps(res, indent=2))
    elif a.input:
        if a.input.suffix == ".json":
            raw = json.loads(a.input.read_text(encoding="utf-8"))
        else:  # UCI csv is ';'-separated
            raw = pd.read_csv(a.input, sep=None, engine="python")
        res = pred.predict(raw)
        print(json.dumps(res[0] if isinstance(raw, dict) else res, indent=2))
    else:
        ap.error("provide --input, --csv or --benchmark")


if __name__ == "__main__":
    main()
