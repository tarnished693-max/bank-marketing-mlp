"""Gradio live demo on top of src.predict.Predictor.

    python app/demo.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gradio as gr  # noqa: E402
import pandas as pd  # noqa: E402

from src.predict import Predictor  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FAILURES_CSV = ROOT / "experiments" / "evaluation" / "test" / "failure_cases.csv"
FALLBACK_FAILURES_CSV = ROOT / "experiments" / "eval" / "errors_test_final_mlp.csv"

CATEGORICAL = {
    "job": ["admin.", "blue-collar", "entrepreneur", "housemaid", "management", "retired",
            "self-employed", "services", "student", "technician", "unemployed", "unknown"],
    "marital": ["divorced", "married", "single"],
    "education": ["primary", "secondary", "tertiary", "unknown"],
    "default": ["no", "yes"], "housing": ["no", "yes"],
    "loan": ["no", "yes"], "contact": ["cellular", "telephone", "unknown"],
    "month": ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"],
    "poutcome": ["failure", "other", "success", "unknown"],
}
NUMERIC = {  # name: (default, minimum, maximum)
    "age": (41, 18, 95), "balance": (1500, -8019, 102127),
    "day": (15, 1, 31), "campaign": (2, 1, 63),
    "pdays": (-1, -1, 871), "previous": (0, 0, 275),
}
FIELDS = list(CATEGORICAL) + list(NUMERIC)


def _load_failures() -> pd.DataFrame:
    for path in (FAILURES_CSV, FALLBACK_FAILURES_CSV):
        if path.exists():
            return pd.read_csv(path)
    return pd.DataFrame()


def build_demo(predictor: Predictor) -> gr.Blocks:
    """Create the Blocks UI: one input per raw field, prediction readout, failure cases."""
    failures = _load_failures()

    def score(*values):
        try:
            res = predictor.predict(dict(zip(FIELDS, values)))[0]
        except ValueError as exc:
            raise gr.Error(str(exc))
        label = {"Will subscribe": res["p_subscribe"], "Will not subscribe": 1 - res["p_subscribe"]}
        info = (f"Prediction: **{res['prediction'].upper()}** | confidence {res['confidence']:.1%} | "
                f"threshold {res['threshold']:.2f} | {res['latency_ms']} ms")
        return label, info

    def next_failure(i):
        if failures.empty:
            raise gr.Error("No failure cases found. Run: python -m src.evaluate --split test --final")
        row = failures.iloc[i % len(failures)]
        prob_col = "prob_yes" if "prob_yes" in row else "p_yes"
        expl = f" {row['explanation']}" if "explanation" in row and pd.notna(row["explanation"]) else ""
        note = (f"**Known failure case #{i % len(failures) + 1}** - actual: "
                f"**{'yes' if row['y_true'] else 'no'}**, model P(yes) = {row[prob_col]:.2f} "
                f"({row['error_type']}, {row['category']}).{expl}")
        vals = [row[f] if f in CATEGORICAL else float(row[f]) for f in FIELDS]
        return vals + [note, i + 1]

    with gr.Blocks(title="Bank Marketing - Term Deposit Predictor") as demo:
        gr.Markdown("# Bank Marketing - Term Deposit Predictor\n"
                    "Course project (AIE231). Pre-call features only; not financial advice.")
        inputs = [gr.Dropdown(CATEGORICAL[f], value=CATEGORICAL[f][0], label=f) for f in CATEGORICAL] + [
            gr.Number(value=v[0], minimum=v[1], maximum=v[2], label=f) for f, v in NUMERIC.items()]
        with gr.Row():
            btn = gr.Button("Predict", variant="primary")
            fail_btn = gr.Button("Load a known failure case")
        out_label = gr.Label(label="Subscription probability")
        out_info = gr.Markdown()
        out_note = gr.Markdown()
        counter = gr.State(0)
        btn.click(score, inputs, [out_label, out_info])
        fail_btn.click(next_failure, counter, inputs + [out_note, counter]).then(
            score, inputs, [out_label, out_info]
        )
    return demo


if __name__ == "__main__":
    build_demo(Predictor()).launch()
