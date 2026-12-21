---
title: Bank Marketing Term Deposit Predictor
emoji: 🏦
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 4.44.0
python_version: "3.11"
app_file: app.py
pinned: true
license: cc-by-4.0
short_description: Leak-free Keras MLP predicting term-deposit subscriptions.
---

# Bank Marketing Term Deposit Predictor

Interactive live demo for the **AIE231 Neural Networks** course project (Alamein International University).

- **Model:** Frozen **Model A** (Shallow MLP `[32]`, **1,697** hand-verified parameters, `seed=7`)
- **Dataset:** UCI Bank Marketing (`bank-full.csv`, 45,211 rows, CC BY 4.0) — post-call `duration` dropped
- **Primary Metric (Held-Out Test, evaluated once):** PR-AUC = **0.4294** (vs. `0.4162` Balanced LogReg, `0.1169` Majority)
- **Secondary Test Metrics (`thr=0.7257`):** Positive F1 = **0.4676**, Macro-F1 = **0.6992**, ROC-AUC = **0.7845**, FP = **403** (`−66.3%` vs. default `0.50`)
- **Try a Failure Case:** Click **"Load a known failure case"** inside the app to inspect real misclassified test clients and why pre-call models miss them.
- **Source Code:** [github.com/tarnished693-max/bank-marketing-mlp](https://github.com/tarnished693-max/bank-marketing-mlp)

> **Disclaimer:** Academic decision-support prototype for outbound call prioritization only — not financial advice.
