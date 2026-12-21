---
title: Bank Marketing Term Deposit Predictor
emoji: 🏦
colorFrom: blue
colorTo: green
sdk: static
app_file: index.html
pinned: true
license: cc-by-4.0
short_description: Leak-free Keras MLP (1,697 params) running live in-browser.
---

# Bank Marketing Term Deposit Predictor

Live public browser demo for the **AIE231 Neural Networks** course project (Alamein International University).

Runs the **exact exported Keras Model A weights (`1,697` params)** and **train-fitted `StandardScaler` + `OneHotEncoder`** directly in JavaScript (`max diff vs. Keras = 2.95e-8`, **32.5 KB** total bundle, zero cold-start latency!).

- **Primary Metric (Held-Out Test, evaluated once):** PR-AUC = **0.4294**
- **Secondary Test Metrics (`thr=0.7257`):** Positive F1 = **0.4676**, Macro-F1 = **0.6992**, ROC-AUC = **0.7845**, FP = **403** (`−66.3%` vs. `0.50`)
- **Source Code:** [github.com/tarnished693-max/bank-marketing-mlp](https://github.com/tarnished693-max/bank-marketing-mlp)
