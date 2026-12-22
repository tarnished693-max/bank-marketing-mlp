# Bank Marketing Term Deposit Predictor 🏦

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.16-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Keras](https://img.shields.io/badge/Keras-MLP-D00000?style=for-the-badge&logo=keras&logoColor=white)](https://keras.io/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Pandas](https://img.shields.io/badge/Pandas-2.2-150458?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![Gradio](https://img.shields.io/badge/Gradio-Live_Demo-FF7C00?style=for-the-badge&logo=gradio&logoColor=white)](https://huggingface.co/spaces/tarnished212/bank-marketing-mlp)
[![Hugging Face Spaces](https://img.shields.io/badge/🤗_HF_Spaces-Public_Live_Demo-FFD21E?style=for-the-badge)](https://huggingface.co/spaces/tarnished212/bank-marketing-mlp)
[![Status](https://img.shields.io/badge/Milestone-Final_Delivery_v1.0_Ready-brightgreen?style=for-the-badge)](#-project-roadmap)

> **End-to-End Supervised Deep Learning Pipeline for Imbalanced Tabular Classification**  
> **Bank Marketing Term Deposit Predictor** is a modular Multi-Layer Perceptron (MLP) system built on the **UCI Bank Marketing** dataset (`45,211` records). It predicts whether a retail bank client will subscribe to a term deposit (`y = 1`) using pre-call demographic and campaign indicators—combining leak-free preprocessing, class-imbalance mitigation, systematic ablation studies, and a live inference interface.

---

## 📋 Table of Contents
- [Bank Marketing Term Deposit Predictor 🏦](#bank-marketing-term-deposit-predictor-)
  - [📋 Table of Contents](#-table-of-contents)
  - [✨ Key Highlights](#-key-highlights)
  - [🎯 Problem Formulation & Metrics](#-problem-formulation--metrics)
  - [🏗 Architecture & ML Pipeline](#-architecture--ml-pipeline)
    - [Repository Structure](#repository-structure)
    - [End-to-End Pipeline Diagram](#end-to-end-pipeline-diagram)
  - [🚀 Quick Start & Execution](#-quick-start--execution)
    - [Prerequisites](#prerequisites)
    - [1. Clone & Install Dependencies](#1-clone--install-dependencies)
    - [2. Configure Dataset](#2-configure-dataset)
    - [3. Run Training, Evaluation & Demo](#3-run-training-evaluation--demo)
  - [📅 Project Roadmap](#-project-roadmap)
  - [👥 Team Members & Contribution Matrix](#-team-members--contribution-matrix)
  - [🤝 Git Workflow](#-git-workflow)

---

## ✨ Key Highlights

- **Modular Engineering Lifecycle**: Clean separation between data preprocessing (`src/data.py`), neural architectures (`src/models.py`), experiment execution (`src/train.py`), evaluation (`src/evaluate.py`), and single-sample inference (`src/predict.py`).
- **Strict Zero-Leakage Discipline**: Excludes the post-call `duration` feature prior to modeling, enforces stratified `70/15/15` Train/Validation/Test splits before any transformation, and fits `StandardScaler` and `OneHotEncoder` strictly on training folds.
- **Imbalance-Aware Optimization**: Addresses the severe `~88.3% No` vs. `~11.7% Yes` class skew using balanced class weighting and positive-class F1 / Recall / PR-AUC tracking.
- **Progressive MLP Architectures**: Compares trivial and linear baselines against three Keras MLP architectures of increasing complexity, backed by hand-verified parameter counts and a custom `tf.GradientTape` training step.
- **Reproducible Experiment Tracking**: Logs every run, random seed, hyperparameter, and validation metric automatically into `experiments/experiment_log.csv`.

---

## 🎯 Problem Formulation & Metrics

| Component | Specification |
| :--- | :--- |
| **Target User** | Retail bank telemarketing campaign managers prioritizing outbound client calls |
| **Dataset** | [UCI Bank Marketing (`bank-full.csv`)](https://archive.ics.uci.edu/dataset/222/bank+marketing) — `45,211` rows, `15` pre-call features (`duration` dropped) |
| **Input & Output** | Scaled numeric + one-hot encoded categorical vector $\rightarrow$ Single `sigmoid` probability unit |
| **Loss Function** | Binary Cross-Entropy (`binary_crossentropy`) with balanced class weights |
| **Primary Metric** | **PR-AUC** (threshold-independent minority-class ranking under 7.55:1 skew; used for 3-seed model selection). **Secondary:** Positive-Class F1-Score, Positive-Class Recall, Macro-F1, ROC-AUC |
| **Error Cost Trade-off** | False Negatives lose potential term deposit revenue; False Positives cost minor call-agent time |

> [!IMPORTANT]
> **Target Leakage Prevention:** The raw dataset contains a `duration` column (last contact duration in seconds), which is unknown before placing a call and strongly correlates with the target. It is dropped immediately upon loading.

---

## 🏗 Architecture & ML Pipeline

### Repository Structure

```text
bank-marketing-mlp/
├── README.md              # Project overview, setup instructions, and team matrix
├── requirements.txt       # Pinned Python, TensorFlow, and scikit-learn dependencies
├── configs/               # YAML experiment configurations and sample inference payloads
├── data/                  # Dataset setup instructions (raw CSVs excluded via .gitignore)
├── notebooks/             # 01_eda.ipynb, 02_results.ipynb, 03_project_showcase.ipynb (all import src/)
├── src/                   # Core modular Python package
│   ├── data.py            # Leak-free splitting, scaling, encoding, and class weights
│   ├── models.py          # Model A, Model B, Model C architectures & GradientTape step
│   ├── train.py           # Training loop, callbacks, and CSV experiment logger
│   ├── evaluate.py        # Held-out test metrics, confusion matrix, ROC/PR & error analysis
│   └── predict.py         # Single-sample inference pipeline with latency measurement
├── experiments/           # experiment_log.csv and saved training/validation plots
├── models/                # Final saved Keras model (.keras) and fitted preprocessor (.joblib)
├── app/                   # Interactive Gradio live inference web interface
└── report/                # Technical report PDF and presentation slides
```

### End-to-End Pipeline Diagram

```mermaid
flowchart LR
    A[Raw CSV
45,211 rows] --> B[Drop 'duration'
& Duplicates]
    B --> C[Stratified Split
70% Train / 15% Val / 15% Test]
    C --> D[Fit Preprocessor on Train Only
StandardScaler + OneHotEncoder]
    D --> E[Baselines
Majority & Logistic]
    D --> F[Keras MLPs
Models A, B & C]
    E & F --> G[Validation Tuning &
4 Ablation Studies]
    G --> H[Held-Out Test Eval &
20-Case Error Analysis]
    H --> I[Saved Model +
Gradio Live Demo]
```

---

## 🚀 Quick Start & Execution

### Prerequisites
- **Python 3.10** or **3.11**: `python --version`
- **Git**: `git --version`

### 1. Clone & Install Dependencies
```powershell
git clone https://github.com/tarnished693-max/bank-marketing-mlp.git
cd bank-marketing-mlp
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure Dataset
Run the download script to fetch `bank-full.csv` from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/222/bank+marketing) into `data/raw/bank-full.csv` (ignored by Git automatically), then run the preprocessing pipeline (`python -m src.reproduce` also auto-downloads the dataset if missing):
```powershell
python data/download_data.py
python -m src.data
```

### 3. Run Baselines, Training, Validation Comparison & Demo
```powershell
# One-command full reproducibility: auto-downloads data (if missing), trains frozen final model & reproduces held-out test metrics
python -m src.reproduce

# Run Week 10 baselines (Trivial & Balanced Logistic Regression) on validation
python -m src.baselines

# Train Models A, B, and C end to end (logged to experiments/experiment_log.csv)
python -m src.train --config configs/model_a.yaml --save-model
python -m src.train --config configs/model_b.yaml --save-model
python -m src.train --config configs/model_c.yaml --save-model

# Verify hand parameter counts & compare Baselines vs Models A, B, C on validation
python -m src.compare_models

# Run 3-seed stability study (seeds 42, 7, 123) and save final candidate + threshold
python -m src.select_final_model

# Run one-factor-at-a-time hyperparameter sweeps & ablations
python -m src.train --config configs/baseline.yaml --study all
python -m src.imbalance_ablation
python -m src.run_ablations
python -m src.architecture_diagrams

# Bonus: Export frozen model to TFLite (FP32 & INT8) and benchmark size/latency
python -m src.optimize_model

# Run full unit test suite (46 tests — also automated via .github/workflows/ci.yml)
python -m pytest -v

# Evaluate the frozen final model on the held-out test set (one-time final evaluation)
python -m src.evaluate --model models/final_mlp.keras --split test --final

# Measure single-sample & batch inference latency + disk size
python -m src.predict --benchmark

# Run single-sample or unseen-clients CLI inference, or launch the local Gradio demo
python -m src.predict --input configs/sample_client.json
python -m src.predict --input configs/unseen_clients.json
python app/demo.py
```

- **Public Live Demo (zero install):** https://huggingface.co/spaces/tarnished212/bank-marketing-mlp
- **Full Project Walkthrough Notebook:** `notebooks/03_project_showcase.ipynb`

---

## 📊 Week 11 Validation Results (Baselines vs. Models A, B & C)

> [!NOTE]
> All results below are measured strictly on the **validation split** (`6,782` rows, `seed=42`). The held-out **test split** remains locked until final model freeze in Week 13.

| Model | Params (Hand = Keras) | Val Accuracy | Val Precision (Yes) | Val Recall (Yes) | Val F1 (Yes) | Val ROC-AUC | Val PR-AUC | Val F1 (Tuned Thr) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Trivial Baseline (Majority)** | `0` | `0.8829` | `0.0000` | `0.0000` | `0.0000` | `0.5000` | `0.1171` | `0.0000` |
| **Logistic Regression (Balanced)** | `52` | `0.7539` | `0.2686` | `0.6398` | `0.3784` | `0.7755` | `0.4224` | `0.4536` |
| **Model A — Shallow MLP `[32]`** (`R015`) | `1,697` ✅ | `0.8130` | `0.3370` | `0.6171` | `0.4359` | `0.7926` | `0.4464` | `0.4929` |
| **Model B — Deeper MLP `[128, 64, 32]` + Drop(0.3)** (`R016`) | `17,025` ✅ | `0.8189` | `0.3476` | `0.6234` | `0.4463` | `0.7988` | `0.4554` | `0.4913` |
| **Model C — Tuned MLP `[64, 32]` + Drop(0.5)** (`R017`) | `5,441` ✅ | `0.8057` | `0.3292` | `0.6360` | `0.4338` | `0.8005` | `0.4487` | `0.4873` |

*Key Week 11 findings:*
- **Model A beats both baselines**: Adding a single 32-unit ReLU hidden layer (`1,697` params) improves Validation F1 by `+0.0575` (`0.3784 → 0.4359`), ROC-AUC by `+0.0171`, and PR-AUC by `+0.0240` over Balanced Logistic Regression.
- **Regularization addresses mild overfitting**: Model A (`dropout=0.0`) shows a growing train/val AUC gap after epoch ~15 (`experiments/curves/R015_model_a_seed42.png`), while Dropout in Models B and C further improves validation ROC-AUC (`0.7988` / `0.8005`) and PR-AUC (`0.4554` / `0.4487`).
- Full tables and plots: `experiments/week11_val_comparison.csv`, `experiments/hand_param_counts.csv`, `experiments/curves/models_val_comparison.png`, and `experiments/eval/roc_pr_val_week11.png`.

### Week 12 Multi-Seed Stability Study (`seeds = 42, 7, 123`, Validation Only)

| Model | Params | Val PR-AUC (`mean ± std`) | Val ROC-AUC (`mean ± std`) | Val F1 @ 0.50 (`mean ± std`) | Val F1 Tuned (`mean ± std`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Model A — Shallow MLP `[32]`** (`R018`–`R020`) | `1,697` | **`0.4497 ± 0.0042`** | `0.7948 ± 0.0021` | `0.4175 ± 0.0161` | `0.4885 ± 0.0039` |
| **Model B — Deeper MLP `[128, 64, 32]`** (`R021`–`R023`) | `17,025` | `0.4486 ± 0.0094` | **`0.7969 ± 0.0018`** | **`0.4331 ± 0.0142`** | **`0.4912 ± 0.0038`** |
| **Model C — Tuned MLP `[64, 32]`** (`R024`–`R026`) | `5,441` | `0.4440 ± 0.0049` | `0.7949 ± 0.0068` | `0.4243 ± 0.0085` | `0.4838 ± 0.0046` |

*Key Week 12 findings:*
- **Why multi-seed validation matters**: On `seed=42` alone, Model B led on PR-AUC (`0.4554`) and Model C led on ROC-AUC (`0.8005`). Across 3 seeds, **Model A (`1,697` params)** matches the 10× larger Model B on PR-AUC with less than half the variance (`±0.0042` vs. `±0.0094`), while aggressive `Dropout(0.5)` in Model C slightly lowers mean PR-AUC.
- **Frozen candidate artifacts**: `models/final_mlp.keras`, `models/threshold.json`, `configs/final_model.yaml`, `experiments/final_3seed_val_summary.csv`, `experiments/curves/multiseed_stability_comparison.png`, and the executed results notebook `notebooks/02_results.ipynb`.

### One-Factor-at-a-Time Hyperparameter Sweeps (`R027`–`R038`, Validation Only)

Reference config (`configs/baseline.yaml`): `[64, 32]`, Dropout `0.3`, ReLU, Adam `1e-3`, batch size `256`, `seed=42`.

| Study | Factor Value | Run ID | Epochs | Val ROC-AUC | Val PR-AUC | Val F1 (Yes) | Val Recall (Yes) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Learning Rate** | `1e-4` | `R027` | `100` | `0.7892` | `0.4388` | `0.4123` | `0.6423` |
| **Learning Rate** | `1e-3` *(ref)* | `R028` | `48` | **`0.7979`** | `0.4469` | `0.4249` | `0.6222` |
| **Learning Rate** | `1e-2` | `R029` | `14` | `0.7943` | **`0.4508`** | **`0.4539`** | `0.5919` |
| **Batch Size** | `64` | `R030` | `42` | `0.7977` | `0.4414` | **`0.4389`** | **`0.6474`** |
| **Batch Size** | `256` *(ref)* | `R031` | `48` | **`0.7979`** | **`0.4469`** | `0.4249` | `0.6222` |
| **Batch Size** | `1024` | `R032` | `37` | `0.7927` | `0.4462` | `0.4196` | `0.6423` |
| **Optimizer** | `sgd` (`lr=1e-3`) | `R033` | `9` | `0.5406` | `0.1350` | `0.1906` | `0.2846` |
| **Optimizer** | `sgd_momentum` (`0.9`) | `R034` | `87` | `0.7728` | `0.4119` | `0.3904` | **`0.6247`** |
| **Optimizer** | `adam` *(ref)* | `R035` | `48` | **`0.7979`** | **`0.4469`** | **`0.4249`** | `0.6222` |
| **Depth** | `[64]` (`3,393` params) | `R036` | `39` | `0.7983` | `0.4532` | `0.4376` | `0.6159` |
| **Depth** | `[64, 32]` (`5,441` params) | `R037` | `48` | `0.7979` | `0.4469` | `0.4249` | `0.6222` |
| **Depth** | `[128, 64, 32]` (`17,025` params) | `R038` | `39` | **`0.7988`** | **`0.4554`** | **`0.4463`** | **`0.6234`** |

*Optimizer evidence:* At the fixed reference learning rate (`1e-3`), plain `SGD` stalls near random (`ROC-AUC 0.5406`), adding `momentum=0.9` recovers strongly (`0.7728`), and `Adam` clearly wins on both convergence speed and validation metrics (`ROC-AUC 0.7979`, `PR-AUC 0.4469`). Sweep plots: `experiments/curves/sweep_{learning_rate,batch_size,optimizer,architecture_depth}.png`.

### Class-Imbalance & L2 Regularization Ablations (`R039`–`R044`, Validation Only)

| Study | Variant / Value | Run ID | Recall (No) | Recall (Yes) | Precision (Yes) | Val F1 (Yes) | Val ROC-AUC | Val PR-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Imbalance (MLP)** | `no_handling` | `R039` | `0.9855` | `0.2141` | `0.6615` | `0.3235` | `0.7955` | `0.4494` |
| **Imbalance (MLP)** | `class_weights` | `R040` | `0.8268` | `0.6222` | `0.3227` | **`0.4249`** | `0.7979` | `0.4469` |
| **Imbalance (MLP)** | `oversampling` *(train only)* | `R041` | `0.7998` | **`0.6725`** | `0.3081` | `0.4226` | **`0.7991`** | `0.4413` |
| **L2 Regularization** | `l2 = 0.0` *(ref)* | `R042` | — | `0.6222` | `0.3227` | `0.4249` | `0.7979` | — |
| **L2 Regularization** | `l2 = 1e-4` | `R043` | — | **`0.6373`** | `0.3407` | `0.4441` | **`0.8038`** | — |
| **L2 Regularization** | `l2 = 1e-3` | `R044` | — | `0.6058` | **`0.3698`** | **`0.4592`** | `0.8028` | — |

*Ablation takeaways:*
- **Imbalance handling is essential for positive recall**: Without mitigation (`R039`), the MLP misses `78.6%` of real subscribers (`recall_yes = 0.2141`). Balanced `class_weights` (`R040`) nearly triples positive recall (`0.6222`) and lifts F1 by `+0.1014` without inflating training set size; `oversampling` (`R041`) pushes recall further (`0.6725`) at higher training cost (`55,890` vs. `31,647` train rows).
- **Mild L2 weight decay boosts generalization**: Adding `l2 = 1e-4` (`R043`) achieves the highest validation ROC-AUC (`0.8038`), while `l2 = 1e-3` (`R044`) lifts default-threshold F1 to `0.4592`.
- Architecture diagram with verified per-layer output shapes and hand parameter counts: `experiments/curves/mlp_architectures_diagram.png`. Plots: `experiments/curves/ablation_imbalance.png`, `experiments/curves/ablation_l2.png`.

---

## 🏆 Final Held-Out Test Set Results (Evaluated Once Only)

> [!IMPORTANT]
> **Strict Test-Set Discipline:** The held-out test set (`6,782` unseen clients) was unlocked **exactly once** after freezing `models/final_mlp.keras` (Model A, `1,697` params, `seed=7`) and its validation-tuned decision threshold (`0.7257`), audited in `experiments/test_access_log.txt`. Reproduce in one command via `python -m src.reproduce`.

| Model (Held-Out Test Split) | Accuracy | Prec / Rec / F1 (No) | Prec / Rec / F1 (Yes) | Macro-F1 | ROC-AUC | PR-AUC *(Primary)* | FP / FN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Trivial Majority Baseline** | `0.8831` | `0.8831 / 1.0000 / 0.9379` | `0.0000 / 0.0000 / 0.0000` | `0.4690` | `0.5000` | `0.1169` | `0 / 793` |
| **Balanced Logistic Regression** | `0.7523` | `0.9407 / 0.7679 / 0.8456` | `0.2657 / 0.6343 / 0.3745` | `0.6100` | `0.7653` | `0.4162` | `1,390 / 290` |
| **Final MLP (`final_mlp.keras`, thr=`0.7257`)** | **`0.8775`** | `0.9288 / 0.9327 / 0.9308` | **`0.4753 / 0.4603 / 0.4676`** | **`0.6992`** | **`0.7845`** | **`0.4294`** | **`403 / 428`** |

- **Error Analysis & Tested Fix (`experiments/evaluation/test/error_analysis.md`)**: At the default `0.50` threshold, class weighting caused `1,195 FP` vs. `289 FN` (`F1=0.404`). Applying the validation-tuned threshold (`0.7257`) cut False Positives by **66.3%** (`1,195 → 403`) and lifted Test F1 to **`0.4676`** (`+0.0931` over Balanced Logistic Regression). All 20 inspected test failure cases with categories and explanations are saved in `experiments/evaluation/test/failure_cases.csv`.
- **End-to-End Inference Benchmark (`experiments/inference_benchmark.csv`)**: Median single-sample latency **`53.7 ms`** (`0.459 ms/sample` batched), total disk footprint **`47.3 KB`** (`41.0 KB` model + `6.3 KB` preprocessor).

---

## ⚡ Bonus Engineering: Public Live Demo, TFLite Optimization & Automated CI

0. **Deployed Public Demo (Hugging Face Spaces — 100% Free Static In-Browser Inference)**:
   - **Live URL:** https://huggingface.co/spaces/tarnished212/bank-marketing-mlp
   - Runs the **exact exported Keras Model A weights (`1,697` params)** and **train-fitted `StandardScaler` + `OneHotEncoder`** directly in JavaScript (`max diff vs. Keras = 2.95e-8`, `32.5 KB` bundle, `<0.1 ms` latency, zero cold start).
   - Includes **3 one-click unseen clients** and **"Load a known failure case"** cycling through all **20 held-out test failure cases**.
   - Source files: `hf_space/static/` (`index.html`, `model_bundle.json`, `README.md`).

1. **Model-Size & Inference-Speed Optimization (`src/optimize_model.py`, `experiments/optimization_benchmark.csv`)**:

| Runtime Variant | Artifact | Disk Size | Size Reduction | Median Latency (CPU) | Speedup vs. Keras | Val ROC-AUC | Val PR-AUC | Max Prob Drift |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Keras FP32** | `final_mlp.keras` | `41.00 KB` | `0.0%` | `2.6585 ms` | `1.0×` | `0.7968` | `0.4544` | `0.000000` |
| **TFLite FP32** | `final_mlp_fp32.tflite` | **`7.93 KB`** | **`-80.7%`** | **`0.0054 ms`** | **`492.3×`** | `0.7968` | `0.4544` | **`0.000000`** |
| **TFLite INT8** | `final_mlp_int8.tflite` | **`3.23 KB`** | **`-92.1%`** | **`0.0062 ms`** | **`428.8×`** | `0.7970` | `0.4539` | `0.016389` |

2. **Unit Tests & Continuous Integration (`.github/workflows/ci.yml`)**: **46 automated pytest unit tests** covering zero-leakage preprocessing, hand parameter counts, `GradientTape`, training/experiment logging, held-out test lock enforcement, raw-input inference, and TFLite conversion parity run automatically on every push and pull request.
3. **Deliverables in `report/`**: Technical white-paper report ([report/technical_report.pdf](report/technical_report.pdf)) and 13-slide final presentation deck ([report/presentation.pptx](report/presentation.pptx)).

---

## 📅 Project Roadmap

| Milestone | Target | Deliverables | Status |
| :--- | :---: | :--- | :---: |
| **1. Proposal & Setup** | Week 9 | Problem formulation, dataset validation, primary metric, modular GitHub repo | ✅ **Done** |
| **2. EDA & Baselines** | Week 10 | Exploratory data analysis notebook, leak-free splits, trivial & linear baselines | ✅ **Done** |
| **3. Neural Models** | Weeks 11–12 | Models A, B, and C implemented in Keras, hand parameter counts, `GradientTape`, val comparison | ✅ **Done** |
| **4. Tuning, Ablations & Test Eval** | Week 13 | 4 hyperparameter sweeps, 7 ablation studies, 3-seed selection, held-out test eval & 20-case error analysis | ✅ **Done** |
| **5. Final Delivery & Bonus** | Week 14 | Technical report PDF, presentation slides, live Gradio demo, TFLite optimization, 46 CI unit tests, `v1.0` release | ✅ **Done** |

---

## 👥 Team Members & Contribution Matrix (4-Member Squad)

| Team Member | Role & Responsibilities | Assigned Work Packages | GitHub |
| :--- | :--- | :---: | :--- |
| **Yousef Gamal** | **Tech Lead, Baseline/Analysis Engineer & Model Architect** — Repo setup, `configs/`, CI, PR reviews, `01_eda.ipynb`, `02_results.ipynb`, trivial & linear baselines, `src/models.py` (Models A, B & C), hand parameter counts, `GradientTape`, regularization/architecture ablations, final 3-seed run, `src/reproduce.py`, TFLite bonus | **Roles 1, 3 & 4** | [@tarnished693-max](https://github.com/tarnished693-max) |
| **Esraa Gamal** | **Data Engineer** — `src/data.py`, leak-free 70/15/15 splits, scaling/encoding, LogReg & MLP imbalance ablations | **Role 2** | [@esraagamal11mohamed-cell](https://github.com/esraagamal11mohamed-cell) |
| **Ahmed Abdelsalam** | **Experimentation Engineer** — `src/train.py`, CSV experiment tracking (44 runs), learning-curve plots, LR/batch/optimizer/depth sweeps | **Role 5** | [@ahmdjnydy479-code](https://github.com/ahmdjnydy479-code) |
| **Jana Amr** | **Evaluation & Deployment Engineer** — `src/evaluate.py`, `src/evaluate_all.py`, `src/predict.py`, held-out test eval, 20-case error analysis, latency benchmark, `app/demo.py` | **Role 6** | [@Janaelsh3rawy](https://github.com/Janaelsh3rawy) |

---

## 🤝 Git Workflow

Direct pushing to the `main` branch is **restricted**. All team members work on isolated feature branches and merge via reviewed Pull Requests:

```powershell
git checkout -b feature/your-feature-name
# Implement and verify your changes
git add .
git commit -m "feat(scope): concise description of changes"
git push origin feature/your-feature-name
# Open a Pull Request on GitHub for peer review
```
