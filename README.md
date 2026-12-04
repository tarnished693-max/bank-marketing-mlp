# Bank Marketing Term Deposit Predictor 🏦

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.16-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Keras](https://img.shields.io/badge/Keras-MLP-D00000?style=for-the-badge&logo=keras&logoColor=white)](https://keras.io/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Pandas](https://img.shields.io/badge/Pandas-2.2-150458?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![Gradio](https://img.shields.io/badge/Gradio-Live_Demo-FF7C00?style=for-the-badge&logo=gradio&logoColor=white)](https://www.gradio.app/)
[![Status](https://img.shields.io/badge/Milestone-Week_12_Checkpoint_3_Done-brightgreen?style=for-the-badge)](#-project-roadmap)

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
| **Primary Metric** | **Positive-Class F1-Score, Recall & PR-AUC** (preferred over accuracy due to 88.3% majority skew) |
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
├── notebooks/             # 01_eda.ipynb (EDA & baselines), 02_results.ipynb (learning curves)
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
Run the download script to fetch `bank-full.csv` from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/222/bank+marketing) into `data/raw/bank-full.csv` (ignored by Git automatically), then run the preprocessing pipeline:
```powershell
python data/download_data.py
python -m src.data
```

### 3. Run Baselines, Training, Validation Comparison & Demo
```powershell
# Run Week 10 baselines (Trivial & Balanced Logistic Regression) on validation
python -m src.baselines

# Train Models A, B, and C end to end (logged to experiments/experiment_log.csv)
python -m src.train --config configs/model_a.yaml --author "Yousef Gamal" --save-model
python -m src.train --config configs/model_b.yaml --author "Yousef Gamal" --save-model
python -m src.train --config configs/model_c.yaml --author "Yousef Gamal" --save-model

# Verify hand parameter counts & compare Baselines vs Models A, B, C on validation
python -m src.compare_models

# Run Week 12 3-seed stability study (seeds 42, 7, 123) and save final candidate + threshold
python -m src.select_final_model --author "Yousef Gamal"

# Run one-factor-at-a-time hyperparameter sweeps & ablations
python -m src.train --config configs/baseline.yaml --study all --author "Ahmed Abdelsalam"
python -m src.imbalance_ablation --author "Esraa Gamal"
python -m src.run_ablations --author "Jessica"
python -m src.architecture_diagrams

# Run full unit test suite (also automated via .github/workflows/ci.yml)
python -m pytest -v

# Evaluate the frozen final model on the held-out test set (Week 13 — once only!)
python -m src.evaluate --model models/final_mlp.keras --split test --final

# Run single-sample CLI inference or launch the Gradio web demo
python -m src.predict --input configs/sample_client.json
python app/demo.py
```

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
- Full tables and plots: `experiments/week11_val_comparison.csv`, `experiments/hand_param_counts.csv`, `experiments/curves/week11_val_comparison.png`, and `experiments/eval/roc_pr_val_week11.png`.

### Week 12 Multi-Seed Stability Study (`seeds = 42, 7, 123`, Validation Only)

| Model | Params | Val PR-AUC (`mean ± std`) | Val ROC-AUC (`mean ± std`) | Val F1 @ 0.50 (`mean ± std`) | Val F1 Tuned (`mean ± std`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Model A — Shallow MLP `[32]`** (`R018`–`R020`) | `1,697` | **`0.4497 ± 0.0042`** | `0.7948 ± 0.0021` | `0.4175 ± 0.0161` | `0.4885 ± 0.0039` |
| **Model B — Deeper MLP `[128, 64, 32]`** (`R021`–`R023`) | `17,025` | `0.4486 ± 0.0094` | **`0.7969 ± 0.0018`** | **`0.4331 ± 0.0142`** | **`0.4912 ± 0.0038`** |
| **Model C — Tuned MLP `[64, 32]`** (`R024`–`R026`) | `5,441` | `0.4440 ± 0.0049` | `0.7949 ± 0.0068` | `0.4243 ± 0.0085` | `0.4838 ± 0.0046` |

*Key Week 12 findings:*
- **Why multi-seed validation matters**: On `seed=42` alone, Model B led on PR-AUC (`0.4554`) and Model C led on ROC-AUC (`0.8005`). Across 3 seeds, **Model A (`1,697` params)** matches the 10× larger Model B on PR-AUC with less than half the variance (`±0.0042` vs. `±0.0094`), while aggressive `Dropout(0.5)` in Model C slightly lowers mean PR-AUC.
- **Frozen candidate artifacts**: `models/final_mlp.keras`, `models/threshold.json`, `configs/final_model.yaml`, `experiments/final_3seed_val_summary.csv`, `experiments/curves/week12_3seed_stability.png`, and the executed results notebook `notebooks/02_results.ipynb`.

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

*Optimizer evidence:* At the fixed reference learning rate (`1e-3`), plain `SGD` stalls near random (`ROC-AUC 0.5406`), adding `momentum=0.9` recovers strongly (`0.7728`), and `Adam` clearly wins on both convergence speed and validation metrics (`ROC-AUC 0.7979`, `PR-AUC 0.4469`). Sweep plots: `experiments/curves/study_{lr,batch,optimizer,depth}.png`.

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
- Architecture diagram with verified per-layer output shapes and hand parameter counts: `experiments/curves/architectures_diagram.png`. Plots: `experiments/curves/ablation_imbalance.png`, `experiments/curves/ablation_l2.png`.

---

## 📅 Project Roadmap

| Milestone | Target | Deliverables | Status |
| :--- | :---: | :--- | :---: |
| **1. Proposal & Setup** | Week 9 | Problem formulation, dataset validation, primary metric, modular GitHub repo | ✅ **Done** |
| **2. EDA & Baselines** | Week 10 | Exploratory data analysis notebook, leak-free splits, trivial & linear baselines | ✅ **Done** |
| **3. Neural Models** | Weeks 11–12 | Models A, B, and C implemented in Keras, hand parameter counts, `GradientTape`, val comparison | ✅ **Done** |
| **4. Tuning & Ablations** | Week 13 | Hyperparameter studies, 4 ablation experiments, 3-seed run, error analysis | ⏳ Planned |
| **5. Final Delivery** | Week 14 | Tagged `v1.0` repository, technical report PDF, slides, and live demo | ⏳ Planned |

---

## 👥 Team Members & Contribution Matrix (5-Member Squad)

| Team Member | Role & Responsibilities | Assigned Work Packages | GitHub |
| :--- | :--- | :---: | :--- |
| **Yousef Gamal** | **Tech Lead & Baseline/Analysis Engineer** — Repo setup, `configs/`, PR reviews, `01_eda.ipynb`, trivial & linear baselines, Model A, final 3-seed run | **Roles 1 & 3** | [@tarnished693-max](https://github.com/tarnished693-max) |
| **Esraa Gamal** | **Data Engineer** — `src/data.py`, leak-free splits, scaling/encoding, imbalance ablations | **Role 2** | [@esraagamal11mohamed-cell](https://github.com/esraagamal11mohamed-cell) |
| **Jessica Salah** | **Model Architect** — `src/models.py` (Models B & C), hand parameter counts, regularization, `GradientTape` | **Role 4** | [@jessicasaeed12](https://github.com/jessicasaeed12) |
| **Ahmed Abdelsalam** | **Experimentation Engineer** — `src/train.py`, CSV experiment tracking, LR/batch/optimizer studies | **Role 5** | [@ahmdjnydy479-code](https://github.com/ahmdjnydy479-code) |
| **Jana Amr** | **Evaluation & Deployment Engineer** — `src/evaluate.py`, `src/predict.py`, 20-case error analysis, `app/` demo | **Role 6** | [@Janaelsh3rawy](https://github.com/Janaelsh3rawy) |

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
