<div align="center">

# 🏦 Mule Account Detection

### AI/ML-Based Detection of Financial Mule Accounts

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue?style=for-the-badge&logo=python)](https://python.org)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.0%2B-orange?style=for-the-badge)](https://lightgbm.readthedocs.io)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0%2B-red?style=for-the-badge)](https://xgboost.readthedocs.io)
[![CatBoost](https://img.shields.io/badge/CatBoost-1.2%2B-yellow?style=for-the-badge)](https://catboost.ai)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28%2B-FF4B4B?style=for-the-badge&logo=streamlit)](https://streamlit.io)

**BOI CyberShield 2026 | Problem Statement 2**

*A methodologically correct machine learning pipeline for flagging potential financial mule accounts for investigator review.*

</div>

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Key Objective](#-key-objective)
- [Dataset](#-dataset)
- [Methodology](#-methodology)
- [Methodology Corrections](#-methodology-corrections)
- [Features](#-features)
- [Models](#-models)
- [Results](#-results)
- [Limitations](#-limitations)
- [Repository Structure](#-repository-structure)
- [Installation](#-installation)
- [Usage](#-usage)
- [Streamlit Dashboard](#-streamlit-dashboard)
- [Disclaimer](#-disclaimer)

---

## 🎯 Overview

Banks face high volumes of cyber-enabled financial fraud where **mule accounts** receive, transfer, and conceal illicit funds across banking channels. This project develops a machine learning pipeline to assign each account a **mule risk score** for prioritised investigator review.

The pipeline emphasises **methodological correctness** over headline performance numbers. A lower but defensible score is better than a suspiciously high one. Every design decision is documented and auditable.

---

## 🏹 Key Objective

**Binary classification:** Given anonymised account-level features, predict whether an account is a mule (`F3924 = 1`) or legitimate (`F3924 = 0`).

The model outputs a continuous **mule risk probability** that can be thresholded to rank accounts for investigator prioritisation. The threshold controls the precision/recall tradeoff and should be calibrated to operational capacity.

---

## 📦 Dataset

| Property | Value |
|---|---|
| Source | Bank of India / Hackathon-provided dataset |
| Accounts | 9,082 |
| Features | 3,924 anonymised features (`F1` … `F3924`) |
| Target column | `F3924` (1 = mule, 0 = legitimate) |
| Mule accounts | 81 (0.89%) |
| Imbalance ratio | approximately 1 : 111 |
| File | `DataSet.csv` (~116 MB, not committed — see [Installation](#-installation)) |

### Feature Types

- **Numeric features** — the vast majority of the 3,924 columns
- **String/categorical features** — `F2230`, `F3886`, `F3888`, `F3889`, `F3890`, `F3891`, `F3892`, `F3893`
- **Date feature** — `F3888` (account opening date, confirmed format `MM-DD-YYYY`)
- **18 bank-specified golden features** — `F115`, `F321`, `F527`, `F531`, `F670`, `F1692`, `F2082`, `F2122`, `F2582`, `F2678`, `F2737`, `F2956`, `F3043`, `F3836`, `F3887`, `F3889`, `F3891`, `F3894`

---

## 🔬 Methodology

```
DataSet.csv
    │
    ▼
Stratified 80/20 Train/Test Split  ← test set LOCKED immediately
    │
    ▼
Train-Only Cleaning
    ├── Drop features with >80% missing (threshold from train only)
    ├── Drop near-constant features (>99% same value, train only)
    ├── Drop all-NA columns (train only)
    └── Drop exact-duplicate columns (train only)
    │
    ▼
Categorical Encoding (fit on train only)
    ├── Date column F3888 → acct_age_days + acct_open_month
    └── Remaining strings → ordinal LabelEncoder
    │
    ▼
MW-AUC Leakage Scan (training data only)
    ├── Compute Mann-Whitney AUC for every feature
    ├── AUC > 0.90 (not golden) → classified as HIGHLY SUSPICIOUS
    ├── Config A (Conservative): remove 330 suspicious features
    └── Config B (Full): keep all features [reported separately]
    │
    ▼
5-Fold Stratified Cross-Validation
    ├── Constant imputation (fill = −9999, not median)
    ├── SelectKBest(f_classif, k=300) fitted INSIDE each fold
    ├── No resampling inside fold: class weighting (scale_pos_weight ≈ 111)
    └── Models: LightGBM, XGBoost, CatBoost, Logistic Regression
    │
    ▼
Evidence-Based Model Selection
    └── Ensemble used only if gain > half of fold std dev
    │
    ▼
Threshold Selection (one-time, from combined OOF predictions)
    └── Threshold frozen — not touched again
    │
    ▼
Final Model (full training set, frozen hyperparameters)
    │
    ▼
One-Time Test Evaluation
```

---

## 🛠 Methodology Corrections

This notebook explicitly corrects errors from an earlier version. Key corrections:

| Error | Correction Applied |
|---|---|
| Feature selection run on full training set before CV | Selection fitted **inside each CV fold** |
| Threshold optimised per validation fold, then averaged | Single threshold from **combined OOF predictions** |
| CV model used different hyperparameters than final model | Final model uses **frozen CV hyperparameters** |
| Weaker ensemble selected over stronger individual model | Model selected by **evidence only** |
| Leaky features identified by high AUC alone | Features **classified** as suspicious / uncertain / legitimate |
| Date column parsed with `dayfirst=True` (unverified) | Format confirmed **MM-DD-YYYY** from data inspection |
| Business claims made without cost/policy information | Only alert-ranking discussed; no automated actions claimed |

> **Core Principle:** Everything that learns from data is fitted inside the fold training portion only. This includes imputation, feature selection, and resampling.

---

## 🔧 Features

### Cleaning (train-derived thresholds only)
- High-missingness removal (>80%)
- Near-constant feature removal (>99% same value)
- Exact-duplicate column removal

### Date Engineering
- `F3888` (account opening date, MM-DD-YYYY confirmed) → `acct_age_days`, `acct_open_month`

### Leakage Scan
- Mann-Whitney AUC computed on training data for every feature
- 330 features flagged as highly suspicious (AUC > 0.90)
- **Config A** (used for final model): these features removed
- **Config B**: these features kept — scores higher but provenance uncertain

### Selection (inside each CV fold)
- `SelectKBest(f_classif, k=300)` — k=300 gave best signal/stability balance

---

## 🤖 Models

All three gradient boosting models were evaluated:

| Model | Imbalance Strategy | Feature Selection |
|---|---|---|
| **LightGBM** | `scale_pos_weight=111` | `SelectKBest(f_classif, k=300)` inside fold |
| **XGBoost** | `scale_pos_weight=111` | `SelectKBest(f_classif, k=300)` inside fold |
| **CatBoost** | `auto_class_weights='Balanced'` | `SelectKBest(f_classif, k=300)` inside fold |
| Logistic Regression | `class_weight='balanced'` | `SelectKBest(f_classif, k=200)` inside fold |

**Ensemble:** Soft voting of all three GBDTs was evaluated. It was adopted only if the OOF PR-AUC gain exceeded half of the fold standard deviation — otherwise the best individual model was used.

### Key hyperparameters (LightGBM — frozen)
```python
n_estimators=800, learning_rate=0.05, num_leaves=31,
feature_fraction=0.3, bagging_fraction=0.8, bagging_freq=5,
min_child_samples=20, lambda_l1=2.0, lambda_l2=2.0,
early_stopping_rounds=50
```

---

## 📊 Results

> **⚠️ Small-sample caveat:** The test set contains only **16 mule accounts**.  
> Each correct or missed mule equals **6.25% of recall**.  
> Single-number precision/recall/F1 estimates have very high uncertainty.  
> These results should **not** be interpreted as stable operational benchmarks.

### Evaluation Metrics (reported from test set)
- **Primary metric:** PR-AUC (preferred over ROC-AUC for severely imbalanced datasets)
- **Secondary metrics:** ROC-AUC, Precision, Recall, F1 at frozen OOF-derived threshold

Run `python train.py` to obtain actual metric values — they are saved to `artifacts/test_results.json`.

### Cross-Validation Findings
- **5-fold StratifiedKFold** with approximately 13 mule validation examples per fold
- Fold PR-AUC **variance is high** by design — a single observation shifts recall by ~7.7%
- Train PR-AUC near 1.0 is **expected** GBDT behaviour with ~52 training mules, not a sign of leakage
- Seed sensitivity is moderate (reported honestly in the notebook)

### Leakage Investigation
- 330 features with training MW-AUC > 0.90 were removed in Config A
- Feature semantics are unavailable — these cannot be definitively confirmed as post-investigation flags
- Config B (suspicious features kept) produces higher CV scores but with uncertain provenance

---

## ⚠️ Limitations

1. **Only 81 positive examples** — any performance estimate has wide confidence intervals
2. **Only 16 mules in test set** — single-number metrics are unreliable for operational benchmarking
3. **Feature semantics unknown** — 330 removed features may or may not be truly leaky
4. **No temporal validation** — `F3888` is account opening date, not a prediction horizon
5. **SMOTE unstable** — with ~52 training mules per fold, SMOTE is fragile and was not adopted
6. **Seed sensitivity moderate** — ensemble partially mitigates but does not eliminate this
7. **No cost/policy constraints** — actual operating thresholds require business and regulatory context

---

## 📁 Repository Structure

```
mule-account-detection/
│
├── BOI_MuleDetection_Corrected.ipynb   # Primary analysis document (source of truth)
│
├── train.py                            # Standalone training script (mirrors notebook)
├── app.py                              # Streamlit fraud investigation dashboard
│
├── config/
│   └── config.yaml                     # Pipeline parameters (used by app.py)
│
├── requirements.txt                    # Python dependencies
├── .gitignore                          # Git ignore rules
└── README.md                           # This file

artifacts/  (generated by train.py — not committed)
├── test_results.json                   # Final test metrics
├── oof_pr_curve.png                    # OOF precision-recall curve
├── test_results.png                    # Confusion matrix + ROC curve
└── shap_summary.png                    # SHAP feature importance (if --no-shap not set)
```

> **`DataSet.csv`** is not committed (116 MB). See [Installation](#-installation) for how to obtain it.

---

## 🚀 Installation

### Prerequisites
- Python 3.9+
- 8 GB RAM minimum (16 GB recommended for the full feature scan)

### 1. Clone the Repository
```bash
git clone https://github.com/your-org/mule-account-detection.git
cd mule-account-detection
```

### 2. Create a Virtual Environment
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux / macOS
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Obtain the Dataset
The dataset (`DataSet.csv`) is provided by the hackathon organisers and is not committed to this repository.

Place `DataSet.csv` in the project root:
```
mule-account-detection/
└── DataSet.csv   ← place here
```

The dataset contains 9,082 accounts × 3,925 columns (including the target `F3924`).

---

## ⚙️ Usage

### Run the Full Training Pipeline
```bash
python train.py
```

This reproduces the corrected notebook pipeline end-to-end:
1. Loads and splits the dataset
2. Performs train-only cleaning and encoding
3. Runs the MW-AUC leakage scan (cached to `train_aucs.csv` after first run)
4. Runs 5-fold CV experiments for baseline, feature selection, and model benchmarking
5. Selects the final model (individual or ensemble) by evidence
6. Optimises and freezes the decision threshold from OOF predictions
7. Evaluates the final model on the locked test set (one-time)
8. Saves results to `artifacts/`

**Expected runtime:** 20–60 minutes depending on hardware (leakage scan ≈ 3 min, each CV experiment ≈ 3–10 min).

### Options
```bash
python train.py --data /path/to/DataSet.csv   # custom data path
python train.py --no-shap                     # skip SHAP (faster)
python train.py --config-b                    # use Config B (suspicious features kept)
python train.py --output-dir results/         # custom output directory
```

### View Results
```bash
cat artifacts/test_results.json
```

### Run the Jupyter Notebook
Open `BOI_MuleDetection_Corrected.ipynb` in Jupyter or Google Colab for the full interactive analysis with inline explanations and plots.

---

## 🌐 Streamlit Dashboard

The dashboard (`app.py`) is a fraud investigation interface for bank officers.

### Launch
```bash
streamlit run app.py
```

Opens at **http://localhost:8501**

### Prerequisites
The dashboard reads pre-computed results from `artifacts/`. Run `python train.py` first to populate these outputs.

### Dashboard Pages

| Page | Description |
|---|---|
| 📊 **Dashboard Overview** | Risk band distribution, account table, filters |
| 🔍 **Account Lookup** | Risk score and recommended action for a single account |
| 📤 **Batch Scoring** | Upload a CSV for bulk risk scoring |
| 🧠 **SHAP Explainability** | Feature importance plots and audit reports |
| 📈 **Model Benchmark** | CV and test metrics from the last training run |

> **Note:** Batch scoring and single account scoring require model artifacts from `train.py`. The dashboard displays a clear prompt to run training if artifacts are not found.

---

## ⚖️ Disclaimer

This project is developed for **educational and research purposes** as part of the BOI CyberShield 2026 hackathon.

- It is **not financial advice** and must not be used as the basis for automated financial decisions.
- All model outputs are **risk indicators for investigator review only** — not grounds for autonomous account actions.
- Actual operating thresholds, fraud policies, and compliance requirements are subject to regulatory, legal, and business constraints not captured here.
- Performance estimates have **wide uncertainty** due to the small number of positive examples (81 mule accounts; 16 in the test set).
