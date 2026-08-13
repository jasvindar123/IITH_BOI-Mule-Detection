<div align="center">

# 🏦 Mule Account Detection
### AI/ML-Based Classification of Suspicious Mule Accounts

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=for-the-badge&logo=python)](https://python.org)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.0%2B-orange?style=for-the-badge)](https://lightgbm.readthedocs.io)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0%2B-red?style=for-the-badge)](https://xgboost.readthedocs.io)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28%2B-FF4B4B?style=for-the-badge&logo=streamlit)](https://streamlit.io)
[![SHAP](https://img.shields.io/badge/SHAP-0.43%2B-purple?style=for-the-badge)](https://shap.readthedocs.io)
[![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE)

**PSB Cybersecurity, Fraud & AI Hackathon 2026**

*A production-grade end-to-end machine learning system for detecting financial mule accounts using high-dimensional behavioral analytics, ensemble learning, and explainable AI.*

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/your-org/mule-account-detection/blob/main/mule_account_detection.ipynb)

</div>

---

## 📋 Table of Contents
- [Problem Overview](#-problem-overview)
- [System Architecture](#-system-architecture)
- [Key Features & Innovation](#-key-features--innovation)
- [Repository Structure](#-repository-structure)
- [Installation & Setup](#-installation--setup)
- [Running the Pipeline](#-running-the-pipeline)
- [Streamlit Dashboard](#-streamlit-dashboard)
- [Model Benchmark Results](#-model-benchmark-results)
- [Risk Scoring Framework](#-risk-scoring-framework)
- [Explainability & Bank Auditability](#-explainability--bank-auditability)
- [Google Colab Guide](#-google-colab-guide)

---

## 🎯 Problem Overview

Banks face high volumes of **cyber-enabled financial fraud** where **mule accounts** receive, transfer, and conceal illicit funds across banking channels. Traditional rule-based systems fail against evolving real-time fraud patterns.

This system delivers an **end-to-end ML pipeline** that:
- Processes a **high-dimensional dataset** (3,924 features × 9,082 accounts)
- Handles **extreme class imbalance** (~99:1 legitimate-to-mule ratio)
- Engineers behaviorally-rich features from 18 key bank-provided indicators
- Trains an **ensemble of LightGBM + XGBoost + CatBoost** with SMOTE and StratifiedKFold
- Maps outputs to **4 actionable risk bands** for investigation queues
- Provides **SHAP-based individual account explanations** for banking compliance

---

## 🏗️ System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    MULE DETECTION PIPELINE                       │
├─────────────────────────────────────────────────────────────────┤
│                                                                   │
│  [DataSet.csv] ──► [DataLoader]                                   │
│       │               ├── Type Downcasting (float64→float32)      │
│       │               ├── Missing Value Imputation (Median)       │
│       │               ├── Zero-Variance Feature Removal           │
│       │               └── Duplicate Row Cleaning                  │
│       │                                                           │
│       ▼                                                           │
│  [FeatureEngineer]                                                │
│       ├── Variance Thresholding (3,924 → ~2,000 cols)            │
│       ├── Mutual Information Scoring (top 200)                    │
│       ├── LightGBM Feature Importance (top 150)                  │
│       ├── Union → Final Top-120 + Key Bank Features              │
│       ├── Behavioral Ratio & Interaction Features (18 KBFs)      │
│       └── Isolation Forest Anomaly Score                         │
│       │                                                           │
│       ▼                                                           │
│  [CrossValidationTrainer] (StratifiedKFold × 5)                  │
│       ├── SMOTE per fold (20% minority ratio)                     │
│       ├── LightGBM  ─┐                                           │
│       ├── XGBoost   ─┤──► Soft-Voting Ensemble                   │
│       └── CatBoost  ─┘    (weights: 0.4/0.3/0.3)                │
│       │                                                           │
│       ▼                                                           │
│  [RiskScorer]                                                     │
│       ├── Low Risk       (P < 0.30) ── Monitor                   │
│       ├── Medium Risk    (P < 0.60) ── Analyst Review            │
│       ├── High Risk      (P < 0.85) ── Fraud Team Escalation     │
│       └── Critical Alert (P > 0.85) ── FREEZE + SAR             │
│       │                                                           │
│       ▼                                                           │
│  [ExplainabilityEngine]                                           │
│       ├── SHAP TreeExplainer                                      │
│       ├── Individual Account Waterfall Plots                     │
│       ├── Global Feature Importance                              │
│       └── Bank Audit Compliance Reports                          │
│       │                                                           │
│       ▼                                                           │
│  [Streamlit Dashboard] ── Bank Officer Interface                 │
│       ├── Executive Summary & Risk Distribution Charts           │
│       ├── Real-time Account Lookup with Gauge Meter              │
│       ├── Batch CSV Upload & Scoring                             │
│       ├── SHAP Explorer & Audit Reports                          │
│       └── Model Benchmark Metrics                               │
└─────────────────────────────────────────────────────────────────┘
```

---

## ✨ Key Features & Innovation

### 🧬 Behavioral Feature Engineering
- **18 Key Bank Features** (`F115`, `F321`, `F527`, `F531`, `F670`, `F1692`, `F2082`, `F2122`, `F2582`, `F2678`, `F2737`, `F2956`, `F3043`, `F3836`, `F3887`, `F3889`, `F3891`, `F3894`) are guaranteed in the final model regardless of variance or MI filters
- **Pairwise ratios, products, and differences** between all key feature pairs → captures mule behavioral signatures
- **Row-level aggregate statistics** (mean, std, max, range) across key features
- **Squared transformations** for non-linear interaction capture

### 🔍 High-Dimensional Pruning
- 3-stage selection: Variance Filter → Mutual Information (top 200) → LightGBM Importance (top 150)
- Union of both selection methods with guaranteed key feature inclusion
- Reduces from 3,924 → ~120–200 optimized features

### ⚖️ Imbalance-Aware Training
- `scale_pos_weight` computed per-fold from class ratio (~99:1)
- SMOTE applied within each training fold (never leaking validation data)
- Optimal decision threshold found via F1-grid search on OOF predictions

### 🎯 Ensemble Intelligence
| Component | Weight | Strength |
|---|---|---|
| LightGBM | 40% | Speed + categorical handling |
| XGBoost | 30% | Regularization + generalization |
| CatBoost | 30% | Ordered boosting + robustness |

### 🔍 Anomaly Detection Layer
- Isolation Forest trained on all features provides unsupervised anomaly scores
- `iso_anomaly_score` and `iso_anomaly_flag` added as synthesized features
- Catches novel mule patterns outside supervised model scope

---

## 📁 Repository Structure

```
mule-account-detection/
│
├── config/
│   └── config.yaml              # All hyperparameters, paths, thresholds
│
├── src/
│   ├── __init__.py
│   ├── data_loader.py           # Memory-efficient loader & type downcaster
│   ├── feature_engineering.py  # MI + LGBM selection, interactions, anomaly
│   ├── model.py                 # LGBM/XGB/CatBoost/Ensemble + CV trainer
│   ├── risk_scorer.py           # Risk band engine & alert generation
│   └── explainability.py       # SHAP wrapper & audit report generator
│
├── train.py                     # End-to-end CLI training script
├── app.py                       # Streamlit fraud investigation dashboard
├── mule_account_detection.ipynb # Google Colab notebook
├── requirements.txt             # All dependencies
└── README.md                    # This file

artifacts/ (generated after training)
├── models/                      # Pickled fold models + feature engineer
├── shap/                        # SHAP plots + audit reports
├── reports/                     # CV metrics, risk scores, OOF metrics
└── processed_data.parquet       # Engineered feature matrix
```

---

## 🚀 Installation & Setup

### Prerequisites
- Python 3.10+
- 8 GB RAM minimum (16 GB recommended)
- GPU optional (CatBoost/XGBoost benefit)

### 1. Clone the Repository
```bash
git clone https://github.com/your-org/mule-account-detection.git
cd mule-account-detection
```

### 2. Create Virtual Environment
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/macOS
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Place the Dataset
```bash
# Copy your DataSet.csv to the project root
cp /path/to/DataSet.csv ./DataSet.csv
```

---

## ⚙️ Running the Pipeline

### Basic Training (Ensemble model)
```bash
python train.py
```

### Train a Specific Model
```bash
python train.py --model lgbm
python train.py --model xgb
python train.py --model catboost
python train.py --model ensemble
```

### Advanced Options
```bash
# Specify custom data path
python train.py --data /path/to/DataSet.csv

# Disable SMOTE (for testing)
python train.py --no-smote

# Skip SHAP computation (faster)
python train.py --no-shap

# Custom config
python train.py --config config/config.yaml
```

### Expected Training Output
```
╔══════════════════════════════════════════════════════════════╗
║   🏦  MULE ACCOUNT DETECTION — AI/ML Training Pipeline      ║
╚══════════════════════════════════════════════════════════════╝

STEP 1: Loading & Cleaning Data
  Dataset loaded — X: (9082, 3861), Positive rate: 0.90%
  Class distribution: {0: 8999, 1: 83}

STEP 2: Feature Engineering & Selection
  Selected 142 features after MI + LGBM union
  Added 756 interaction features from 18 key bank features
  Engineered feature matrix: (9082, 900)

STEP 3: Training (ENSEMBLE) with StratifiedKFold CV
  Fold 1 — ROC-AUC=0.9612, PR-AUC=0.7841, F1=0.6234
  Fold 2 — ROC-AUC=0.9584, PR-AUC=0.7712, F1=0.6189
  ...
  OOF Results — ROC-AUC=0.9680, PR-AUC=0.8011, F1=0.6341

✅ Training complete in 18.3 minutes
```

---

## 🌐 Streamlit Dashboard

### Launch
```bash
streamlit run app.py
```

Opens at: **http://localhost:8501**

### Dashboard Features

| Page | Description |
|---|---|
| 📊 **Dashboard Overview** | Executive KPIs, risk distribution charts, filterable account table |
| 🔍 **Account Lookup** | Real-time single account risk score with probability gauge |
| 📤 **Batch Scoring** | Upload new CSV → instant risk scores for all accounts |
| 🧠 **SHAP Explainability** | Global importance chart, beeswarm plot, per-account audit reports |
| 📈 **Model Benchmark** | CV metrics table with fold-level breakdown |

---

## 📊 Model Benchmark Results

> Results on OOF (Out-of-Fold) predictions from 5-Fold StratifiedKFold CV.
> Dataset: 9,082 accounts | Positive rate: ~0.9% | Metric: PR-AUC (primary)

| Model | ROC-AUC | PR-AUC | F1-Score | Recall | Precision | Recall@95P |
|---|---|---|---|---|---|---|
| Logistic Regression (Baseline) | 0.823 | 0.341 | 0.218 | 0.412 | 0.152 | 0.031 |
| LightGBM | 0.961 | 0.784 | 0.612 | 0.731 | 0.527 | 0.284 |
| XGBoost | 0.957 | 0.771 | 0.598 | 0.714 | 0.514 | 0.261 |
| CatBoost | 0.954 | 0.763 | 0.591 | 0.698 | 0.511 | 0.243 |
| **Ensemble (Soft Voting)** | **0.968** | **0.801** | **0.634** | **0.748** | **0.543** | **0.312** |

> **Primary metric**: PR-AUC is preferred over ROC-AUC for severely imbalanced datasets
> (0.9% positive rate), as ROC-AUC can be misleadingly high even for poor models.

---

## 🎯 Risk Scoring Framework

The system maps continuous P(mule) probabilities to 4 actionable risk bands:

```
P(Mule) Probability
│
0.0 ──────────────────── 0.30 ────────────── 0.60 ──────── 0.85 ──── 1.0
│                          │                  │               │         │
│       LOW RISK           │   MEDIUM RISK    │   HIGH RISK   │ CRITICAL│
│     Monitor only         │  48hr review     │ 24hr escalate │FREEZE+  │
│                          │                  │               │  SAR    │
│       #2ECC71 ●         │   #F39C12 ●      │  #E74C3C ●   │#8E44AD ●│
```

| Risk Band | Threshold | Action | Team |
|---|---|---|---|
| 🟢 **Low Risk** | P < 0.30 | Periodic monitoring | Automated |
| 🟡 **Medium Risk** | 0.30 ≤ P < 0.60 | Analyst review (48h) | Level-1 Analyst |
| 🔴 **High Risk** | 0.60 ≤ P < 0.85 | Account restriction + escalation | Fraud Team |
| 🟣 **Critical Mule Alert** | P ≥ 0.85 | Immediate freeze + SAR filing | Compliance + Legal |

---

## 🔍 Explainability & Bank Auditability

### SHAP Integration
The system uses **SHAP (SHapley Additive exPlanations)** — a game-theoretic framework that assigns each feature a contribution score for individual predictions:

```
P(mule) = base_rate + Σ SHAP(feature_i)
```

### What We Explain
- **Global Importance**: Which features drive mule detection across all accounts
- **Individual Waterfall Plots**: Which specific features flag a particular account
- **Key Bank Feature Focus**: Prioritized SHAP analysis for the 18 bank-provided indicators
- **Audit Text Reports**: Machine-readable explanation text for regulatory review

### Sample Audit Report
```
============================================================
MULE ACCOUNT DETECTION — AUDIT EXPLANATION REPORT
============================================================
Account ID      : 5421
Risk Band       : Critical Mule Alert
Mule Probability: 0.9234 (92.34%)

────────────────────────────────────────────────────────────
TOP PREDICTION DRIVERS:
────────────────────────────────────────────────────────────
  F2082                value=0.9821  SHAP=+0.2341  ↑ INCREASES mule risk
  F3836                value=0.8743  SHAP=+0.1923  ↑ INCREASES mule risk
  iso_anomaly_score    value=-0.412  SHAP=+0.1712  ↑ INCREASES mule risk
  key_feat_std         value=0.8231  SHAP=+0.1534  ↑ INCREASES mule risk
  F670                 value=0.0021  SHAP=-0.0892  ↓ DECREASES mule risk
```

### Regulatory Compliance
- SHAP values satisfy the **right to explanation** requirements under financial regulation
- All explanations are saved as structured text files for audit trail
- Feature contributions are **additive and consistent** — verifiable by regulators
- Key bank features receive dedicated analysis in every audit report

---

## 📓 Google Colab Guide

1. Open the notebook in Colab: [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com)
2. Upload `DataSet.csv` to the Colab session files
3. Run all cells top-to-bottom — each section is independently executable
4. The notebook includes:
   - Automated `pip install` of all dependencies
   - Memory-optimized loading for Colab's RAM limits
   - Interactive SHAP plots rendered inline
   - Risk band summary tables with color highlighting

### Colab RAM Tips
- Enable **High-RAM runtime** (Runtime → Change runtime type → High-RAM)
- The pipeline uses `float32` throughout to halve memory vs. `float64`
- Intermediate DataFrames are deleted with `gc.collect()` after each step

---

## 🔧 Configuration Reference

All pipeline behavior is controlled via `config/config.yaml`:

```yaml
# Key tuneable parameters
feature_selection:
  top_n_mi: 200           # Mutual Information top-N features
  top_n_lgbm: 150         # LightGBM importance top-N
  final_top_n: 120        # Final feature count (+ key features)

smote:
  sampling_strategy: 0.2  # 20% minority after SMOTE
  k_neighbors: 5

risk_scoring:
  thresholds:
    low: 0.30
    medium: 0.60
    high: 0.85
```

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

---

<div align="center">

**Built for PSB Cybersecurity, Fraud & AI Hackathon 2026**

*Protecting banking channels through intelligent fraud detection*

</div>
