#!/usr/bin/env python3
"""
train.py
--------
End-to-end training script for the BOI Mule Account Detection pipeline.
Faithfully reproduces the methodology of BOI_MuleDetection_Corrected.ipynb.

Usage:
    python train.py
    python train.py --data /path/to/DataSet.csv
    python train.py --no-shap        # skip SHAP (faster)
    python train.py --config-b       # use Config B (suspicious features kept)

Methodology (matches the corrected notebook exactly):
    1. Stratified 80/20 train/test split  — test set locked immediately
    2. Train-only cleaning (missingness, near-constant, all-NA, duplicate cols)
    3. Date engineering (MM-DD-YYYY confirmed) + ordinal encoding (fit on train)
    4. MW-AUC leakage scan on training data → cached to train_aucs.csv
    5. Config A (conservative): remove AUC > 0.90 suspicious features
    6. 5-fold StratifiedKFold CV with ALL preprocessing inside each fold:
       - Constant imputation (fill=-9999)
       - SelectKBest(f_classif, k=300) fitted on fold training portion only
       - Class weighting (scale_pos_weight)
    7. Evidence-based model selection (ensemble only if gain > ½ fold std)
    8. Threshold selected from combined OOF — frozen
    9. Final model trained on full training set with frozen hyperparameters
   10. One-time test set evaluation with frozen threshold

Results:
    Saved to artifacts/test_results.json and artifacts/oof_results.json
"""

import gc
import json
import os
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", 20)

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import (
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    precision_recall_curve,
    confusion_matrix,
    roc_curve,
)

import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier, Pool

try:
    from imblearn.over_sampling import SMOTE
    from imblearn.under_sampling import RandomUnderSampler
    IMBLEARN = True
except ImportError:
    IMBLEARN = False
    print("Note: imbalanced-learn not installed. SMOTE/undersampling disabled.")

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    print("Note: shap not installed. SHAP explainability will be skipped.")

import argparse

# ─────────────────────────────────────────────────────────────────────────────
# Constants (matching the corrected notebook)
# ─────────────────────────────────────────────────────────────────────────────

SEED = 42
N_FOLDS = 5
TARGET = "F3924"
DATE_COL = "F3888"
AUC_CACHE = "train_aucs.csv"
MISS_THRESH = 0.80
LEAK_THR = 0.90
BEST_K = 300

# 18 bank-specified golden features (confirmed legitimate, max AUC ≈ 0.65)
GOLDEN = [
    "F115", "F321", "F527", "F531", "F670", "F1692", "F2082", "F2122",
    "F2582", "F2678", "F2737", "F2956", "F3043", "F3836", "F3887",
    "F3889", "F3891", "F3894",
]

# String/categorical columns identified in data audit
STR_COLS_ALL = ["F2230", "F3886", "F3888", "F3889", "F3890", "F3891", "F3892", "F3893"]

np.random.seed(SEED)
plt.style.use("seaborn-v0_8-whitegrid")

RESULTS = []


def log(exp_id, feat_method, n_feat, resample, model_name, res, notes=""):
    RESULTS.append({
        "id": exp_id,
        "features": feat_method,
        "n_feat": n_feat,
        "resample": resample,
        "model": model_name,
        "oof_prauc":  round(res["oof_prauc"], 4),
        "mean_val":   round(res["mean_val"], 4),
        "std_val":    round(res["std_val"], 4),
        "mean_train": round(res["mean_train"], 4),
        "gap":        round(res["mean_gap"], 4),
        "notes":      notes,
    })


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="Train BOI Mule Account Detection (corrected pipeline)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--data", type=str, default=None,
        help="Path to DataSet.csv (default: auto-detect)",
    )
    parser.add_argument(
        "--no-shap", action="store_true",
        help="Skip SHAP computation",
    )
    parser.add_argument(
        "--config-b", action="store_true",
        help="Use Config B (keep all features including suspicious ones)",
    )
    parser.add_argument(
        "--output-dir", type=str, default="artifacts",
        help="Directory to save outputs (default: artifacts/)",
    )
    return parser.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Step 1 — Load Dataset
# ─────────────────────────────────────────────────────────────────────────────

def find_data(override=None):
    """Auto-detect DataSet.csv: CLI override → Kaggle → local."""
    if override and os.path.exists(override):
        return override
    # Kaggle environment
    if os.path.exists("/kaggle/input"):
        for d, _, fs in os.walk("/kaggle/input"):
            for f in fs:
                if f.endswith(".csv"):
                    return os.path.join(d, f)
    # Local fallbacks
    for candidate in ["DataSet.csv", "../DataSet.csv"]:
        if os.path.exists(candidate):
            return candidate
    raise FileNotFoundError(
        "DataSet.csv not found. Place it in the project root or pass --data /path/to/DataSet.csv"
    )


def load_data(data_path):
    print(f"\n{'='*60}")
    print("STEP 1: Load Dataset")
    print(f"{'='*60}")
    print(f"  Reading: {data_path}")
    df = pd.read_csv(data_path, index_col=0, low_memory=False)
    print(f"  Shape: {df.shape}")
    print(f"  Dtypes: {df.dtypes.value_counts().to_dict()}")
    assert TARGET in df.columns, f"Target column '{TARGET}' not found."
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Step 2 — Target Analysis
# ─────────────────────────────────────────────────────────────────────────────

def analyse_target(df):
    print(f"\n{'='*60}")
    print("STEP 2: Target Analysis")
    print(f"{'='*60}")
    y_all = df[TARGET].astype(int)
    n_pos = y_all.sum()
    n_neg = (y_all == 0).sum()
    n_tot = len(y_all)
    spw = n_neg // n_pos
    print(f"  Total: {n_tot:,}  |  Mule (1): {n_pos}  |  Legit (0): {n_neg:,}")
    print(f"  Mule rate: {n_pos/n_tot*100:.2f}%  |  Imbalance ratio: 1:{spw}")
    print(f"  scale_pos_weight = {spw}")
    return spw


# ─────────────────────────────────────────────────────────────────────────────
# Step 3 — Temporal Investigation & Date Format
# ─────────────────────────────────────────────────────────────────────────────

def confirm_date_format(df):
    """Verify date column format. Corrects previous notebook's dayfirst=True error."""
    dates = df[DATE_COL].dropna()
    second_parts = dates.apply(
        lambda x: int(str(x).split("-")[1]) if "-" in str(x) else 0
    )
    n_second_gt12 = (second_parts > 12).sum()
    if n_second_gt12 > 0:
        date_format = "%m-%d-%Y"
        print(f"  ✓  Date format confirmed: MM-DD-YYYY  (dayfirst=False)")
        print(f"     Previous notebook used dayfirst=True — that was incorrect.")
    else:
        date_format = None
        print("  Date format ambiguous — date features will not be created.")
    return date_format


# ─────────────────────────────────────────────────────────────────────────────
# Step 4 — Stratified Train/Test Split
# ─────────────────────────────────────────────────────────────────────────────

def split_data(df):
    print(f"\n{'='*60}")
    print("STEP 4: Stratified Train/Test Split (80/20)")
    print(f"{'='*60}")
    X_full = df.drop(columns=[TARGET])
    y_full = df[TARGET].astype(int)

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X_full, y_full, test_size=0.20, stratify=y_full, random_state=SEED
    )
    X_train_raw = X_train_raw.reset_index(drop=True)
    X_test_raw = X_test_raw.reset_index(drop=True)
    y_train = y_train.reset_index(drop=True).values
    y_test = y_test.reset_index(drop=True).values

    print(f"  Train: {X_train_raw.shape}  mules={y_train.sum()}  legit={(y_train==0).sum()}")
    print(f"  Test : {X_test_raw.shape}   mules={y_test.sum()}   legit={(y_test==0).sum()}")
    print(f"  ⚠️  {y_test.sum()} mules in test → each = {100/y_test.sum():.1f}% of recall.")
    print("  ✅  TEST SET IS NOW LOCKED.")
    return X_train_raw, X_test_raw, y_train, y_test


# ─────────────────────────────────────────────────────────────────────────────
# Step 5 — Train-Only Cleaning
# ─────────────────────────────────────────────────────────────────────────────

def clean_train_only(X_train_raw, X_test_raw):
    """All cleaning thresholds derived from training data only."""
    print(f"\n{'='*60}")
    print("STEP 5: Train-Only Cleaning")
    print(f"{'='*60}")
    X_tr = X_train_raw.copy()
    X_te = X_test_raw.copy()

    # High missingness (>80%, from train)
    miss_tr = X_tr.isna().mean()
    high_miss = miss_tr[miss_tr > MISS_THRESH].index.tolist()
    X_tr = X_tr.drop(columns=high_miss)
    X_te = X_te.drop(columns=high_miss)
    print(f"  High-missingness (>{MISS_THRESH*100:.0f}%, train): {len(high_miss)} cols dropped")

    # Near-constant (>99% same value, train only)
    nc_cols = []
    for col in X_tr.select_dtypes(include=[np.number]).columns:
        vals = X_tr[col].dropna()
        if len(vals) == 0 or vals.value_counts(normalize=True).iloc[0] > 0.99:
            nc_cols.append(col)
    X_tr = X_tr.drop(columns=nc_cols)
    X_te = X_te.drop(columns=nc_cols)
    print(f"  Near-constant (>99%, numeric, train): {len(nc_cols)} cols dropped")

    # All-NA (train)
    all_na = X_tr.columns[X_tr.isna().all()].tolist()
    X_tr = X_tr.drop(columns=all_na)
    X_te = X_te.drop(columns=all_na)
    print(f"  All-NA (train): {len(all_na)} cols dropped")

    # Exact duplicate columns (train, first 100 rows as fingerprint)
    seen, dup_cols = {}, []
    for col in X_tr.select_dtypes(include=[np.number]).columns:
        h = tuple(X_tr[col].fillna(-1e9).values.round(6)[:100])
        if h in seen:
            dup_cols.append(col)
        else:
            seen[h] = col
    X_tr = X_tr.drop(columns=dup_cols)
    X_te = X_te.drop(columns=dup_cols)
    print(f"  Duplicate columns (train): {len(dup_cols)} dropped")
    print(f"  After cleaning: train={X_tr.shape}  test={X_te.shape}")
    return X_tr, X_te


# ─────────────────────────────────────────────────────────────────────────────
# Step 6 — Feature Types & Categorical Encoding
# ─────────────────────────────────────────────────────────────────────────────

def encode_features(X_tr, X_te, date_format):
    """Date engineering and ordinal encoding — fit on train only."""
    print(f"\n{'='*60}")
    print("STEP 6: Categorical Encoding")
    print(f"{'='*60}")

    str_remaining = [c for c in STR_COLS_ALL if c in X_tr.columns]

    # Date engineering (confirmed MM-DD-YYYY)
    if date_format and DATE_COL in X_tr.columns:
        REF = pd.Timestamp("2026-01-01")
        for df_obj in [X_tr, X_te]:
            parsed = pd.to_datetime(df_obj[DATE_COL], format=date_format, errors="coerce")
            df_obj["acct_age_days"] = (REF - parsed).dt.days.astype(np.float32)
            df_obj["acct_open_month"] = parsed.dt.month.astype(np.float32)
        X_tr = X_tr.drop(columns=[DATE_COL])
        X_te = X_te.drop(columns=[DATE_COL])
        str_remaining = [c for c in str_remaining if c != DATE_COL]
        print(f"  ✓  {DATE_COL} → acct_age_days / acct_open_month (format {date_format})")

    # Ordinal encode remaining string columns (fit on train only)
    cat_col_names = []
    encoders = {}
    for col in str_remaining:
        if col not in X_tr.columns:
            continue
        le = LabelEncoder()
        X_tr[col] = X_tr[col].fillna("__NA__")
        le.fit(X_tr[col].astype(str))
        encoders[col] = le
        X_tr[col] = le.transform(X_tr[col].astype(str)).astype(np.float32)
        X_te[col] = (
            X_te[col].fillna("__NA__").astype(str)
            .map(lambda x, le=le: le.transform([x])[0] if x in le.classes_ else np.nan)
            .astype(np.float32)
        )
        cat_col_names.append(col)

    all_cols = list(X_tr.columns)
    cat_col_idx = [all_cols.index(c) for c in cat_col_names if c in all_cols]
    print(f"  Categorical columns encoded: {cat_col_names}")
    print(f"  Categorical column indices: {cat_col_idx}")
    print(f"  Final columns: {X_tr.shape[1]}")
    return X_tr, X_te, cat_col_idx, encoders


# ─────────────────────────────────────────────────────────────────────────────
# Step 7 — Leakage Investigation (MW-AUC scan, training data only)
# ─────────────────────────────────────────────────────────────────────────────

def mw_auc(vals, y):
    """Mann-Whitney AUC — computed on training data only."""
    mask = ~np.isnan(vals)
    if mask.sum() < 20:
        return 0.5
    v, yy = vals[mask], y[mask]
    np_ = int(yy.sum())
    nn_ = int(mask.sum()) - np_
    if np_ == 0 or nn_ == 0:
        return 0.5
    order = np.argsort(v)
    ranks = np.empty(len(v), dtype=np.float64)
    ranks[order] = np.arange(1, len(v) + 1)
    U = float(ranks[yy == 1].sum()) - np_ * (np_ + 1) / 2.0
    auc = U / (np_ * nn_)
    return max(float(auc), 1.0 - float(auc))


def run_leakage_scan(X_tr, y_train):
    """Scan all features. Cache results to avoid re-running."""
    print(f"\n{'='*60}")
    print("STEP 7: Leakage Investigation (MW-AUC scan, train only)")
    print(f"{'='*60}")

    X_tr_num = X_tr.astype(np.float32)

    if os.path.exists(AUC_CACHE):
        print(f"  Loading cached AUC scan from {AUC_CACHE}")
        auc_s = pd.read_csv(AUC_CACHE, index_col=0).iloc[:, 0].sort_values(ascending=False)
        auc_s = auc_s[auc_s.index.isin(X_tr.columns)]
    else:
        print("  Running AUC scan on training data (~3 min)...")
        t0 = time.time()
        aucs = {}
        for i, col in enumerate(X_tr_num.columns):
            if i % 500 == 0:
                print(f"    {i}/{X_tr_num.shape[1]}")
            aucs[col] = mw_auc(X_tr_num[col].values.astype(np.float64), y_train)
        auc_s = pd.Series(aucs).sort_values(ascending=False)
        auc_s.to_csv(AUC_CACHE)
        print(f"  Done in {time.time()-t0:.0f}s → saved to {AUC_CACHE}")

    leaky_detected = [f for f in auc_s[auc_s > LEAK_THR].index if f not in GOLDEN]
    print(f"  AUC > {LEAK_THR} (not golden): {len(leaky_detected)} features — HIGHLY SUSPICIOUS")
    print(f"  AUC 0.70-0.90: {((auc_s > 0.70) & (auc_s <= 0.90)).sum()} features — HIGH SIGNAL")
    golden_max = max((auc_s.get(g, 0) for g in GOLDEN if g in auc_s.index), default=0.0)
    print(f"  Golden features max AUC: {golden_max:.4f}")
    return leaky_detected, auc_s


# ─────────────────────────────────────────────────────────────────────────────
# Step 8 — Build Feature Configurations
# ─────────────────────────────────────────────────────────────────────────────

def build_configs(X_tr, X_te, leaky_detected, cat_col_idx, use_config_b=False):
    print(f"\n{'='*60}")
    print("STEP 8: Build Feature Configurations")
    print(f"{'='*60}")

    # Config A — Conservative: remove suspicious features
    X_tr_A = X_tr.drop(columns=[c for c in leaky_detected if c in X_tr.columns])
    X_te_A = X_te.drop(columns=[c for c in leaky_detected if c in X_te.columns])
    cols_A = list(X_tr_A.columns)
    cat_idx_A = [cols_A.index(c) for c in X_tr.columns[cat_col_idx] if c in cols_A]
    print(f"  Config A (Conservative): {X_tr_A.shape[1]} features")

    # Config B — Full: keep everything
    X_tr_B = X_tr.copy()
    X_te_B = X_te.copy()
    print(f"  Config B (Full):         {X_tr_B.shape[1]} features")
    if use_config_b:
        print("  ⚠️  Using Config B — suspicious features INCLUDED. Results may be inflated.")

    # Convert to numpy for fast CV
    Xtr_A = X_tr_A.astype(np.float32).values
    Xte_A = X_te_A.astype(np.float32).values
    Xtr_B = X_tr_B.astype(np.float32).values
    Xte_B = X_te_B.astype(np.float32).values

    return Xtr_A, Xte_A, cat_idx_A, Xtr_B, Xte_B


# ─────────────────────────────────────────────────────────────────────────────
# Step 9 — Cross-Validation Framework (fold-safe)
# ─────────────────────────────────────────────────────────────────────────────

SKF = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)


def run_cv_safe(X_arr, y_arr, config, cv=None, verbose=True, label=""):
    """
    Truly fold-safe CV.

    ALL preprocessing inside each fold:
    - Constant imputation (fill=-9999)
    - SelectKBest(f_classif, k=300) fitted on fold training portion
    - Resampling on fold training portion
    - Model training

    No threshold optimisation — only threshold-independent metrics reported.
    """
    if cv is None:
        cv = SKF
    n = len(y_arr)
    oof = np.zeros(n)
    val_prs, train_prs = [], []

    for k, (tr_idx, va_idx) in enumerate(cv.split(X_arr, y_arr)):
        Xtr = X_arr[tr_idx].copy()
        Xva = X_arr[va_idx].copy()
        ytr = y_arr[tr_idx].copy()
        yva = y_arr[va_idx]

        # 1. Imputation (constant -9999 — not fitted, no leakage)
        fill = config.get("fill_val", -9999)
        np.nan_to_num(Xtr, nan=fill, copy=False)
        np.nan_to_num(Xva, nan=fill, copy=False)

        # 2. Feature selection INSIDE fold
        cat_idx_here = list(config.get("cat_idx", []))
        sel_method = config.get("sel", "none")
        k_feat = config.get("k", None)

        if sel_method == "kbest_f" and k_feat:
            actual_k = min(k_feat, Xtr.shape[1])
            sel = SelectKBest(f_classif, k=actual_k)
            Xtr = sel.fit_transform(Xtr, ytr)
            Xva = sel.transform(Xva)
            support = sel.get_support(indices=True)
            cat_idx_here = [
                new_i for new_i, orig_i in enumerate(support)
                if orig_i in config.get("cat_idx", [])
            ]

        # 3. Resampling INSIDE fold (training portion only)
        if config.get("resample") == "smote" and IMBLEARN:
            n_pos = int(ytr.sum())
            if n_pos >= 6:
                try:
                    Xtr, ytr = SMOTE(
                        k_neighbors=min(5, n_pos - 1),
                        random_state=SEED,
                    ).fit_resample(Xtr, ytr)
                except Exception:
                    pass
        elif config.get("resample") == "under" and IMBLEARN:
            n_pos = int(ytr.sum())
            ratio = {0: min(n_pos * 10, int((ytr == 0).sum())), 1: n_pos}
            try:
                Xtr, ytr = RandomUnderSampler(
                    sampling_strategy=ratio, random_state=SEED
                ).fit_resample(Xtr, ytr)
            except Exception:
                pass

        # 4. Model
        model = config["make_model"]()

        if isinstance(model, lgb.LGBMClassifier):
            cat_arg = cat_idx_here if cat_idx_here else "auto"
            model.fit(
                Xtr, ytr,
                eval_set=[(Xva, yva)],
                categorical_feature=cat_arg,
                callbacks=[
                    lgb.early_stopping(50, verbose=False),
                    lgb.log_evaluation(-1),
                ],
            )
        elif isinstance(model, xgb.XGBClassifier):
            model.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
        elif isinstance(model, CatBoostClassifier):
            model.fit(
                Pool(Xtr, label=ytr, cat_features=cat_idx_here if cat_idx_here else None),
                eval_set=Pool(Xva, label=yva),
            )
        else:
            # Logistic Regression: scale inside fold
            sc = StandardScaler()
            Xtr_s = sc.fit_transform(Xtr)
            Xva_s = sc.transform(Xva)
            model.fit(Xtr_s, ytr)
            oof[va_idx] = model.predict_proba(Xva_s)[:, 1]
            train_prs.append(average_precision_score(ytr, model.predict_proba(Xtr_s)[:, 1]))
            val_prs.append(average_precision_score(yva, oof[va_idx]))
            continue

        oof[va_idx] = model.predict_proba(Xva)[:, 1]
        val_prs.append(average_precision_score(yva, oof[va_idx]))
        train_prs.append(average_precision_score(ytr, model.predict_proba(Xtr)[:, 1]))

    res = {
        "oof": oof,
        "oof_prauc": average_precision_score(y_arr, oof),
        "val_prs": val_prs,
        "train_prs": train_prs,
        "mean_val": np.mean(val_prs),
        "std_val": np.std(val_prs),
        "mean_train": np.mean(train_prs),
        "mean_gap": np.mean(train_prs) - np.mean(val_prs),
    }
    if verbose:
        print(
            f"  {label:52s}  OOF={res['oof_prauc']:.4f}  "
            f"fold={res['mean_val']:.4f}±{res['std_val']:.4f}  "
            f"gap={res['mean_gap']:.3f}"
        )
    return res


# ─────────────────────────────────────────────────────────────────────────────
# Step 10 — Baseline Models & Experiments
# ─────────────────────────────────────────────────────────────────────────────

def run_experiments(Xtr_A, y_train, cat_idx_A, SPW):
    print(f"\n{'='*60}")
    print("STEP 10: Model Experiments (Config A, class weighting)")
    print(f"{'='*60}")

    # Frozen hyperparameters (matching corrected notebook)
    lgbm_cfg = dict(
        objective="binary", metric="average_precision",
        n_estimators=800, learning_rate=0.05, num_leaves=31,
        feature_fraction=0.3, bagging_fraction=0.8, bagging_freq=5,
        min_child_samples=20, lambda_l1=2.0, lambda_l2=2.0,
        scale_pos_weight=SPW, verbose=-1, random_state=SEED, n_jobs=-1,
    )
    xgb_cfg = dict(
        objective="binary:logistic", eval_metric="aucpr",
        n_estimators=800, learning_rate=0.05, max_depth=4,
        subsample=0.8, colsample_bytree=0.3, min_child_weight=10,
        reg_alpha=2.0, reg_lambda=2.0, scale_pos_weight=SPW,
        tree_method="hist", early_stopping_rounds=50,
        verbosity=0, random_state=SEED, n_jobs=-1,
    )
    cat_cfg = dict(
        iterations=500, learning_rate=0.05, depth=4, l2_leaf_reg=5,
        auto_class_weights="Balanced", eval_metric="PRAUC",
        early_stopping_rounds=50, use_best_model=True,
        random_seed=SEED, verbose=0,
    )

    # Baseline models (all features, Config A)
    print("\nBaseline models (all features, Config A):")
    r_lgbm_base = run_cv_safe(
        Xtr_A, y_train,
        config=dict(make_model=lambda: lgb.LGBMClassifier(**lgbm_cfg), cat_idx=cat_idx_A),
        label="LightGBM — Config A, all features",
    )
    log("B1", "A_all", Xtr_A.shape[1], "class_wt", "LightGBM", r_lgbm_base)

    r_xgb_base = run_cv_safe(
        Xtr_A, y_train,
        config=dict(make_model=lambda: xgb.XGBClassifier(**xgb_cfg)),
        label="XGBoost  — Config A, all features",
    )
    log("B2", "A_all", Xtr_A.shape[1], "class_wt", "XGBoost", r_xgb_base)

    r_cat_base = run_cv_safe(
        Xtr_A, y_train,
        config=dict(make_model=lambda: CatBoostClassifier(**cat_cfg), cat_idx=cat_idx_A),
        label="CatBoost — Config A, all features",
    )
    log("B3", "A_all", Xtr_A.shape[1], "class_wt", "CatBoost", r_cat_base)

    # Feature selection experiments (SelectKBest inside fold)
    print("\nFeature selection experiments (SelectKBest(f_classif), inside fold):")
    for k in [100, 200, 300, 500]:
        r = run_cv_safe(
            Xtr_A, y_train,
            config=dict(
                make_model=lambda: lgb.LGBMClassifier(**lgbm_cfg),
                sel="kbest_f", k=k, cat_idx=cat_idx_A,
            ),
            label=f"LGBM + f_classif k={k}",
        )
        log(f"FS_{k}_kbest_f", "A_kbest_f", k, "class_wt", "LightGBM", r)

    # Model benchmark at k=300
    print(f"\nModel benchmark (k={BEST_K}, Config A, class weighting):")
    r_xgb_sel = run_cv_safe(
        Xtr_A, y_train,
        config=dict(
            make_model=lambda: xgb.XGBClassifier(**xgb_cfg),
            sel="kbest_f", k=BEST_K,
        ),
        label=f"XGBoost  + f_classif k={BEST_K}",
    )
    log("M_XGB", "A_kbest300", BEST_K, "class_wt", "XGBoost", r_xgb_sel)

    r_cat_sel = run_cv_safe(
        Xtr_A, y_train,
        config=dict(
            make_model=lambda: CatBoostClassifier(**cat_cfg),
            sel="kbest_f", k=BEST_K, cat_idx=cat_idx_A,
        ),
        label=f"CatBoost + f_classif k={BEST_K}",
    )
    log("M_CAT", "A_kbest300", BEST_K, "class_wt", "CatBoost", r_cat_sel)

    results_df = pd.DataFrame(RESULTS)
    print("\n── Experiment Table ────────────────────────────────────────────")
    cols_show = ["id", "features", "n_feat", "resample", "model",
                 "oof_prauc", "mean_val", "std_val", "gap"]
    print(results_df[cols_show].sort_values("oof_prauc", ascending=False).to_string(index=False))

    return lgbm_cfg, xgb_cfg, cat_cfg


# ─────────────────────────────────────────────────────────────────────────────
# Step 11 — Evidence-Based Model Selection & Ensemble Analysis
# ─────────────────────────────────────────────────────────────────────────────

def select_model(Xtr_A, y_train, cat_idx_A, lgbm_cfg, xgb_cfg, cat_cfg):
    from scipy.stats import spearmanr

    print(f"\n{'='*60}")
    print("STEP 11: Ensemble Analysis & Evidence-Based Model Selection")
    print(f"{'='*60}")

    cfg_lgbm = dict(
        make_model=lambda: lgb.LGBMClassifier(**lgbm_cfg),
        sel="kbest_f", k=BEST_K, cat_idx=cat_idx_A,
    )
    cfg_xgb = dict(
        make_model=lambda: xgb.XGBClassifier(**xgb_cfg),
        sel="kbest_f", k=BEST_K,
    )
    cfg_cat = dict(
        make_model=lambda: CatBoostClassifier(**cat_cfg),
        sel="kbest_f", k=BEST_K, cat_idx=cat_idx_A,
    )

    print("  Generating OOF predictions for each model...")
    r_L = run_cv_safe(Xtr_A, y_train, cfg_lgbm, verbose=False, label="")
    r_X = run_cv_safe(Xtr_A, y_train, cfg_xgb,  verbose=False, label="")
    r_C = run_cv_safe(Xtr_A, y_train, cfg_cat,  verbose=False, label="")

    oof_L, oof_X, oof_C = r_L["oof"], r_X["oof"], r_C["oof"]

    # Prediction diversity
    rLX = spearmanr(oof_L, oof_X)[0]
    rLC = spearmanr(oof_L, oof_C)[0]
    rXC = spearmanr(oof_X, oof_C)[0]
    print(f"\n  Spearman rank correlation (OOF):")
    print(f"    LGBM↔XGB: {rLX:.4f}  LGBM↔CAT: {rLC:.4f}  XGB↔CAT: {rXC:.4f}")

    # Soft voting
    oof_soft = (oof_L + oof_X + oof_C) / 3
    pr_soft = average_precision_score(y_train, oof_soft)

    print(f"\n  OOF PR-AUC comparison:")
    print(f"    LightGBM (individual): {r_L['oof_prauc']:.4f}")
    print(f"    XGBoost  (individual): {r_X['oof_prauc']:.4f}")
    print(f"    CatBoost (individual): {r_C['oof_prauc']:.4f}")
    print(f"    Soft voting (1/3 each): {pr_soft:.4f}")

    best_individual_pr = max(r_L["oof_prauc"], r_X["oof_prauc"], r_C["oof_prauc"])
    best_individual_nm = ["LightGBM", "XGBoost", "CatBoost"][
        [r_L["oof_prauc"], r_X["oof_prauc"], r_C["oof_prauc"]].index(best_individual_pr)
    ]

    # Evidence-based selection: ensemble only if gain > ½ fold std
    ensemble_gain = pr_soft - best_individual_pr
    use_ensemble = ensemble_gain > r_L["std_val"] * 0.5

    if use_ensemble:
        FINAL_OOF = oof_soft
        FINAL_OOF_PRAUC = pr_soft
        FINAL_LABEL = "Soft Ensemble (LGBM+XGB+CatBoost)"
        print(f"\n  ✓  Ensemble gain ({ensemble_gain:.4f}) > half of fold std → USE soft ensemble")
    else:
        FINAL_OOF = {"LightGBM": oof_L, "XGBoost": oof_X, "CatBoost": oof_C}[best_individual_nm]
        FINAL_OOF_PRAUC = best_individual_pr
        FINAL_LABEL = best_individual_nm
        print(f"\n  →  Ensemble gain ({ensemble_gain:.4f}) ≤ half of fold std → USE best individual")

    print(f"\n  ✅  SELECTED: {FINAL_LABEL}  |  OOF PR-AUC = {FINAL_OOF_PRAUC:.4f}")
    return FINAL_OOF, FINAL_OOF_PRAUC, FINAL_LABEL, use_ensemble, r_L


# ─────────────────────────────────────────────────────────────────────────────
# Step 12 — OOF Threshold Selection (frozen)
# ─────────────────────────────────────────────────────────────────────────────

def select_threshold(y_train, FINAL_OOF, FINAL_OOF_PRAUC, output_dir):
    print(f"\n{'='*60}")
    print("STEP 12: OOF Threshold Selection (frozen)")
    print(f"{'='*60}")

    prec, rec, thrs = precision_recall_curve(y_train, FINAL_OOF)
    f1s = 2 * prec * rec / (prec + rec + 1e-9)
    best_idx = np.argmax(f1s[:-1])

    FROZEN_THR = float(thrs[best_idx])
    FROZEN_F1 = float(f1s[best_idx])

    print(f"  Threshold selected from combined OOF: {FROZEN_THR:.4f}")
    print(f"  OOF F1 at this threshold            : {FROZEN_F1:.4f}")
    print(f"  OOF Precision at this threshold     : {prec[best_idx]:.4f}")
    print(f"  OOF Recall at this threshold        : {rec[best_idx]:.4f}")
    print("  ✅  THRESHOLD FROZEN — will not change before test evaluation.")

    # Save OOF PR curve plot
    os.makedirs(output_dir, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    thr_s = thrs[::max(1, len(thrs) // 200)]
    idx_s = [np.searchsorted(thrs, t) for t in thr_s]
    axes[0].plot(thr_s, f1s[idx_s], lw=2, color="#e74c3c", label="F1")
    axes[0].plot(thr_s, prec[idx_s], lw=2, color="#3498db", label="Precision")
    axes[0].plot(thr_s, rec[idx_s], lw=2, color="#2ecc71", label="Recall")
    axes[0].axvline(FROZEN_THR, ls="--", color="gray", lw=1.5,
                    label=f"Frozen={FROZEN_THR:.3f}")
    axes[0].set_xlabel("Threshold")
    axes[0].set_title("OOF Threshold Curve", fontweight="bold")
    axes[0].legend(fontsize=9)

    axes[1].plot(rec, prec, lw=2, color="#e74c3c",
                 label=f"OOF PR-AUC={FINAL_OOF_PRAUC:.4f}")
    axes[1].fill_between(rec, prec, alpha=0.07, color="#e74c3c")
    axes[1].scatter(rec[best_idx], prec[best_idx], s=100, color="#c0392b", zorder=5)
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("OOF PR Curve", fontweight="bold")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "oof_pr_curve.png"), dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  OOF PR curve saved to {output_dir}/oof_pr_curve.png")

    return FROZEN_THR


# ─────────────────────────────────────────────────────────────────────────────
# Step 13 — Final Model Training & Test Evaluation (one-time)
# ─────────────────────────────────────────────────────────────────────────────

def train_and_evaluate(
    Xtr_A, Xte_A, y_train, y_test,
    FINAL_LABEL, use_ensemble,
    lgbm_cfg, xgb_cfg, cat_cfg,
    cat_idx_A, FROZEN_THR, output_dir,
):
    print(f"\n{'='*65}")
    print("  STEP 13: FINAL TEST EVALUATION  (one-time — test set locked)")
    print(f"{'='*65}")

    # Fit SelectKBest on FULL training set
    Xtr_A_filled = np.where(np.isnan(Xtr_A), -9999, Xtr_A).astype(np.float32)
    Xte_A_filled = np.where(np.isnan(Xte_A), -9999, Xte_A).astype(np.float32)

    sel_final = SelectKBest(f_classif, k=min(BEST_K, Xtr_A_filled.shape[1]))
    Xtr_sel = sel_final.fit_transform(Xtr_A_filled, y_train)
    support_final = sel_final.get_support(indices=True)
    cat_idx_final = [
        new_i for new_i, orig_i in enumerate(support_final)
        if orig_i in cat_idx_A
    ]
    Xte_sel = sel_final.transform(Xte_A_filled)
    print(f"  Features used for final model: {Xtr_sel.shape[1]}")

    # Fit with SAME frozen hyperparameters
    if use_ensemble:
        mL = lgb.LGBMClassifier(**lgbm_cfg)
        mX = xgb.XGBClassifier(**xgb_cfg)
        mC = CatBoostClassifier(**cat_cfg)
        mL.fit(Xtr_sel, y_train,
               categorical_feature=cat_idx_final if cat_idx_final else "auto")
        mX.fit(Xtr_sel, y_train)
        mC.fit(Pool(Xtr_sel, label=y_train,
                    cat_features=cat_idx_final if cat_idx_final else None))
        test_prob = (
            mL.predict_proba(Xte_sel)[:, 1]
            + mX.predict_proba(Xte_sel)[:, 1]
            + mC.predict_proba(Xte_sel)[:, 1]
        ) / 3
    else:
        model_map = {
            "LightGBM": lambda: lgb.LGBMClassifier(**lgbm_cfg),
            "XGBoost":  lambda: xgb.XGBClassifier(**xgb_cfg),
            "CatBoost": lambda: CatBoostClassifier(**cat_cfg),
        }
        m_final = model_map[FINAL_LABEL]()
        if isinstance(m_final, CatBoostClassifier):
            m_final.fit(Pool(Xtr_sel, label=y_train,
                             cat_features=cat_idx_final if cat_idx_final else None))
        elif isinstance(m_final, lgb.LGBMClassifier):
            m_final.fit(Xtr_sel, y_train,
                        categorical_feature=cat_idx_final if cat_idx_final else "auto")
        else:
            m_final.fit(Xtr_sel, y_train)
        test_prob = m_final.predict_proba(Xte_sel)[:, 1]

    # Apply frozen threshold & evaluate
    test_pred = (test_prob >= FROZEN_THR).astype(int)
    test_prauc = average_precision_score(y_test, test_prob)
    test_roc = roc_auc_score(y_test, test_prob)
    test_prec = precision_score(y_test, test_pred, zero_division=0)
    test_rec = recall_score(y_test, test_pred, zero_division=0)
    test_f1 = f1_score(y_test, test_pred, zero_division=0)
    cm = confusion_matrix(y_test, test_pred)

    print(f"\n  ── Final Test Results ──────────────────────────────────────")
    print(f"  Model      : {FINAL_LABEL}")
    print(f"  Threshold  : {FROZEN_THR:.4f} (frozen from OOF)")
    print(f"  PR-AUC     : {test_prauc:.4f}")
    print(f"  ROC-AUC    : {test_roc:.4f}")
    print(f"  Precision  : {test_prec:.4f}")
    print(f"  Recall     : {test_rec:.4f}")
    print(f"  F1         : {test_f1:.4f}")
    print(f"\n  TN={cm[0,0]:4,}  FP={cm[0,1]:3}")
    print(f"  FN={cm[1,0]:4,}   TP={cm[1,1]:3}")
    print(f"\n  Mules correctly flagged: {cm[1,1]}/{y_test.sum()} = {cm[1,1]/y_test.sum()*100:.1f}%")
    print(f"  False alarms on legit  : {cm[0,1]}/{(y_test==0).sum()}")
    print(f"\n  ⚠️  Small-sample caveat:")
    print(f"  Test set contains only {y_test.sum()} mule examples.")
    print(f"  Each correct/missed mule = {100/y_test.sum():.1f}% of recall.")
    print(f"  Single-number precision/recall estimates have high uncertainty.")
    print(f"  Do not interpret as stable operational benchmarks.")

    # Save confusion matrix + ROC curve
    os.makedirs(output_dir, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Reds", ax=axes[0],
        xticklabels=["Pred Legit", "Pred Mule"],
        yticklabels=["True Legit", "True Mule"], annot_kws={"size": 13},
    )
    axes[0].set_title(f"Test Confusion Matrix (thr={FROZEN_THR:.3f})", fontweight="bold")

    fpr, tpr, _ = roc_curve(y_test, test_prob)
    axes[1].plot(fpr, tpr, lw=2, color="#3498db", label=f"ROC-AUC={test_roc:.4f}")
    axes[1].plot([0, 1], [0, 1], "k--", lw=1, alpha=0.4)
    axes[1].set_xlabel("FPR")
    axes[1].set_ylabel("TPR")
    axes[1].set_title("Test ROC Curve", fontweight="bold")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "test_results.png"), dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  Test result plots saved to {output_dir}/test_results.png")

    # Save metrics JSON
    metrics = {
        "model": FINAL_LABEL,
        "threshold": round(FROZEN_THR, 6),
        "test_pr_auc": round(test_prauc, 6),
        "test_roc_auc": round(test_roc, 6),
        "test_precision": round(test_prec, 6),
        "test_recall": round(test_rec, 6),
        "test_f1": round(test_f1, 6),
        "test_mules": int(y_test.sum()),
        "test_total": int(len(y_test)),
        "confusion_matrix": cm.tolist(),
        "small_sample_caveat": (
            f"Only {y_test.sum()} mule examples in test set. "
            "Each correct/missed mule = "
            f"{100/y_test.sum():.1f}% of recall. "
            "Estimates have high uncertainty."
        ),
    }
    metrics_path = os.path.join(output_dir, "test_results.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"  Metrics saved to {metrics_path}")
    return metrics


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    print("\n" + "═" * 65)
    print("  🏦  MULE ACCOUNT DETECTION — Corrected Pipeline")
    print("  BOI CyberShield 2026 | Problem Statement 2")
    print("═" * 65)
    print(f"LightGBM {lgb.__version__} | XGBoost {xgb.__version__} | imblearn={IMBLEARN}")

    # ── Data ──────────────────────────────────────────────────────────────────
    data_path = find_data(args.data)
    df = load_data(data_path)

    SPW = analyse_target(df)

    print(f"\n{'='*60}")
    print("STEP 3: Temporal Investigation & Date Format")
    print(f"{'='*60}")
    date_format = confirm_date_format(df)

    X_train_raw, X_test_raw, y_train, y_test = split_data(df)
    del df
    gc.collect()

    X_tr, X_te = clean_train_only(X_train_raw, X_test_raw)
    del X_train_raw, X_test_raw
    gc.collect()

    X_tr, X_te, cat_col_idx, _ = encode_features(X_tr, X_te, date_format)

    leaky_detected, auc_s = run_leakage_scan(X_tr, y_train)

    Xtr_A, Xte_A, cat_idx_A, Xtr_B, Xte_B = build_configs(
        X_tr, X_te, leaky_detected, cat_col_idx, use_config_b=args.config_b
    )

    # Use Config B if requested, otherwise Config A
    Xtr_use = Xtr_B if args.config_b else Xtr_A
    Xte_use = Xte_B if args.config_b else Xte_A
    cat_idx_use = cat_col_idx if args.config_b else cat_idx_A

    # ── Experiments ───────────────────────────────────────────────────────────
    lgbm_cfg, xgb_cfg, cat_cfg = run_experiments(
        Xtr_use, y_train, cat_idx_use, SPW
    )

    # ── Model Selection ───────────────────────────────────────────────────────
    FINAL_OOF, FINAL_OOF_PRAUC, FINAL_LABEL, use_ensemble, r_L = select_model(
        Xtr_use, y_train, cat_idx_use, lgbm_cfg, xgb_cfg, cat_cfg
    )

    print(f"\n  Frozen pipeline configuration:")
    print(f"    Feature set    : {'Config B (full)' if args.config_b else f'Config A (AUC>{LEAK_THR} removed)'}")
    print(f"    Feature select : SelectKBest(f_classif, k={BEST_K})")
    print(f"    Imputation     : constant fill = -9999")
    print(f"    Resampling     : class_weight / scale_pos_weight={SPW}")
    print(f"    Model          : {FINAL_LABEL}")

    # ── Threshold ─────────────────────────────────────────────────────────────
    FROZEN_THR = select_threshold(y_train, FINAL_OOF, FINAL_OOF_PRAUC, output_dir)

    # ── Final Evaluation ──────────────────────────────────────────────────────
    metrics = train_and_evaluate(
        Xtr_use, Xte_use, y_train, y_test,
        FINAL_LABEL, use_ensemble,
        lgbm_cfg, xgb_cfg, cat_cfg,
        cat_idx_use, FROZEN_THR, output_dir,
    )

    # ── SHAP (optional) ───────────────────────────────────────────────────────
    if not args.no_shap and SHAP_AVAILABLE:
        print(f"\n{'='*60}")
        print("STEP 14: SHAP Feature Importance (optional)")
        print(f"{'='*60}")
        # Prepare data for SHAP
        Xtr_filled = np.where(np.isnan(Xtr_use), -9999, Xtr_use).astype(np.float32)
        sel_shap = SelectKBest(f_classif, k=min(BEST_K, Xtr_filled.shape[1]))
        Xtr_shap = sel_shap.fit_transform(Xtr_filled, y_train)
        m_shap = lgb.LGBMClassifier(**lgbm_cfg)
        m_shap.fit(Xtr_shap, y_train)
        sample_n = min(500, len(Xtr_shap))
        sample_idx = np.random.choice(len(Xtr_shap), sample_n, replace=False)
        try:
            explainer = shap.TreeExplainer(m_shap)
            shap_vals = explainer.shap_values(Xtr_shap[sample_idx])
            sv = shap_vals[1] if isinstance(shap_vals, list) else shap_vals
            fig, axes = plt.subplots(1, 2, figsize=(16, 6))
            plt.sca(axes[0])
            shap.summary_plot(sv, Xtr_shap[sample_idx], plot_type="bar",
                              show=False, max_display=20)
            axes[0].set_title("Mean |SHAP| — Top 20", fontweight="bold")
            plt.sca(axes[1])
            shap.summary_plot(sv, Xtr_shap[sample_idx], show=False, max_display=20)
            axes[1].set_title("SHAP Beeswarm", fontweight="bold")
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, "shap_summary.png"),
                        dpi=120, bbox_inches="tight")
            plt.close()
            print(f"  SHAP summary saved to {output_dir}/shap_summary.png")
            print("  Features shown are PREDICTIVE ASSOCIATIONS — not causal effects.")
        except Exception as e:
            print(f"  SHAP failed: {e}")

    print(f"\n{'═'*65}")
    print("  ✅  TRAINING COMPLETE")
    print(f"{'═'*65}")
    print(f"  PR-AUC  : {metrics['test_pr_auc']:.4f}")
    print(f"  ROC-AUC : {metrics['test_roc_auc']:.4f}")
    print(f"  F1      : {metrics['test_f1']:.4f}")
    print(f"  Outputs → {output_dir}/")


if __name__ == "__main__":
    main()
