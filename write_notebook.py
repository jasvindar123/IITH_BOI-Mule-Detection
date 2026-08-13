import json

cells = []

def md(src, cell_id):
    return {'cell_type': 'markdown', 'id': cell_id, 'metadata': {}, 'source': src}

def code(src, cell_id):
    return {'cell_type': 'code', 'execution_count': None, 'id': cell_id, 'metadata': {}, 'outputs': [], 'source': src}

# Cell 1: Title
cells.append(md([
    '# 🏦 Mule Account Detection — End-to-End ML Pipeline\n',
    '## PSB Cybersecurity, Fraud & AI Hackathon 2026\n',
    '\n',
    '**Problem**: Classify suspicious mule accounts (F3924=1) vs legitimate (F3924=0).\n',
    '**Dataset**: 9,082 accounts × 3,924 features | ~0.9% positive rate\n',
    '**Pipeline**: Feature Engineering → LightGBM+XGBoost+CatBoost Ensemble → SHAP Explainability → Risk Bands\n',
    '\n',
    '### Table of Contents\n',
    '1. Environment Setup\n',
    '2. Data Loading & Memory Optimization\n',
    '3. Exploratory Data Analysis\n',
    '4. Feature Engineering & Selection\n',
    '5. Model Training with StratifiedKFold CV\n',
    '6. Evaluation & Risk Scoring\n',
    '7. SHAP Explainability'
], 'title'))

# Cell 2: Install
cells.append(md(['## 1. Environment Setup'], 'sec1'))
cells.append(code([
    '!pip install -q lightgbm xgboost catboost shap imbalanced-learn plotly PyYAML pyarrow tqdm\n',
    'print("All packages installed")'
], 'install'))

# Cell 3: Imports
cells.append(code([
    'import gc\n',
    'import os\n',
    'import warnings\n',
    'import numpy as np\n',
    'import pandas as pd\n',
    'import matplotlib.pyplot as plt\n',
    'import seaborn as sns\n',
    'from tqdm import tqdm\n',
    '\n',
    'warnings.filterwarnings("ignore")\n',
    'pd.set_option("display.max_columns", 20)\n',
    '\n',
    'SEED = 42\n',
    'np.random.seed(SEED)\n',
    '\n',
    'KEY_FEATURES = [\n',
    '    "F115", "F321", "F527", "F531", "F670", "F1692", "F2082", "F2122",\n',
    '    "F2582", "F2678", "F2737", "F2956", "F3043", "F3836", "F3887",\n',
    '    "F3889", "F3891", "F3894"\n',
    ']\n',
    'TARGET_COL = "F3924"\n',
    '\n',
    'print("Key bank features:", len(KEY_FEATURES))'
], 'imports'))

# Cell 4: Data Loading
cells.append(md(['## 2. Data Loading & Memory Optimization'], 'sec2'))
cells.append(code([
    '# Option A: Upload from local machine\n',
    '# from google.colab import files; uploaded = files.upload(); DATA_PATH = list(uploaded.keys())[0]\n',
    '\n',
    '# Option B: Mount Google Drive\n',
    '# from google.colab import drive; drive.mount("/content/drive")\n',
    '# DATA_PATH = "/content/drive/MyDrive/DataSet.csv"\n',
    '\n',
    'DATA_PATH = "DataSet.csv"  # Change to your path\n',
    '\n',
    'def load_and_downcast(path):\n',
    '    chunks = []\n',
    '    for chunk in tqdm(pd.read_csv(path, chunksize=2000, low_memory=False, na_values=["NA","na","NaN",""])):\n',
    '        f64 = chunk.select_dtypes(include=["float64"]).columns\n',
    '        chunk[f64] = chunk[f64].astype(np.float32)\n',
    '        i64 = chunk.select_dtypes(include=["int64"]).columns\n',
    '        chunk[i64] = chunk[i64].astype(np.int32)\n',
    '        chunks.append(chunk)\n',
    '    return pd.concat(chunks, ignore_index=True)\n',
    '\n',
    'df_raw = load_and_downcast(DATA_PATH)\n',
    'print("Raw shape:", df_raw.shape)\n',
    'print("Memory:", df_raw.memory_usage(deep=True).sum()/1e6, "MB")'
], 'load'))

# Cell 5: Cleaning
cells.append(code([
    '# Drop unnamed index column\n',
    'unnamed = [c for c in df_raw.columns if str(c).strip() in ("", "Unnamed: 0")]\n',
    'if unnamed: df_raw = df_raw.drop(columns=unnamed)\n',
    '\n',
    '# Drop all-NA columns\n',
    'all_na = df_raw.columns[df_raw.isnull().all()].tolist()\n',
    'df_raw = df_raw.drop(columns=all_na)\n',
    'print("Dropped", len(all_na), "all-NA columns")\n',
    '\n',
    '# Drop duplicates\n',
    'n_b = len(df_raw); df_raw = df_raw.drop_duplicates()\n',
    'print("Dropped", n_b - len(df_raw), "duplicate rows")\n',
    '\n',
    '# Median imputation\n',
    'num_c = df_raw.select_dtypes(include=[np.number]).columns\n',
    'imp_c = [c for c in num_c if c != TARGET_COL]\n',
    'df_raw[imp_c] = df_raw[imp_c].fillna(df_raw[imp_c].median())\n',
    'df_raw = df_raw.fillna(0)\n',
    '\n',
    '# Remove near-zero variance features (protect key features)\n',
    'protected = [f for f in KEY_FEATURES if f in df_raw.columns]\n',
    'feat_cols = [c for c in df_raw.columns if c != TARGET_COL]\n',
    'unprot = [c for c in feat_cols if c not in protected]\n',
    'low_var = df_raw[unprot].var()[df_raw[unprot].var() < 0.001].index.tolist()\n',
    'df_raw = df_raw.drop(columns=low_var)\n',
    'print("Clean shape:", df_raw.shape)'
], 'clean'))

# Cell 6: Split
cells.append(code([
    'y = df_raw[TARGET_COL].astype(np.int8)\n',
    'X = df_raw.drop(columns=[TARGET_COL])\n',
    'del df_raw; gc.collect()\n',
    'print("X:", X.shape)\n',
    'print("Class dist:", y.value_counts().to_dict())\n',
    'print("Positive rate:", round(y.mean()*100, 2), "%")'
], 'split'))

# Cell 7: EDA
cells.append(md(['## 3. Exploratory Data Analysis'], 'sec3'))
cells.append(code([
    'fig, axes = plt.subplots(1, 2, figsize=(14, 5))\n',
    'counts = y.value_counts()\n',
    'colors = ["#2ECC71", "#E74C3C"]\n',
    'axes[0].bar(["Legitimate (0)", "Mule (1)"], counts.values, color=colors, edgecolor="black")\n',
    'axes[0].set_title("Class Distribution", fontsize=14, fontweight="bold")\n',
    'for bar, cnt in zip(axes[0].patches, counts.values):\n',
    '    axes[0].text(bar.get_x()+bar.get_width()/2., bar.get_height()+50,\n',
    '                 str(cnt), ha="center", va="bottom", fontweight="bold")\n',
    'axes[1].pie(counts.values, labels=["Legitimate","Mule"], colors=colors, autopct="%1.2f%%")\n',
    'axes[1].set_title("Class Proportion", fontsize=14, fontweight="bold")\n',
    'plt.tight_layout(); plt.show()\n',
    'print("Imbalance ratio:", round(counts[0]/counts[1], 1), ":1")'
], 'eda1'))

cells.append(code([
    'present_key = [f for f in KEY_FEATURES if f in X.columns]\n',
    'fig, axes = plt.subplots(3, 6, figsize=(20, 12))\n',
    'axes = axes.flatten()\n',
    'for i, feat in enumerate(present_key[:18]):\n',
    '    ax = axes[i]\n',
    '    ax.hist(X.loc[y==0, feat].dropna(), bins=30, alpha=0.6, color="#2ECC71", label="Legit", density=True)\n',
    '    ax.hist(X.loc[y==1, feat].dropna(), bins=30, alpha=0.7, color="#E74C3C", label="Mule", density=True)\n',
    '    ax.set_title(feat, fontsize=10, fontweight="bold")\n',
    '    if i == 0: ax.legend(fontsize=8)\n',
    'plt.suptitle("Key Bank Features Distribution", fontsize=13)\n',
    'plt.tight_layout(); plt.show()'
], 'eda2'))

# Cell 8: Feature Engineering
cells.append(md(['## 4. Feature Engineering & Selection'], 'sec4'))
cells.append(code([
    'from sklearn.feature_selection import mutual_info_classif\n',
    '\n',
    'print("Computing Mutual Information scores (2-3 min)...")\n',
    'n_s = min(5000, len(X))\n',
    'X_s = X.sample(n=n_s, random_state=SEED)\n',
    'y_s = y.loc[X_s.index]\n',
    'mi_scores = mutual_info_classif(X_s, y_s, random_state=SEED)\n',
    'mi_series = pd.Series(mi_scores, index=X.columns).sort_values(ascending=False)\n',
    'mi_features = mi_series.head(200).index.tolist()\n',
    'print("Top MI:", mi_series.head(5).to_dict())\n',
    'print("MI features:", len(mi_features))'
], 'mi'))

cells.append(code([
    'import lightgbm as lgb\n',
    '\n',
    'spw = int((y==0).sum() / max((y==1).sum(), 1))\n',
    'lgb_sel = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.1, num_leaves=31,\n',
    '    scale_pos_weight=spw, n_jobs=-1, random_state=SEED, verbose=-1)\n',
    'lgb_sel.fit(X, y)\n',
    'lgb_imp = pd.Series(lgb_sel.feature_importances_, index=X.columns)\n',
    'lgb_features = lgb_imp.nlargest(150).index.tolist()\n',
    'print("LGBM features:", len(lgb_features))\n',
    'del lgb_sel; gc.collect()'
], 'lgbm_imp'))

cells.append(code([
    'final_features = list(set(mi_features) | set(lgb_features) | set(f for f in KEY_FEATURES if f in X.columns))\n',
    'print("Final feature set:", len(final_features))\n',
    'X_sel = X[final_features].copy()\n',
    '\n',
    'print("Building interaction features...")\n',
    'present_key = [f for f in KEY_FEATURES if f in X_sel.columns]\n',
    'new_feats = {}\n',
    'for i in range(len(present_key)):\n',
    '    for j in range(i+1, len(present_key)):\n',
    '        fi, fj = present_key[i], present_key[j]\n',
    '        eps = 1e-6\n',
    '        new_feats[fi+"_div_"+fj] = (X_sel[fi] / (X_sel[fj].abs()+eps)).astype(np.float32)\n',
    '        new_feats[fj+"_div_"+fi] = (X_sel[fj] / (X_sel[fi].abs()+eps)).astype(np.float32)\n',
    '        new_feats[fi+"_x_"+fj]   = (X_sel[fi] * X_sel[fj]).astype(np.float32)\n',
    '        new_feats[fi+"_m_"+fj]   = (X_sel[fi] - X_sel[fj]).astype(np.float32)\n',
    '\n',
    'key_mat = X_sel[present_key].values.astype(np.float32)\n',
    'new_feats["key_feat_mean"]  = key_mat.mean(axis=1)\n',
    'new_feats["key_feat_std"]   = key_mat.std(axis=1)\n',
    'new_feats["key_feat_max"]   = key_mat.max(axis=1)\n',
    'new_feats["key_feat_range"] = key_mat.max(axis=1) - key_mat.min(axis=1)\n',
    'new_feats["key_feat_sum"]   = key_mat.sum(axis=1)\n',
    'for f in present_key:\n',
    '    new_feats[f+"_sq"] = (X_sel[f]**2).astype(np.float32)\n',
    '\n',
    'X_eng = pd.concat([X_sel, pd.DataFrame(new_feats, index=X_sel.index)], axis=1)\n',
    'print("Added", len(new_feats), "interaction features")\n',
    'del new_feats, key_mat; gc.collect()\n',
    '\n',
    'from sklearn.ensemble import IsolationForest\n',
    'iso = IsolationForest(n_estimators=100, contamination=0.05, n_jobs=-1, random_state=SEED)\n',
    'iso.fit(X_eng)\n',
    'X_eng = X_eng.copy()\n',
    'X_eng["iso_anomaly_score"] = iso.score_samples(X_eng).astype(np.float32)\n',
    'X_eng["iso_anomaly_flag"]  = (iso.predict(X_eng.drop(columns=["iso_anomaly_score"]))==-1).astype(np.int8)\n',
    'print("Final shape:", X_eng.shape)'
], 'feat_eng'))

# Cell 9: Training
cells.append(md(['## 5. Model Training — StratifiedKFold CV + SMOTE + Ensemble'], 'sec5'))
cells.append(code([
    'from sklearn.metrics import (roc_auc_score, average_precision_score, f1_score,\n',
    '    confusion_matrix, precision_recall_curve)\n',
    '\n',
    'def evaluate(y_true, y_proba, threshold=0.5):\n',
    '    y_pred = (y_proba >= threshold).astype(int)\n',
    '    cm = confusion_matrix(y_true, y_pred)\n',
    '    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 1)\n',
    '    prec_a, rec_a, _ = precision_recall_curve(y_true, y_proba)\n',
    '    mask = prec_a >= 0.95\n',
    '    r95 = float(rec_a[mask].max()) if mask.any() else 0.0\n',
    '    return {\n',
    '        "roc_auc": round(roc_auc_score(y_true, y_proba), 4),\n',
    '        "pr_auc":  round(average_precision_score(y_true, y_proba), 4),\n',
    '        "f1":      round(f1_score(y_true, y_pred, zero_division=0), 4),\n',
    '        "recall":  round(tp/(tp+fn+1e-9), 4),\n',
    '        "precision": round(tp/(tp+fp+1e-9), 4),\n',
    '        "recall_at_95p": round(r95, 4)\n',
    '    }\n',
    '\n',
    'def best_threshold(y_true, y_proba):\n',
    '    bt, bf = 0.5, 0.0\n',
    '    for t in np.arange(0.05, 0.95, 0.02):\n',
    '        f = f1_score(y_true, (y_proba>=t).astype(int), zero_division=0)\n',
    '        if f > bf: bf, bt = f, t\n',
    '    return bt\n',
    '\n',
    'print("Evaluation functions ready")'
], 'eval_fn'))

cells.append(code([
    'import xgboost as xgb\n',
    'from catboost import CatBoostClassifier\n',
    'from imblearn.over_sampling import SMOTE\n',
    'from sklearn.model_selection import StratifiedKFold\n',
    '\n',
    'N_SPLITS = 5\n',
    'skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)\n',
    'X_arr = X_eng.reset_index(drop=True)\n',
    'y_arr = y.reset_index(drop=True)\n',
    '\n',
    'oof_lgbm = np.zeros(len(y_arr), dtype=np.float32)\n',
    'oof_xgb  = np.zeros(len(y_arr), dtype=np.float32)\n',
    'oof_cat  = np.zeros(len(y_arr), dtype=np.float32)\n',
    '\n',
    'cv_res = []\n',
    'lgbm_mods, xgb_mods, cat_mods = [], [], []\n',
    '\n',
    'for fold, (ti, vi) in enumerate(skf.split(X_arr, y_arr), 1):\n',
    '    print("=" * 50)\n',
    '    print("FOLD", fold, "/", N_SPLITS)\n',
    '    print("=" * 50)\n',
    '    Xt, yt = X_arr.iloc[ti], y_arr.iloc[ti]\n',
    '    Xv, yv = X_arr.iloc[vi], y_arr.iloc[vi]\n',
    '\n',
    '    sm = SMOTE(sampling_strategy=0.2, k_neighbors=5, random_state=SEED)\n',
    '    Xts, yts = sm.fit_resample(Xt, yt)\n',
    '    Xts = pd.DataFrame(Xts, columns=X_arr.columns)\n',
    '    yts = pd.Series(yts)\n',
    '    spw = int((yts==0).sum() / max((yts==1).sum(), 1))\n',
    '    print("After SMOTE:", yts.sum(), "positives /", len(yts), "total")\n',
    '\n',
    '    # LightGBM\n',
    '    lm = lgb.LGBMClassifier(n_estimators=1000, learning_rate=0.05, num_leaves=63,\n',
    '        scale_pos_weight=spw, subsample=0.8, colsample_bytree=0.8, n_jobs=-1, random_state=SEED, verbose=-1)\n',
    '    lm.fit(Xts, yts, eval_set=[(Xv, yv)],\n',
    '        callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(period=-1)])\n',
    '    pl = lm.predict_proba(Xv)[:, 1]\n',
    '    oof_lgbm[vi] = pl; lgbm_mods.append(lm)\n',
    '\n',
    '    # XGBoost\n',
    '    xm = xgb.XGBClassifier(n_estimators=1000, learning_rate=0.05, max_depth=6,\n',
    '        scale_pos_weight=spw, subsample=0.8, colsample_bytree=0.8,\n',
    '        eval_metric="aucpr", n_jobs=-1, random_state=SEED, verbosity=0)\n',
    '    xm.fit(Xts, yts, eval_set=[(Xv, yv)], verbose=False, early_stopping_rounds=50)\n',
    '    px = xm.predict_proba(Xv)[:, 1]\n',
    '    oof_xgb[vi] = px; xgb_mods.append(xm)\n',
    '\n',
    '    # CatBoost\n',
    '    neg_c = int((yts==0).sum()); pos_c = int((yts==1).sum())\n',
    '    cm_clf = CatBoostClassifier(iterations=1000, learning_rate=0.05, depth=6,\n',
    '        class_weights=[1, neg_c // max(pos_c, 1)], eval_metric="PRAUC", random_seed=SEED, verbose=0)\n',
    '    cm_clf.fit(Xts, yts, eval_set=(Xv, yv), early_stopping_rounds=50, verbose=0)\n',
    '    pc = cm_clf.predict_proba(Xv)[:, 1]\n',
    '    oof_cat[vi] = pc; cat_mods.append(cm_clf)\n',
    '\n',
    '    p_ens = 0.4*pl + 0.3*px + 0.3*pc\n',
    '    m = evaluate(yv.values, p_ens)\n',
    '    cv_res.append({"fold": fold, **m})\n',
    '    print("ROC-AUC:", m["roc_auc"], "| PR-AUC:", m["pr_auc"], "| F1:", m["f1"])\n',
    '    gc.collect()\n',
    '\n',
    'print("CV COMPLETE")'
], 'train'))

cells.append(code([
    'oof_ens = 0.4*oof_lgbm + 0.3*oof_xgb + 0.3*oof_cat\n',
    'opt_t = best_threshold(y_arr.values, oof_ens)\n',
    'oof_m = evaluate(y_arr.values, oof_ens, threshold=opt_t)\n',
    '\n',
    'print("Optimal threshold:", round(opt_t, 2))\n',
    'print("\\nOOF Ensemble Metrics:")\n',
    'for k, v in oof_m.items(): print(" ", k, ":", v)\n',
    '\n',
    'cv_df = pd.DataFrame(cv_res)\n',
    'print("\\nCV Summary:")\n',
    'print(cv_df.to_string(index=False))'
], 'oof'))

cells.append(code([
    'from sklearn.metrics import roc_curve, precision_recall_curve\n',
    '\n',
    'fig, axes = plt.subplots(1, 2, figsize=(14, 5))\n',
    'for name, proba in [("LGBM", oof_lgbm), ("XGBoost", oof_xgb), ("CatBoost", oof_cat), ("Ensemble", oof_ens)]:\n',
    '    prec, rec, _ = precision_recall_curve(y_arr, proba)\n',
    '    pa = average_precision_score(y_arr, proba)\n',
    '    axes[0].plot(rec, prec, lw=2, label=name+" (PR-AUC="+str(round(pa,3))+")")\n',
    'axes[0].set_xlabel("Recall"); axes[0].set_ylabel("Precision")\n',
    'axes[0].set_title("Precision-Recall Curve", fontsize=13, fontweight="bold")\n',
    'axes[0].legend(); axes[0].grid(alpha=0.3)\n',
    '\n',
    'for name, proba in [("LGBM", oof_lgbm), ("XGBoost", oof_xgb), ("CatBoost", oof_cat), ("Ensemble", oof_ens)]:\n',
    '    fpr, tpr, _ = roc_curve(y_arr, proba)\n',
    '    ra = roc_auc_score(y_arr, proba)\n',
    '    axes[1].plot(fpr, tpr, lw=2, label=name+" (AUC="+str(round(ra,3))+")")\n',
    'axes[1].plot([0,1],[0,1],"k--")\n',
    'axes[1].set_xlabel("FPR"); axes[1].set_ylabel("TPR")\n',
    'axes[1].set_title("ROC Curve", fontsize=13, fontweight="bold")\n',
    'axes[1].legend(); axes[1].grid(alpha=0.3)\n',
    'plt.tight_layout(); plt.show()'
], 'curves'))

# Risk Scoring
cells.append(md(['## 6. Risk Scoring Framework'], 'sec6'))
cells.append(code([
    'def assign_risk(p):\n',
    '    if p < 0.30: return "Low Risk"\n',
    '    elif p < 0.60: return "Medium Risk"\n',
    '    elif p < 0.85: return "High Risk"\n',
    '    else: return "Critical Mule Alert"\n',
    '\n',
    'RISK_ACTIONS = {\n',
    '    "Low Risk": "Monitor periodically.",\n',
    '    "Medium Risk": "Analyst review within 48 hours.",\n',
    '    "High Risk": "Escalate to fraud team within 24h. Restrict account.",\n',
    '    "Critical Mule Alert": "IMMEDIATE FREEZE. Alert compliance. File SAR."\n',
    '}\n',
    'RISK_COLORS_MAP = {\n',
    '    "Low Risk": "#2ECC71", "Medium Risk": "#F39C12",\n',
    '    "High Risk": "#E74C3C", "Critical Mule Alert": "#8E44AD"\n',
    '}\n',
    '\n',
    'risk_df = pd.DataFrame({\n',
    '    "account_id": range(len(y_arr)),\n',
    '    "true_label": y_arr.values,\n',
    '    "mule_prob": oof_ens.round(4),\n',
    '    "risk_band": [assign_risk(p) for p in oof_ens]\n',
    '})\n',
    'risk_df["action"] = risk_df["risk_band"].map(RISK_ACTIONS)\n',
    '\n',
    'print("Risk Band Distribution:")\n',
    'print(risk_df["risk_band"].value_counts())\n',
    'hi = risk_df[risk_df["risk_band"].isin(["High Risk","Critical Mule Alert"])]\n',
    'print("\\nMules caught:", hi["true_label"].sum(), "/", y_arr.sum())'
], 'risk_score'))

cells.append(code([
    'fig, axes = plt.subplots(1, 2, figsize=(14, 5))\n',
    'order = ["Low Risk","Medium Risk","High Risk","Critical Mule Alert"]\n',
    'bc = risk_df["risk_band"].value_counts().reindex(order).fillna(0)\n',
    'cl = [RISK_COLORS_MAP[b] for b in order]\n',
    'bars = axes[0].bar(order, bc.values, color=cl, edgecolor="black")\n',
    'axes[0].set_title("Risk Band Distribution", fontsize=13, fontweight="bold")\n',
    'axes[0].tick_params(axis="x", rotation=15)\n',
    'for bar, cnt in zip(bars, bc.values):\n',
    '    axes[0].text(bar.get_x()+bar.get_width()/2., bar.get_height()+10, str(int(cnt)),\n',
    '                 ha="center", va="bottom", fontweight="bold")\n',
    'axes[1].hist(oof_ens[y_arr==0], bins=50, alpha=0.6, color="#2ECC71", label="Legitimate", density=True)\n',
    'axes[1].hist(oof_ens[y_arr==1], bins=30, alpha=0.8, color="#E74C3C", label="Mule", density=True)\n',
    'for t, l in [(0.30,"Med"),(0.60,"High"),(0.85,"Crit")]:\n',
    '    axes[1].axvline(t, color="gray", linestyle="--", alpha=0.7)\n',
    '    axes[1].text(t+0.01, 1, l, fontsize=8, color="gray")\n',
    'axes[1].set_title("Score Distribution by True Label", fontsize=13, fontweight="bold")\n',
    'axes[1].set_xlabel("P(Mule)"); axes[1].legend()\n',
    'plt.tight_layout(); plt.show()'
], 'risk_viz'))

# SHAP
cells.append(md(['## 7. SHAP Explainability'], 'sec7'))
cells.append(code([
    'import shap\n',
    'shap.initjs()\n',
    '\n',
    'best_lgbm = lgbm_mods[0]\n',
    'shap_n = min(300, len(X_arr))\n',
    'X_shap = X_arr.sample(n=shap_n, random_state=SEED)\n',
    'y_shap = y_arr.loc[X_shap.index]\n',
    '\n',
    'print("Building SHAP explainer...")\n',
    'explainer = shap.TreeExplainer(best_lgbm, data=shap.sample(X_shap, 100, random_state=SEED))\n',
    'sv_raw = explainer.shap_values(X_shap, check_additivity=False)\n',
    'sv = sv_raw[1] if isinstance(sv_raw, list) else sv_raw\n',
    'print("SHAP values shape:", sv.shape)'
], 'shap_setup'))

cells.append(code([
    'plt.figure(figsize=(10, 8))\n',
    'shap.summary_plot(sv, X_shap, max_display=20, show=False)\n',
    'plt.title("SHAP Beeswarm — Global Feature Importance (Top 20)", fontsize=12)\n',
    'plt.tight_layout(); plt.show()'
], 'shap_sum'))

cells.append(code([
    'mean_sv = np.abs(sv).mean(axis=0)\n',
    'shap_imp = pd.DataFrame({\n',
    '    "Feature": X_shap.columns.tolist(),\n',
    '    "Mean_SHAP": mean_sv,\n',
    '    "Is_Key": [f in KEY_FEATURES for f in X_shap.columns]\n',
    '}).sort_values("Mean_SHAP", ascending=False).head(25)\n',
    '\n',
    'fig, ax = plt.subplots(figsize=(12, 8))\n',
    'colors_s = ["#8E44AD" if r["Is_Key"] else "#667eea" for _, r in shap_imp.iterrows()]\n',
    'ax.barh(shap_imp["Feature"], shap_imp["Mean_SHAP"], color=colors_s)\n',
    'ax.invert_yaxis()\n',
    'ax.set_xlabel("Mean |SHAP Value|")\n',
    'ax.set_title("Top 25 Features by SHAP (purple=Key Bank Feature)", fontsize=12, fontweight="bold")\n',
    'from matplotlib.patches import Patch\n',
    'ax.legend(handles=[Patch(facecolor="#8E44AD", label="Key Bank Feature"), Patch(facecolor="#667eea", label="Other")])\n',
    'plt.tight_layout(); plt.show()\n',
    '\n',
    'print("Top 10 SHAP features:")\n',
    'print(shap_imp.head(10)[["Feature","Mean_SHAP","Is_Key"]].to_string(index=False))'
], 'shap_bar'))

cells.append(code([
    'mule_idx = X_shap.index[y_shap == 1]\n',
    'if len(mule_idx) > 0:\n',
    '    top_idx = mule_idx[np.argmax(oof_ens[mule_idx])]\n',
    '    rp = X_shap.index.get_loc(top_idx)\n',
    '    prob = best_lgbm.predict_proba(X_shap.iloc[[rp]])[:, 1][0]\n',
    '    band = assign_risk(prob)\n',
    '    sv_row = sv[rp]\n',
    '    sr = pd.DataFrame({"Feature": X_shap.columns, "Value": X_shap.iloc[rp].values, "SHAP": sv_row})\n',
    '    sr = sr.sort_values("SHAP", key=abs, ascending=False).head(20)\n',
    '    \n',
    '    fig, ax = plt.subplots(figsize=(10, 7))\n',
    '    cw = ["#E74C3C" if v > 0 else "#2ECC71" for v in sr["SHAP"]]\n',
    '    ax.barh(sr["Feature"], sr["SHAP"], color=cw)\n',
    '    ax.axvline(0, color="black", linewidth=0.8)\n',
    '    ax.set_title("Account "+str(top_idx)+" | P(Mule)="+str(round(prob,4))+" ["+band+"]", fontsize=12, fontweight="bold")\n',
    '    ax.invert_yaxis(); plt.tight_layout(); plt.show()\n',
    '    \n',
    '    print("AUDIT REPORT:")\n',
    '    print("Account ID:", top_idx, "| Risk:", band, "| P(Mule):", round(prob, 4))\n',
    '    for _, r in sr.iterrows():\n',
    '        d = "UP" if r["SHAP"] > 0 else "DOWN"\n',
    '        kf = " [KEY]" if r["Feature"] in KEY_FEATURES else ""\n',
    '        print(" ", r["Feature"], "val="+str(round(r["Value"],4)), "SHAP="+str(round(r["SHAP"],4)), d+kf)\n',
    'else:\n',
    '    print("No mule accounts in SHAP sample. Increase shap_n.")'
], 'shap_ind'))

cells.append(code([
    'os.makedirs("artifacts", exist_ok=True)\n',
    'risk_df.to_csv("artifacts/risk_scores.csv", index=False)\n',
    'cv_df.to_csv("artifacts/cv_results.csv", index=False)\n',
    'shap_imp.to_csv("artifacts/shap_importance.csv", index=False)\n',
    'print("Saved all artifacts!")\n',
    'print("Final OOF PR-AUC:", oof_m["pr_auc"])\n',
    'print("Final OOF ROC-AUC:", oof_m["roc_auc"])\n',
    'print("Final OOF F1:", oof_m["f1"])'
], 'save'))

nb = {
    'nbformat': 4,
    'nbformat_minor': 5,
    'metadata': {
        'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
        'language_info': {'name': 'python', 'version': '3.10.0'},
        'colab': {'provenance': [], 'gpuType': 'T4'},
        'accelerator': 'GPU'
    },
    'cells': cells
}

with open('mule_account_detection.ipynb', 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)
print('Notebook written successfully!')
