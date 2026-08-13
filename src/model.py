"""
model.py
--------
Model wrappers for LightGBM, XGBoost, CatBoost, and a Soft-Voting Ensemble.
Includes StratifiedKFold cross-validation, SMOTE imbalance handling,
and PR-AUC / ROC-AUC evaluation.
"""

import gc
import logging
import os
import pickle
import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)


def _load_config(config_path: str = "config/config.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------

def evaluate_predictions(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """
    Compute standard + imbalanced classification metrics.
    """
    y_pred = (y_proba >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 1)

    roc_auc  = roc_auc_score(y_true, y_proba)
    pr_auc   = average_precision_score(y_true, y_proba)
    f1       = f1_score(y_true, y_pred, zero_division=0)
    precision = tp / (tp + fp + 1e-9)
    recall    = tp / (tp + fn + 1e-9)

    # Recall at 95% Precision
    prec_arr, rec_arr, thresh_arr = precision_recall_curve(y_true, y_proba)
    recall_at_95p = 0.0
    mask = prec_arr >= 0.95
    if mask.any():
        recall_at_95p = float(rec_arr[mask].max())

    return {
        "roc_auc":         round(roc_auc,  4),
        "pr_auc":          round(pr_auc,   4),
        "f1":              round(f1,        4),
        "precision":       round(precision, 4),
        "recall":          round(recall,    4),
        "recall_at_95p":   round(recall_at_95p, 4),
        "tp":              int(tp),
        "fp":              int(fp),
        "tn":              int(tn),
        "fn":              int(fn),
    }


def find_optimal_threshold(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    metric: str = "f1",
) -> float:
    """
    Grid-search threshold in [0.05, 0.95] that maximises the chosen metric.
    """
    best_thresh, best_score = 0.5, 0.0
    for t in np.arange(0.05, 0.95, 0.01):
        y_pred = (y_proba >= t).astype(int)
        if metric == "f1":
            score = f1_score(y_true, y_pred, zero_division=0)
        elif metric == "precision":
            from sklearn.metrics import precision_score
            score = precision_score(y_true, y_pred, zero_division=0)
        else:
            score = f1_score(y_true, y_pred, zero_division=0)
        if score > best_score:
            best_score = score
            best_thresh = t
    logger.info(f"Optimal threshold ({metric}): {best_thresh:.2f} → score={best_score:.4f}")
    return float(best_thresh)


# ---------------------------------------------------------------------------
# LightGBM Wrapper
# ---------------------------------------------------------------------------

class LGBMModel:
    def __init__(self, config: dict):
        self.cfg = config["models"]["lgbm"]
        self.model_ = None

    def _make_model(self, scale_pos_weight: float):
        import lightgbm as lgb
        params = dict(self.cfg)
        es = params.pop("early_stopping_rounds", 50)
        params.pop("class_weight", None)  # handled via scale_pos_weight
        return lgb.LGBMClassifier(
            **params,
            scale_pos_weight=scale_pos_weight,
        ), es

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series,
    ):
        spw = float((y_train == 0).sum()) / max(float((y_train == 1).sum()), 1)
        model, es = self._make_model(spw)
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[
                __import__("lightgbm").early_stopping(es, verbose=False),
                __import__("lightgbm").log_evaluation(period=-1),
            ],
        )
        self.model_ = model
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict_proba(X)[:, 1]

    def get_feature_importance(self, X: pd.DataFrame) -> pd.Series:
        return pd.Series(
            self.model_.feature_importances_,
            index=X.columns,
        ).sort_values(ascending=False)


# ---------------------------------------------------------------------------
# XGBoost Wrapper
# ---------------------------------------------------------------------------

class XGBModel:
    def __init__(self, config: dict):
        self.cfg = config["models"]["xgb"]
        self.model_ = None

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series,
    ):
        from xgboost import XGBClassifier
        params = dict(self.cfg)
        es = params.pop("early_stopping_rounds", 50)
        spw = float((y_train == 0).sum()) / max(float((y_train == 1).sum()), 1)
        model = XGBClassifier(**params, scale_pos_weight=spw)
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False,
            early_stopping_rounds=es,
        )
        self.model_ = model
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict_proba(X)[:, 1]


# ---------------------------------------------------------------------------
# CatBoost Wrapper
# ---------------------------------------------------------------------------

class CatBoostModel:
    def __init__(self, config: dict):
        self.cfg = config["models"]["catboost"]
        self.model_ = None

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series,
    ):
        from catboost import CatBoostClassifier
        params = dict(self.cfg)
        es = params.pop("early_stopping_rounds", 50)
        pos = int((y_train == 1).sum())
        neg = int((y_train == 0).sum())
        model = CatBoostClassifier(**params, class_weights=[1, neg // max(pos, 1)])
        model.fit(
            X_train, y_train,
            eval_set=(X_val, y_val),
            early_stopping_rounds=es,
            verbose=0,
        )
        self.model_ = model
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict_proba(X)[:, 1]


# ---------------------------------------------------------------------------
# Soft-Voting Ensemble
# ---------------------------------------------------------------------------

class EnsembleModel:
    """
    Soft-voting ensemble of LightGBM, XGBoost, and CatBoost.
    """

    def __init__(self, config: dict):
        self.cfg = config
        self.weights = config["models"]["ensemble"]["weights"]
        self.lgbm_ = None
        self.xgb_  = None
        self.cat_  = None
        self.threshold_ = 0.5

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series,
    ):
        logger.info("Training LGBM component...")
        self.lgbm_ = LGBMModel(self.cfg)
        self.lgbm_.fit(X_train, y_train, X_val, y_val)

        logger.info("Training XGBoost component...")
        self.xgb_ = XGBModel(self.cfg)
        self.xgb_.fit(X_train, y_train, X_val, y_val)

        logger.info("Training CatBoost component...")
        self.cat_ = CatBoostModel(self.cfg)
        self.cat_.fit(X_train, y_train, X_val, y_val)

        val_proba = self._weighted_proba(X_val)
        self.threshold_ = find_optimal_threshold(y_val.values, val_proba, metric="f1")
        return self

    def _weighted_proba(self, X: pd.DataFrame) -> np.ndarray:
        w = self.weights
        p_lgbm = self.lgbm_.predict_proba(X)
        p_xgb  = self.xgb_.predict_proba(X)
        p_cat  = self.cat_.predict_proba(X)
        return w[0] * p_lgbm + w[1] * p_xgb + w[2] * p_cat

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self._weighted_proba(X)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self._weighted_proba(X) >= self.threshold_).astype(int)

    def predict_proba_2d(self, X: pd.DataFrame) -> np.ndarray:
        """sklearn-compatible predict_proba returning (n, 2) array."""
        p = self._weighted_proba(X)
        return np.column_stack([1 - p, p])


# ---------------------------------------------------------------------------
# Cross-Validation Trainer
# ---------------------------------------------------------------------------

class CrossValidationTrainer:
    """
    StratifiedKFold CV trainer with SMOTE per-fold.

    Parameters
    ----------
    config_path : str
    model_type  : 'lgbm' | 'xgb' | 'catboost' | 'ensemble'
    """

    def __init__(self, config_path: str = "config/config.yaml", model_type: str = "ensemble"):
        self.cfg = _load_config(config_path)
        self.model_type = model_type
        self.cv_cfg = self.cfg["cross_validation"]
        self.smote_cfg = self.cfg["smote"]
        self.models_: List[Any] = []
        self.oof_proba_: Optional[np.ndarray] = None
        self.cv_metrics_: List[Dict] = []

    def _make_model(self):
        if self.model_type == "lgbm":
            return LGBMModel(self.cfg)
        elif self.model_type == "xgb":
            return XGBModel(self.cfg)
        elif self.model_type == "catboost":
            return CatBoostModel(self.cfg)
        else:
            return EnsembleModel(self.cfg)

    def _apply_smote(self, X: pd.DataFrame, y: pd.Series):
        if not self.smote_cfg.get("enabled", True):
            return X, y
        try:
            from imblearn.over_sampling import SMOTE
            sm = SMOTE(
                sampling_strategy=self.smote_cfg["sampling_strategy"],
                k_neighbors=self.smote_cfg["k_neighbors"],
                random_state=self.smote_cfg["random_state"],
            )
            Xr, yr = sm.fit_resample(X, y)
            logger.info(
                f"SMOTE: {len(X)} → {len(Xr)} samples "
                f"(positive: {yr.sum()} / {len(yr)})"
            )
            return pd.DataFrame(Xr, columns=X.columns), pd.Series(yr)
        except Exception as e:
            logger.warning(f"SMOTE failed: {e}. Proceeding without oversampling.")
            return X, y

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
    ) -> np.ndarray:
        """
        Run StratifiedKFold CV. Returns out-of-fold probability array.
        """
        skf = StratifiedKFold(
            n_splits=self.cv_cfg["n_splits"],
            shuffle=self.cv_cfg["shuffle"],
            random_state=self.cv_cfg["random_state"],
        )

        oof_proba = np.zeros(len(y), dtype=np.float32)
        X_arr = X.reset_index(drop=True)
        y_arr = y.reset_index(drop=True)

        for fold, (train_idx, val_idx) in enumerate(skf.split(X_arr, y_arr), 1):
            logger.info(f"\n{'='*50}\nFold {fold}/{self.cv_cfg['n_splits']}\n{'='*50}")

            X_tr, y_tr = X_arr.iloc[train_idx], y_arr.iloc[train_idx]
            X_vl, y_vl = X_arr.iloc[val_idx],  y_arr.iloc[val_idx]

            X_tr_sm, y_tr_sm = self._apply_smote(X_tr, y_tr)

            model = self._make_model()
            model.fit(X_tr_sm, y_tr_sm, X_vl, y_vl)

            fold_proba = model.predict_proba(X_vl)
            oof_proba[val_idx] = fold_proba

            metrics = evaluate_predictions(y_vl.values, fold_proba)
            self.cv_metrics_.append({"fold": fold, **metrics})
            logger.info(
                f"Fold {fold} — ROC-AUC={metrics['roc_auc']:.4f}, "
                f"PR-AUC={metrics['pr_auc']:.4f}, F1={metrics['f1']:.4f}"
            )

            self.models_.append(model)
            gc.collect()

        self.oof_proba_ = oof_proba
        overall = evaluate_predictions(y_arr.values, oof_proba)
        logger.info(
            f"\n{'='*50}\n"
            f"OOF Results — ROC-AUC={overall['roc_auc']:.4f}, "
            f"PR-AUC={overall['pr_auc']:.4f}, F1={overall['f1']:.4f}\n"
            f"{'='*50}"
        )
        return oof_proba

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Average predictions across all fold models.
        """
        probas = np.stack([m.predict_proba(X) for m in self.models_], axis=0)
        return probas.mean(axis=0)

    def get_cv_summary(self) -> pd.DataFrame:
        df = pd.DataFrame(self.cv_metrics_)
        summary_row = df.drop(columns=["fold"]).mean()
        summary_row["fold"] = "mean"
        df = pd.concat([df, summary_row.to_frame().T], ignore_index=True)
        return df

    def save_models(self, model_dir: str):
        os.makedirs(model_dir, exist_ok=True)
        for i, model in enumerate(self.models_):
            path = os.path.join(model_dir, f"fold_{i+1}_{self.model_type}.pkl")
            with open(path, "wb") as f:
                pickle.dump(model, f)
            logger.info(f"Saved model: {path}")

    def load_models(self, model_dir: str):
        self.models_ = []
        for fn in sorted(os.listdir(model_dir)):
            if fn.endswith(".pkl"):
                with open(os.path.join(model_dir, fn), "rb") as f:
                    self.models_.append(pickle.load(f))
        logger.info(f"Loaded {len(self.models_)} models from {model_dir}")
