"""
feature_engineering.py
----------------------
High-dimensional feature engineering for the mule account detection pipeline.

Pipeline:
1. Variance Thresholding
2. Mutual Information feature selection
3. LightGBM-based feature importance selection
4. Union of top features → final feature set
5. Behavioral ratio & interaction features (key bank features)
6. Isolation Forest anomaly scores
"""

import gc
import logging
import os
import warnings
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import IsolationForest
from sklearn.feature_selection import VarianceThreshold, mutual_info_classif
from sklearn.preprocessing import MinMaxScaler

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
# Feature Selector
# ---------------------------------------------------------------------------

class FeatureEngineer:
    """
    Orchestrates high-dimensional feature reduction and synthesis.

    Parameters
    ----------
    config_path : str
        Path to config.yaml.
    """

    def __init__(self, config_path: str = "config/config.yaml"):
        self.cfg = _load_config(config_path)
        self.fs_cfg = self.cfg["feature_selection"]
        self.key_features: List[str] = self.cfg["key_bank_features"]
        self.selected_features_: Optional[List[str]] = None
        self.scaler_ = MinMaxScaler()
        self.iso_forest_: Optional[IsolationForest] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit_transform(self, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
        """
        Fit feature selection on (X, y) and return the engineered feature matrix.
        """
        logger.info(f"Starting feature engineering on {X.shape[1]} features...")

        # Step 1: Variance filter
        X = self._variance_filter(X)

        # Step 2: MI selection
        mi_features = self._mutual_information_selection(X, y)

        # Step 3: LGBM importance selection
        lgbm_features = self._lgbm_importance_selection(X, y)

        # Step 4: Union of top features + always keep key bank features
        union = list(set(mi_features) | set(lgbm_features))
        # Guarantee key bank features are always included (if they exist in X)
        guaranteed = [f for f in self.key_features if f in X.columns]
        final_features = list(set(union) | set(guaranteed))
        # Clip to top N by union
        final_n = self.fs_cfg["final_top_n"]
        if len(final_features) > final_n + len(guaranteed):
            # Prioritize: key features + top (final_n) from union
            extra = [f for f in union if f not in guaranteed][:final_n]
            final_features = list(set(extra) | set(guaranteed))

        self.selected_features_ = final_features
        X_sel = X[final_features].copy()

        logger.info(f"Selected {len(final_features)} features after MI + LGBM union")

        # Step 5: Interaction features from key bank features
        X_sel = self._build_interaction_features(X_sel)

        # Step 6: Anomaly score
        X_sel = self._add_anomaly_score(X_sel, y)

        gc.collect()
        logger.info(f"Feature engineering complete — final shape: {X_sel.shape}")
        return X_sel

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Apply learned feature selection to new data (inference time).
        """
        if self.selected_features_ is None:
            raise RuntimeError("Call fit_transform first.")

        # Keep only selected features; add 0 for any missing
        available = [f for f in self.selected_features_ if f in X.columns]
        X_sel = X[available].copy()
        for f in self.selected_features_:
            if f not in X_sel.columns:
                X_sel[f] = 0.0

        X_sel = self._build_interaction_features(X_sel)
        X_sel = self._add_anomaly_score(X_sel, y=None)
        return X_sel

    # ------------------------------------------------------------------
    # Step 1: Variance filter
    # ------------------------------------------------------------------

    def _variance_filter(self, X: pd.DataFrame) -> pd.DataFrame:
        thresh = self.cfg["preprocessing"]["variance_threshold"]
        n_before = X.shape[1]

        # Preserve key features regardless
        protected = [f for f in self.key_features if f in X.columns]
        unprotected = [c for c in X.columns if c not in protected]

        selector = VarianceThreshold(threshold=thresh)
        selector.fit(X[unprotected])
        kept = X[unprotected].columns[selector.get_support()].tolist()

        all_kept = list(set(kept) | set(protected))
        X = X[all_kept]
        logger.info(
            f"Variance filter: {n_before} → {len(all_kept)} features "
            f"(removed {n_before - len(all_kept)})"
        )
        return X

    # ------------------------------------------------------------------
    # Step 2: Mutual Information
    # ------------------------------------------------------------------

    def _mutual_information_selection(self, X: pd.DataFrame, y: pd.Series) -> List[str]:
        top_n = self.fs_cfg["top_n_mi"]
        logger.info(f"Computing Mutual Information scores (top {top_n})...")

        # Sample for speed on very wide data
        n_sample = min(len(X), 5000)
        X_sample = X.sample(n=n_sample, random_state=42)
        y_sample = y.loc[X_sample.index]

        mi_scores = mutual_info_classif(
            X_sample,
            y_sample,
            discrete_features=False,
            random_state=42,
            n_neighbors=5,
        )

        mi_series = pd.Series(mi_scores, index=X.columns).sort_values(ascending=False)
        selected = mi_series.head(top_n).index.tolist()
        logger.info(f"MI selection: {len(selected)} features")
        return selected

    # ------------------------------------------------------------------
    # Step 3: LightGBM Importance
    # ------------------------------------------------------------------

    def _lgbm_importance_selection(self, X: pd.DataFrame, y: pd.Series) -> List[str]:
        try:
            import lightgbm as lgb
        except ImportError:
            logger.warning("LightGBM not found — skipping LGBM importance step.")
            return []

        top_n = self.fs_cfg["top_n_lgbm"]
        logger.info(f"Computing LightGBM feature importances (top {top_n})...")

        pos_weight = max(1, int((y == 0).sum() / max((y == 1).sum(), 1)))

        clf = lgb.LGBMClassifier(
            n_estimators=100,
            learning_rate=0.1,
            num_leaves=31,
            scale_pos_weight=pos_weight,
            n_jobs=-1,
            random_state=42,
            verbose=-1,
        )
        clf.fit(X, y)

        importance = pd.Series(clf.feature_importances_, index=X.columns)
        selected = importance.nlargest(top_n).index.tolist()
        logger.info(f"LGBM importance selection: {len(selected)} features")
        del clf
        gc.collect()
        return selected

    # ------------------------------------------------------------------
    # Step 5: Interaction Features (Key Bank Features)
    # ------------------------------------------------------------------

    def _build_interaction_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Build ratio, product, and difference interaction features among
        the 18 key bank-provided features to capture behavioral anomalies.
        """
        present = [f for f in self.key_features if f in X.columns]
        if len(present) < 2:
            return X

        new_features = {}

        # Pairwise ratios between key features (avoid div/0)
        for i in range(len(present)):
            for j in range(i + 1, len(present)):
                fi, fj = present[i], present[j]
                eps = 1e-6
                new_features[f"{fi}_div_{fj}"] = (
                    X[fi] / (X[fj].abs() + eps)
                ).astype(np.float32)
                new_features[f"{fj}_div_{fi}"] = (
                    X[fj] / (X[fi].abs() + eps)
                ).astype(np.float32)
                new_features[f"{fi}_x_{fj}"] = (
                    X[fi] * X[fj]
                ).astype(np.float32)
                new_features[f"{fi}_minus_{fj}"] = (
                    X[fi] - X[fj]
                ).astype(np.float32)

        # Aggregate stats across all key features (per row)
        key_mat = X[present].values.astype(np.float32)
        new_features["key_feat_mean"]   = key_mat.mean(axis=1)
        new_features["key_feat_std"]    = key_mat.std(axis=1)
        new_features["key_feat_max"]    = key_mat.max(axis=1)
        new_features["key_feat_min"]    = key_mat.min(axis=1)
        new_features["key_feat_range"]  = key_mat.max(axis=1) - key_mat.min(axis=1)
        new_features["key_feat_sum"]    = key_mat.sum(axis=1)
        new_features["key_feat_nonzero"] = (key_mat != 0).sum(axis=1).astype(np.float32)

        # Squared features for key cols (capture nonlinearity)
        for f in present:
            new_features[f"{f}_sq"] = (X[f] ** 2).astype(np.float32)

        interaction_df = pd.DataFrame(new_features, index=X.index)
        X = pd.concat([X, interaction_df], axis=1)
        logger.info(
            f"Added {len(new_features)} interaction features from "
            f"{len(present)} key bank features"
        )
        return X

    # ------------------------------------------------------------------
    # Step 6: Isolation Forest Anomaly Score
    # ------------------------------------------------------------------

    def _add_anomaly_score(self, X: pd.DataFrame, y=None) -> pd.DataFrame:
        contamination = self.fs_cfg["anomaly_score_contamination"]

        if self.iso_forest_ is None:
            logger.info("Fitting Isolation Forest for anomaly scores...")
            self.iso_forest_ = IsolationForest(
                n_estimators=100,
                contamination=contamination,
                n_jobs=-1,
                random_state=42,
            )
            self.iso_forest_.fit(X)

        scores = self.iso_forest_.score_samples(X)          # Lower = more anomalous
        X = X.copy()
        X["iso_anomaly_score"] = scores.astype(np.float32)

        # Binary anomaly flag
        X["iso_anomaly_flag"] = (
            self.iso_forest_.predict(X.drop(columns=["iso_anomaly_score"])) == -1
        ).astype(np.int8)

        logger.info("Isolation Forest anomaly scores added")
        return X
