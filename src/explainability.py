"""
explainability.py
-----------------
SHAP-based model explainability for mule account detection.
Provides individual account explanations, global feature importance,
and bank-audit-compliant explanation reports.
"""

import logging
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yaml

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    logger.warning("SHAP not installed — explainability features disabled.")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False


def _load_config(config_path: str = "config/config.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


class ExplainabilityEngine:
    """
    Wraps SHAP TreeExplainer for LightGBM/XGBoost/CatBoost models.

    Parameters
    ----------
    model     : Trained tree-based classifier
    X_train   : Background dataset (used to build SHAP explainer)
    config_path : str
    """

    def __init__(
        self,
        model: Any,
        X_train: pd.DataFrame,
        config_path: str = "config/config.yaml",
    ):
        self.cfg = _load_config(config_path)
        self.shap_cfg = self.cfg["shap"]
        self.key_features: List[str] = self.cfg["key_bank_features"]
        self.model = model
        self.X_train = X_train
        self.explainer_: Optional[Any] = None
        self.shap_values_: Optional[np.ndarray] = None
        self._build_explainer()

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def _build_explainer(self):
        if not SHAP_AVAILABLE:
            return
        bg_n = min(self.shap_cfg["background_samples"], len(self.X_train))
        X_bg = shap.sample(self.X_train, bg_n, random_state=42)
        try:
            self.explainer_ = shap.TreeExplainer(self.model, data=X_bg)
            logger.info("SHAP TreeExplainer built successfully")
        except Exception as e:
            logger.warning(f"TreeExplainer failed ({e}), falling back to KernelExplainer")
            predict_fn = getattr(self.model, "predict_proba", self.model.predict)
            self.explainer_ = shap.KernelExplainer(predict_fn, X_bg)

    # ------------------------------------------------------------------
    # SHAP Value Computation
    # ------------------------------------------------------------------

    def compute_shap_values(
        self,
        X: pd.DataFrame,
        check_additivity: bool = False,
    ) -> np.ndarray:
        """
        Compute SHAP values for a feature matrix X.

        Returns
        -------
        shap_values : np.ndarray of shape (n_samples, n_features)
                      For binary classification, returns values for class=1.
        """
        if not SHAP_AVAILABLE or self.explainer_ is None:
            raise RuntimeError("SHAP not available")

        logger.info(f"Computing SHAP values for {len(X)} samples...")
        raw = self.explainer_.shap_values(X, check_additivity=check_additivity)

        # Handle list output (binary classification returns [class0, class1])
        if isinstance(raw, list) and len(raw) == 2:
            self.shap_values_ = raw[1]  # class=1 (mule)
        else:
            self.shap_values_ = raw if not isinstance(raw, list) else raw[0]

        logger.info("SHAP values computed")
        return self.shap_values_

    # ------------------------------------------------------------------
    # Individual Account Explanation
    # ------------------------------------------------------------------

    def explain_account(
        self,
        account_row: pd.DataFrame,
        account_id: Optional[str] = None,
        top_k: int = 15,
    ) -> Dict[str, Any]:
        """
        Generate a structured explanation for a single account.

        Returns
        -------
        dict with keys:
            account_id, shap_df, prediction_prob, top_drivers, key_feature_shap
        """
        if not SHAP_AVAILABLE or self.explainer_ is None:
            return {"error": "SHAP not available"}

        row = account_row.iloc[[0]] if len(account_row) > 1 else account_row
        shap_vals = self.explainer_.shap_values(row, check_additivity=False)

        if isinstance(shap_vals, list) and len(shap_vals) == 2:
            sv = shap_vals[1][0]
        elif isinstance(shap_vals, list):
            sv = shap_vals[0][0]
        else:
            sv = shap_vals[0] if shap_vals.ndim > 1 else shap_vals

        shap_df = pd.DataFrame({
            "feature":    row.columns.tolist(),
            "value":      row.values[0],
            "shap_value": sv,
        }).sort_values("shap_value", key=abs, ascending=False)

        top_drivers = shap_df.head(top_k)[["feature", "value", "shap_value"]]

        # Focus on key bank features
        key_shap = shap_df[shap_df["feature"].isin(self.key_features)].copy()
        key_shap = key_shap.sort_values("shap_value", key=abs, ascending=False)

        # Predict probability
        try:
            prob = self.model.predict_proba(row)[0][1]
        except Exception:
            prob = float("nan")

        return {
            "account_id":       account_id or "unknown",
            "shap_df":          shap_df,
            "top_drivers":      top_drivers,
            "key_feature_shap": key_shap,
            "prediction_prob":  prob,
        }

    # ------------------------------------------------------------------
    # Global Importance
    # ------------------------------------------------------------------

    def global_feature_importance(
        self,
        shap_values: Optional[np.ndarray] = None,
        X: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        """
        Return mean |SHAP| feature importance as a DataFrame.
        """
        sv = shap_values if shap_values is not None else self.shap_values_
        feat_names = (X if X is not None else self.X_train).columns.tolist()

        importance = np.abs(sv).mean(axis=0)
        imp_df = pd.DataFrame({
            "feature":    feat_names,
            "mean_shap":  importance,
            "is_key":     [f in self.key_features for f in feat_names],
        }).sort_values("mean_shap", ascending=False).reset_index(drop=True)

        return imp_df

    # ------------------------------------------------------------------
    # Plotting
    # ------------------------------------------------------------------

    def plot_summary(
        self,
        shap_values: np.ndarray,
        X: pd.DataFrame,
        save_path: Optional[str] = None,
    ):
        """SHAP beeswarm summary plot."""
        if not SHAP_AVAILABLE or not MATPLOTLIB_AVAILABLE:
            return
        max_d = self.shap_cfg["max_display"]
        plt.figure(figsize=(10, 8))
        shap.summary_plot(shap_values, X, max_display=max_d, show=False)
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            logger.info(f"SHAP summary plot saved to {save_path}")
        plt.close()

    def plot_waterfall(
        self,
        explanation: Dict[str, Any],
        save_path: Optional[str] = None,
    ):
        """Waterfall plot for individual account explanation."""
        if not SHAP_AVAILABLE or not MATPLOTLIB_AVAILABLE:
            return

        shap_df = explanation["shap_df"].head(20)
        fig, ax = plt.subplots(figsize=(10, 6))
        colors = ["#E74C3C" if v > 0 else "#2ECC71" for v in shap_df["shap_value"]]
        bars = ax.barh(shap_df["feature"], shap_df["shap_value"], color=colors)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlabel("SHAP Value (impact on P(mule))")
        ax.set_title(
            f"Account {explanation['account_id']} — "
            f"P(Mule) = {explanation['prediction_prob']:.4f}"
        )
        ax.invert_yaxis()
        plt.tight_layout()

        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            logger.info(f"Waterfall plot saved to {save_path}")
        plt.close()
        return fig

    def generate_audit_report(
        self,
        explanation: Dict[str, Any],
        risk_band: str = "Unknown",
    ) -> str:
        """
        Generate a human-readable, bank-audit-compliant text report
        for a single flagged account explanation.
        """
        acc_id = explanation["account_id"]
        prob   = explanation["prediction_prob"]
        top    = explanation["top_drivers"]
        key_s  = explanation["key_feature_shap"]

        lines = [
            "=" * 60,
            f"MULE ACCOUNT DETECTION — AUDIT EXPLANATION REPORT",
            "=" * 60,
            f"Account ID      : {acc_id}",
            f"Risk Band       : {risk_band}",
            f"Mule Probability: {prob:.4f} ({prob*100:.2f}%)",
            "",
            "─" * 60,
            "TOP PREDICTION DRIVERS (Feature → SHAP Impact):",
            "─" * 60,
        ]
        for _, row in top.iterrows():
            direction = "↑ INCREASES" if row["shap_value"] > 0 else "↓ DECREASES"
            lines.append(
                f"  {row['feature']:<20} value={row['value']:.4f}  "
                f"SHAP={row['shap_value']:+.4f}  {direction} mule risk"
            )

        lines += [
            "",
            "─" * 60,
            "KEY BANK FEATURES ANALYSIS:",
            "─" * 60,
        ]
        for _, row in key_s.iterrows():
            direction = "↑ INCREASES" if row["shap_value"] > 0 else "↓ DECREASES"
            lines.append(
                f"  {row['feature']:<20} value={row['value']:.4f}  "
                f"SHAP={row['shap_value']:+.4f}  {direction} mule risk"
            )

        lines += [
            "",
            "─" * 60,
            "COMPLIANCE STATEMENT:",
            "─" * 60,
            "This explanation was generated using SHAP (SHapley Additive",
            "exPlanations), a game-theoretic approach ensuring each feature's",
            "contribution is fairly attributed. Suitable for regulatory audit.",
            "=" * 60,
        ]
        return "\n".join(lines)
