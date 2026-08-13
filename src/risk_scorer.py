"""
risk_scorer.py
--------------
Predictive risk scoring and rule-based alert engine.
Maps continuous model output probabilities to 4 actionable risk bands
for bank fraud investigation teams.
"""

import logging
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import yaml

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)


def _load_config(config_path: str = "config/config.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Risk Band Definitions
# ---------------------------------------------------------------------------

RISK_COLORS = {
    "Low Risk":             "#2ECC71",  # Green
    "Medium Risk":          "#F39C12",  # Orange
    "High Risk":            "#E74C3C",  # Red
    "Critical Mule Alert": "#8E44AD",  # Purple
}

RISK_ACTIONS = {
    "Low Risk":             "No immediate action required. Monitor periodically.",
    "Medium Risk":          "Flagged for analyst review within 48 hours.",
    "High Risk":            "Escalate to fraud team within 24 hours. Restrict account.",
    "Critical Mule Alert": "IMMEDIATE FREEZE. Alert compliance team. File SAR.",
}


# ---------------------------------------------------------------------------
# RiskScorer
# ---------------------------------------------------------------------------

class RiskScorer:
    """
    Maps model probability output to risk bands and generates structured alerts.

    Parameters
    ----------
    config_path : str
        Path to config.yaml
    """

    def __init__(self, config_path: str = "config/config.yaml"):
        cfg = _load_config(config_path)
        rs_cfg = cfg["risk_scoring"]
        self.t_low    = rs_cfg["thresholds"]["low"]    # 0.30
        self.t_medium = rs_cfg["thresholds"]["medium"]  # 0.60
        self.t_high   = rs_cfg["thresholds"]["high"]    # 0.85
        self.labels   = rs_cfg["labels"]
        self.key_features: List[str] = cfg["key_bank_features"]

    # ------------------------------------------------------------------
    # Core scoring
    # ------------------------------------------------------------------

    def score_probability(self, prob: float) -> str:
        """
        Map a single probability value to a risk label.
        """
        if prob < self.t_low:
            return "Low Risk"
        elif prob < self.t_medium:
            return "Medium Risk"
        elif prob < self.t_high:
            return "High Risk"
        else:
            return "Critical Mule Alert"

    def score_batch(
        self,
        proba: Union[np.ndarray, pd.Series],
        account_ids: Optional[Union[np.ndarray, List]] = None,
    ) -> pd.DataFrame:
        """
        Score a batch of probabilities and return a structured risk DataFrame.

        Parameters
        ----------
        proba       : 1-D array of P(mule) for each account
        account_ids : Optional account identifiers

        Returns
        -------
        DataFrame with columns:
            account_id, probability, risk_band, risk_color, recommended_action
        """
        proba = np.asarray(proba, dtype=np.float32)
        n = len(proba)
        ids = account_ids if account_ids is not None else np.arange(n)

        risk_bands = [self.score_probability(p) for p in proba]

        result = pd.DataFrame({
            "account_id":          ids,
            "mule_probability":    proba,
            "risk_band":           risk_bands,
            "risk_color":          [RISK_COLORS[r]   for r in risk_bands],
            "recommended_action":  [RISK_ACTIONS[r]  for r in risk_bands],
        })
        return result

    def generate_alert_report(
        self,
        scored_df: pd.DataFrame,
        feature_df: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        """
        Augment scored DataFrame with rule-based alert triggers
        derived from key bank features.

        Parameters
        ----------
        scored_df   : output of score_batch()
        feature_df  : original feature DataFrame indexed by account_id
        """
        report = scored_df.copy()
        report["alert_flags"] = ""
        report["alert_count"] = 0

        if feature_df is None:
            return report

        # Align feature_df by account_id
        if "account_id" in feature_df.columns:
            feature_df = feature_df.set_index("account_id")

        report = report.set_index("account_id")
        joined = report.join(feature_df, how="left", rsuffix="_feat")

        flags_list = []

        # Rule 1: Anomaly score flag
        if "iso_anomaly_flag" in joined.columns:
            joined["_r1"] = joined["iso_anomaly_flag"] == 1
            flags_list.append(("_r1", "ISOLATION_FOREST_ANOMALY"))

        # Rule 2: High interaction mean across key features
        if "key_feat_mean" in joined.columns:
            thresh = joined["key_feat_mean"].quantile(0.90)
            joined["_r2"] = joined["key_feat_mean"] > thresh
            flags_list.append(("_r2", "HIGH_BEHAVIORAL_SCORE"))

        # Rule 3: Key feature std (erratic behavior)
        if "key_feat_std" in joined.columns:
            thresh = joined["key_feat_std"].quantile(0.90)
            joined["_r3"] = joined["key_feat_std"] > thresh
            flags_list.append(("_r3", "ERRATIC_BEHAVIOR"))

        # Rule 4: Critical mule alert override
        joined["_r4"] = joined["risk_band"] == "Critical Mule Alert"
        flags_list.append(("_r4", "CRITICAL_PROBABILITY_THRESHOLD"))

        # Compile flags
        def build_flags(row):
            triggered = [label for col, label in flags_list if row.get(col, False)]
            return " | ".join(triggered) if triggered else "NONE"

        joined["alert_flags"] = joined.apply(build_flags, axis=1)
        joined["alert_count"] = joined.apply(
            lambda row: sum(1 for col, _ in flags_list if row.get(col, False)), axis=1
        )

        # Drop helper columns
        helper_cols = [col for col, _ in flags_list]
        joined = joined.drop(columns=helper_cols, errors="ignore")
        joined = joined[report.columns.tolist() + ["alert_flags", "alert_count"]]

        return joined.reset_index()

    def get_priority_accounts(
        self,
        scored_df: pd.DataFrame,
        bands: Optional[List[str]] = None,
        top_n: Optional[int] = None,
    ) -> pd.DataFrame:
        """
        Filter and rank accounts by risk priority for investigator queues.

        Parameters
        ----------
        scored_df : output of score_batch() or generate_alert_report()
        bands     : list of risk bands to include, e.g. ['High Risk', 'Critical Mule Alert']
        top_n     : return only top N accounts by probability
        """
        bands = bands or ["High Risk", "Critical Mule Alert"]
        priority = scored_df[scored_df["risk_band"].isin(bands)].copy()
        priority = priority.sort_values("mule_probability", ascending=False)
        if top_n is not None:
            priority = priority.head(top_n)
        logger.info(
            f"Priority queue: {len(priority)} accounts in bands {bands}"
        )
        return priority

    def band_summary(self, scored_df: pd.DataFrame) -> pd.DataFrame:
        """
        Return a summary table of account counts per risk band.
        """
        summary = (
            scored_df.groupby("risk_band", observed=True)
            .agg(
                count=("mule_probability", "count"),
                avg_probability=("mule_probability", "mean"),
                max_probability=("mule_probability", "max"),
            )
            .reset_index()
        )
        # Sort by risk order
        order = {label: i for i, label in enumerate(
            ["Low Risk", "Medium Risk", "High Risk", "Critical Mule Alert"]
        )}
        summary["_order"] = summary["risk_band"].map(order)
        summary = summary.sort_values("_order").drop(columns=["_order"])
        return summary
