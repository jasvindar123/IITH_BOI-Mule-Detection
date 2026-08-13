#!/usr/bin/env python3
"""
train.py
--------
End-to-end CLI training script for the Mule Account Detection pipeline.

Usage:
    python train.py                          # default config
    python train.py --config config/config.yaml --model ensemble
    python train.py --model lgbm --no-smote
"""

import argparse
import gc
import json
import logging
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

warnings.filterwarnings("ignore")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("train")

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from src.data_loader import DataLoader
from src.feature_engineering import FeatureEngineer
from src.model import CrossValidationTrainer, evaluate_predictions, find_optimal_threshold
from src.risk_scorer import RiskScorer


# ---------------------------------------------------------------------------
# CLI Arguments
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train Mule Account Detection Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config", type=str, default="config/config.yaml",
        help="Path to config YAML file",
    )
    parser.add_argument(
        "--model", type=str, default="ensemble",
        choices=["lgbm", "xgb", "catboost", "ensemble"],
        help="Model type to train",
    )
    parser.add_argument(
        "--data", type=str, default=None,
        help="Override dataset path from config",
    )
    parser.add_argument(
        "--no-smote", action="store_true",
        help="Disable SMOTE oversampling",
    )
    parser.add_argument(
        "--no-shap", action="store_true",
        help="Skip SHAP computation after training",
    )
    parser.add_argument(
        "--output-dir", type=str, default=None,
        help="Override output directory for artifacts",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_config(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def create_artifact_dirs(cfg: dict, output_dir: str = None):
    base = output_dir or "."
    dirs = [
        cfg["paths"]["model_dir"],
        cfg["paths"]["shap_dir"],
        cfg["paths"]["reports_dir"],
        os.path.dirname(cfg["paths"]["processed_data"]),
    ]
    for d in dirs:
        Path(os.path.join(base, d)).mkdir(parents=True, exist_ok=True)


def print_banner():
    banner = """
╔══════════════════════════════════════════════════════════════╗
║   🏦  MULE ACCOUNT DETECTION — AI/ML Training Pipeline      ║
║   PSB Cybersecurity & Fraud AI Hackathon 2026               ║
╚══════════════════════════════════════════════════════════════╝
"""
    print(banner)


# ---------------------------------------------------------------------------
# Main Training Loop
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    print_banner()
    start_time = time.time()

    cfg = load_config(args.config)
    create_artifact_dirs(cfg)

    if args.no_smote:
        cfg["smote"]["enabled"] = False
        logger.info("SMOTE disabled via CLI flag")

    # ------------------------------------------------------------------ #
    # STEP 1: DATA LOADING
    # ------------------------------------------------------------------ #
    logger.info("\n" + "="*60)
    logger.info("STEP 1: Loading & Cleaning Data")
    logger.info("="*60)

    data_path = args.data or cfg["paths"]["raw_data"]
    loader = DataLoader(config_path=args.config)
    X, y = loader.load(path=data_path)

    logger.info(f"Dataset loaded — X: {X.shape}, Positive rate: {y.mean()*100:.2f}%")
    logger.info(f"Class distribution: {{0: {(y==0).sum()}, 1: {(y==1).sum()}}}")

    # ------------------------------------------------------------------ #
    # STEP 2: FEATURE ENGINEERING
    # ------------------------------------------------------------------ #
    logger.info("\n" + "="*60)
    logger.info("STEP 2: Feature Engineering & Selection")
    logger.info("="*60)

    fe = FeatureEngineer(config_path=args.config)
    X_eng = fe.fit_transform(X, y)

    logger.info(f"Engineered feature matrix: {X_eng.shape}")

    # Save processed data
    processed_path = cfg["paths"]["processed_data"]
    X_eng.to_parquet(processed_path, index=False)
    y.to_frame("target").to_parquet(
        processed_path.replace(".parquet", "_labels.parquet"), index=False
    )
    logger.info(f"Processed data saved to: {processed_path}")

    del X
    gc.collect()

    # ------------------------------------------------------------------ #
    # STEP 3: CROSS-VALIDATION TRAINING
    # ------------------------------------------------------------------ #
    logger.info("\n" + "="*60)
    logger.info(f"STEP 3: Training ({args.model.upper()}) with StratifiedKFold CV")
    logger.info("="*60)

    trainer = CrossValidationTrainer(
        config_path=args.config,
        model_type=args.model,
    )
    oof_proba = trainer.fit(X_eng, y)

    # ------------------------------------------------------------------ #
    # STEP 4: EVALUATION
    # ------------------------------------------------------------------ #
    logger.info("\n" + "="*60)
    logger.info("STEP 4: Evaluation")
    logger.info("="*60)

    optimal_thresh = find_optimal_threshold(y.values, oof_proba, metric="f1")
    oof_metrics = evaluate_predictions(y.values, oof_proba, threshold=optimal_thresh)

    cv_summary = trainer.get_cv_summary()
    logger.info("\nCross-Validation Summary:")
    logger.info("\n" + cv_summary.to_string())

    logger.info("\nOOF Metrics (all folds combined):")
    for k, v in oof_metrics.items():
        logger.info(f"  {k:20s}: {v}")

    # Save CV report
    report_path = os.path.join(cfg["paths"]["reports_dir"], "cv_report.csv")
    cv_summary.to_csv(report_path, index=False)
    logger.info(f"CV report saved to: {report_path}")

    # ------------------------------------------------------------------ #
    # STEP 5: RISK SCORING
    # ------------------------------------------------------------------ #
    logger.info("\n" + "="*60)
    logger.info("STEP 5: Risk Scoring")
    logger.info("="*60)

    rs = RiskScorer(config_path=args.config)
    scored_df = rs.score_batch(
        oof_proba,
        account_ids=X_eng.index.tolist(),
    )
    scored_df["true_label"] = y.values

    band_summary = rs.band_summary(scored_df)
    logger.info("\nRisk Band Distribution:")
    logger.info("\n" + band_summary.to_string())

    scored_path = os.path.join(cfg["paths"]["reports_dir"], "risk_scores.csv")
    scored_df.to_csv(scored_path, index=False)
    logger.info(f"Risk scores saved to: {scored_path}")

    # Submission file (probabilities + risk bands)
    submission = pd.DataFrame({
        "account_id":       X_eng.index,
        "mule_probability": oof_proba,
        "risk_band":        scored_df["risk_band"].values,
    })
    submission.to_csv(cfg["paths"]["submission"], index=False)
    logger.info(f"Submission saved to: {cfg['paths']['submission']}")

    # ------------------------------------------------------------------ #
    # STEP 6: SHAP EXPLAINABILITY
    # ------------------------------------------------------------------ #
    if not args.no_shap:
        logger.info("\n" + "="*60)
        logger.info("STEP 6: SHAP Explainability")
        logger.info("="*60)

        try:
            from src.explainability import ExplainabilityEngine

            # Use the best fold model (highest PR-AUC)
            fold_pr_aucs = [m_info["pr_auc"] for m_info in trainer.cv_metrics_]
            best_fold_idx = int(np.argmax(fold_pr_aucs))
            best_model = trainer.models_[best_fold_idx]

            # Get the underlying model for SHAP (from EnsembleModel, use LGBM)
            if hasattr(best_model, "lgbm_") and best_model.lgbm_ is not None:
                shap_model = best_model.lgbm_.model_
            elif hasattr(best_model, "model_"):
                shap_model = best_model.model_
            else:
                shap_model = best_model

            # Use a sample for SHAP computation
            shap_n = min(500, len(X_eng))
            X_shap = X_eng.sample(n=shap_n, random_state=42)

            engine = ExplainabilityEngine(
                model=shap_model,
                X_train=X_shap,
                config_path=args.config,
            )

            shap_values = engine.compute_shap_values(X_shap)

            # Save SHAP summary plot
            summary_plot_path = os.path.join(
                cfg["paths"]["shap_dir"], "shap_summary.png"
            )
            engine.plot_summary(
                shap_values, X_shap, save_path=summary_plot_path
            )

            # Global importance
            imp_df = engine.global_feature_importance(shap_values, X_shap)
            imp_path = os.path.join(cfg["paths"]["shap_dir"], "shap_importance.csv")
            imp_df.to_csv(imp_path, index=False)
            logger.info(f"SHAP importance saved to: {imp_path}")

            # Explain top-5 flagged mule accounts
            critical = scored_df[
                scored_df["risk_band"] == "Critical Mule Alert"
            ]["account_id"].head(5).tolist()

            if critical:
                audit_dir = os.path.join(cfg["paths"]["shap_dir"], "audit_reports")
                os.makedirs(audit_dir, exist_ok=True)
                for acc_id in critical:
                    if acc_id not in X_eng.index:
                        continue
                    row = X_eng.loc[[acc_id]]
                    expl = engine.explain_account(row, account_id=str(acc_id))
                    risk_b = scored_df[
                        scored_df["account_id"] == acc_id
                    ]["risk_band"].values[0]
                    report_text = engine.generate_audit_report(expl, risk_band=risk_b)
                    txt_path = os.path.join(audit_dir, f"account_{acc_id}_audit.txt")
                    with open(txt_path, "w") as f:
                        f.write(report_text)
                    logger.info(f"Audit report: {txt_path}")

        except Exception as e:
            logger.warning(f"SHAP step failed: {e} — continuing without SHAP")

    # ------------------------------------------------------------------ #
    # STEP 7: SAVE MODELS
    # ------------------------------------------------------------------ #
    logger.info("\n" + "="*60)
    logger.info("STEP 7: Saving Models")
    logger.info("="*60)

    trainer.save_models(cfg["paths"]["model_dir"])

    # Save feature engineering pipeline
    import pickle
    fe_path = os.path.join(cfg["paths"]["model_dir"], "feature_engineer.pkl")
    with open(fe_path, "wb") as f:
        pickle.dump(fe, f)
    logger.info(f"Feature engineer saved to: {fe_path}")

    # Save metrics JSON
    metrics_path = os.path.join(cfg["paths"]["reports_dir"], "oof_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump({**oof_metrics, "optimal_threshold": optimal_thresh}, f, indent=2)

    elapsed = time.time() - start_time
    logger.info(f"\n✅ Training complete in {elapsed/60:.1f} minutes")
    logger.info(
        f"Final OOF — ROC-AUC: {oof_metrics['roc_auc']:.4f} | "
        f"PR-AUC: {oof_metrics['pr_auc']:.4f} | "
        f"F1: {oof_metrics['f1']:.4f}"
    )


if __name__ == "__main__":
    main()
