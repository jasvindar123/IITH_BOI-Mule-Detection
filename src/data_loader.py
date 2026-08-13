"""
data_loader.py
--------------
Memory-efficient data loading, type downcasting, missing-value imputation,
zero-variance removal, and duplicate cleaning for the mule account detection
pipeline.
"""

import gc
import logging
import os
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import yaml
from sklearn.preprocessing import MinMaxScaler

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_config(config_path: str = "config/config.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def downcast_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Reduce memory by downcasting float64→float32 and int64→int32.
    Returns the downcast DataFrame in-place.
    """
    float_cols = df.select_dtypes(include=["float64"]).columns
    int_cols   = df.select_dtypes(include=["int64"]).columns

    df[float_cols] = df[float_cols].astype(np.float32)
    df[int_cols]   = df[int_cols].astype(np.int32)

    logger.info(
        f"Downcast complete — float64→float32 ({len(float_cols)} cols), "
        f"int64→int32 ({len(int_cols)} cols)"
    )
    return df


# ---------------------------------------------------------------------------
# Core Loader
# ---------------------------------------------------------------------------

class DataLoader:
    """
    Handles end-to-end data ingestion and cleaning for the mule detection
    pipeline.

    Parameters
    ----------
    config_path : str
        Path to config.yaml.
    """

    def __init__(self, config_path: str = "config/config.yaml"):
        self.cfg = _load_config(config_path)
        self.target_col = self.cfg["target"]["column"]
        self.key_features = self.cfg["key_bank_features"]
        self.na_strategy = self.cfg["preprocessing"]["na_fill_strategy"]
        self.var_thresh = self.cfg["preprocessing"]["variance_threshold"]
        self.drop_dupes = self.cfg["preprocessing"]["drop_duplicate_rows"]

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load(self, path: Optional[str] = None) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Full pipeline: load → downcast → clean → impute → select features.

        Returns
        -------
        X : pd.DataFrame — feature matrix
        y : pd.Series    — binary target vector
        """
        raw_path = path or self.cfg["paths"]["raw_data"]
        logger.info(f"Loading dataset from: {raw_path}")

        df = self._read_csv(raw_path)
        df = self._drop_index_col(df)
        df = downcast_dataframe(df)
        df = self._drop_all_na_cols(df)

        if self.drop_dupes:
            n_before = len(df)
            df = df.drop_duplicates()
            logger.info(f"Dropped {n_before - len(df)} duplicate rows")

        df = self._impute_missing(df)
        df = self._remove_zero_variance(df)

        y = df[self.target_col].astype(np.int8)
        X = df.drop(columns=[self.target_col])

        gc.collect()
        logger.info(
            f"Data loaded — X: {X.shape}, y: {y.shape}, "
            f"Positive rate: {y.mean()*100:.2f}%"
        )
        return X, y

    def get_memory_usage(self, df: pd.DataFrame) -> str:
        mb = df.memory_usage(deep=True).sum() / 1e6
        return f"{mb:.1f} MB"

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _read_csv(self, path: str) -> pd.DataFrame:
        # Read in chunks to handle large files gracefully
        chunks = []
        for chunk in pd.read_csv(
            path,
            chunksize=2000,
            low_memory=False,
            na_values=["NA", "na", "NaN", "", " "],
        ):
            chunks.append(chunk)
        df = pd.concat(chunks, ignore_index=True)
        logger.info(f"Raw shape: {df.shape}")
        return df

    def _drop_index_col(self, df: pd.DataFrame) -> pd.DataFrame:
        # Drop the unnamed index column if present
        unnamed = [c for c in df.columns if str(c).strip() in ("", "Unnamed: 0")]
        if unnamed:
            df = df.drop(columns=unnamed)
            logger.info(f"Dropped index columns: {unnamed}")
        return df

    def _drop_all_na_cols(self, df: pd.DataFrame) -> pd.DataFrame:
        all_na = df.columns[df.isnull().all()].tolist()
        if all_na:
            df = df.drop(columns=all_na)
            logger.info(f"Dropped {len(all_na)} fully-NA columns")
        return df

    def _impute_missing(self, df: pd.DataFrame) -> pd.DataFrame:
        logger.info(f"Imputing missing values using strategy: {self.na_strategy}")
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        # Remove target col from imputation candidates
        impute_cols = [c for c in num_cols if c != self.target_col]

        if self.na_strategy == "median":
            fill_vals = df[impute_cols].median()
        elif self.na_strategy == "mean":
            fill_vals = df[impute_cols].mean()
        else:  # zero
            fill_vals = pd.Series(0, index=impute_cols)

        df[impute_cols] = df[impute_cols].fillna(fill_vals)

        # Safety: fill any residual NAs with 0
        df = df.fillna(0)
        assert df.isnull().sum().sum() == 0, "Residual NAs found after imputation"
        logger.info("Imputation complete — zero NAs remaining")
        return df

    def _remove_zero_variance(self, df: pd.DataFrame) -> pd.DataFrame:
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        feature_cols = [c for c in num_cols if c != self.target_col]

        variances = df[feature_cols].var()
        low_var_cols = variances[variances < self.var_thresh].index.tolist()

        # Always keep key bank features even if low variance
        low_var_cols = [
            c for c in low_var_cols if c not in self.key_features
        ]

        if low_var_cols:
            df = df.drop(columns=low_var_cols)
            logger.info(
                f"Removed {len(low_var_cols)} near-zero variance features "
                f"(threshold={self.var_thresh})"
            )
        return df


# ---------------------------------------------------------------------------
# Standalone helper for Colab / scripts
# ---------------------------------------------------------------------------

def load_data(
    path: str = "DataSet.csv",
    config_path: str = "config/config.yaml",
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Convenience wrapper around DataLoader.load().
    Suitable for direct import in notebook cells.
    """
    loader = DataLoader(config_path=config_path)
    return loader.load(path=path)
