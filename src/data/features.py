"""Feature engineering and leak-free train-only imputation/scaling for VAYU-PINN."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

METEO_COLS = ["ws", "rh", "at", "sr"]
COPOLL_COLS = ["no2", "so2", "co", "ozone"]
TIME_COLS = ["hour_sin", "hour_cos", "doy_sin", "doy_cos", "is_weekend"]
CLUSTER_COLS = ["cluster_delhi", "cluster_nagpur", "cluster_chennai"]

# Canonical 16-feature vector order:
#   0: ws (m/s, physical wind speed — used directly by dispersion backbone & autograd)
#   1: rh (%, physical relative humidity — used directly by hygroscopic factor)
#   2..7: at, sr, no2, so2, co, ozone
#   8..12: diurnal & seasonal cyclic features
#   13..15: cluster indicators
FEATURE_NAMES: list[str] = [*METEO_COLS, *COPOLL_COLS, *TIME_COLS, *CLUSTER_COLS]
WS_IDX = 0
RH_IDX = 1
SOURCE_FEATURE_INDICES: list[int] = list(range(2, len(FEATURE_NAMES)))


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add diurnal/seasonal cyclic encodings and cluster indicator columns."""
    out = df.copy()
    hour = out["hour"].to_numpy(dtype=np.float32)
    doy = out["dayofyear"].to_numpy(dtype=np.float32)

    out["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0).astype(np.float32)
    out["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0).astype(np.float32)
    out["doy_sin"] = np.sin(2.0 * np.pi * doy / 365.25).astype(np.float32)
    out["doy_cos"] = np.cos(2.0 * np.pi * doy / 365.25).astype(np.float32)
    out["is_weekend"] = (out["dayofweek"].to_numpy() >= 5).astype(np.float32)

    out["cluster_delhi"] = (out["cluster"] == "Delhi-NCR").astype(np.float32)
    out["cluster_nagpur"] = (out["cluster"] == "Nagpur").astype(np.float32)
    out["cluster_chennai"] = (out["cluster"] == "Chennai").astype(np.float32)
    return out


@dataclass
class LeakFreePreprocessor:
    """Fits imputation medians and standardization stats strictly on the training split."""

    impute_cols: list[str]
    cluster_medians: dict[str, dict[str, float]]
    global_medians: dict[str, float]
    mean_: np.ndarray
    std_: np.ndarray

    @classmethod
    def fit(cls, train_df: pd.DataFrame) -> "LeakFreePreprocessor":
        impute_cols = [c for c in [*METEO_COLS, *COPOLL_COLS] if c != "ws"]
        global_medians = {
            c: float(np.nanmedian(train_df[c].to_numpy(dtype=np.float64)))
            for c in impute_cols
        }
        cluster_medians: dict[str, dict[str, float]] = {}
        for cluster, grp in train_df.groupby("cluster", observed=True):
            cluster_medians[str(cluster)] = {}
            for c in impute_cols:
                vals = grp[c].dropna()
                cluster_medians[str(cluster)][c] = (
                    float(vals.median()) if not vals.empty else global_medians[c]
                )

        # Compute feature mean/std on imputed training features
        x_train = cls._impute_to_matrix(train_df, impute_cols, cluster_medians, global_medians)
        mean_ = x_train.mean(axis=0).astype(np.float32)
        std_ = x_train.std(axis=0).astype(np.float32)
        std_ = np.where(std_ < 1e-6, 1.0, std_).astype(np.float32)
        return cls(
            impute_cols=impute_cols,
            cluster_medians=cluster_medians,
            global_medians=global_medians,
            mean_=mean_,
            std_=std_,
        )

    @staticmethod
    def _impute_to_matrix(
        df: pd.DataFrame,
        impute_cols: list[str],
        cluster_medians: dict[str, dict[str, float]],
        global_medians: dict[str, float],
    ) -> np.ndarray:
        work = df[FEATURE_NAMES].copy()
        clusters = df["cluster"].astype(str).to_numpy()
        for c in impute_cols:
            arr = work[c].to_numpy(dtype=np.float32, copy=True)
            na_mask = np.isnan(arr)
            if na_mask.any():
                for cl, med_map in cluster_medians.items():
                    m = na_mask & (clusters == cl)
                    if m.any():
                        arr[m] = med_map.get(c, global_medians[c])
                still_na = np.isnan(arr)
                if still_na.any():
                    arr[still_na] = global_medians[c]
            work[c] = arr
        return work.to_numpy(dtype=np.float32)

    def transform_raw(self, df: pd.DataFrame) -> np.ndarray:
        """Return imputed feature matrix in physical units (N, 16)."""
        return self._impute_to_matrix(df, self.impute_cols, self.cluster_medians, self.global_medians)

    def transform_normalized(self, x_raw: np.ndarray) -> np.ndarray:
        """Standardize raw feature matrix using training mean and std."""
        return ((x_raw - self.mean_) / self.std_).astype(np.float32)

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_names": FEATURE_NAMES,
            "impute_cols": self.impute_cols,
            "cluster_medians": self.cluster_medians,
            "global_medians": self.global_medians,
            "mean": self.mean_.tolist(),
            "std": self.std_.tolist(),
        }
