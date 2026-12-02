"""Comprehensive QA/QC data audit for the ingested CPCB CAAQM 2019-2024 dataset."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from src.config import resolve_path


def _dist_summary(series: pd.Series) -> dict[str, float | int | None]:
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if clean.empty:
        return {"count": 0, "mean": None, "std": None, "p50": None, "p90": None, "p95": None, "p99": None, "max": None}
    q = np.quantile(clean.to_numpy(dtype=np.float64), [0.50, 0.90, 0.95, 0.99])
    return {
        "count": int(len(clean)),
        "mean": round(float(clean.mean()), 3),
        "std": round(float(clean.std()), 3),
        "p50": round(float(q[0]), 3),
        "p90": round(float(q[1]), 3),
        "p95": round(float(q[2]), 3),
        "p99": round(float(q[3]), 3),
        "max": round(float(clean.max()), 3),
    }


def audit_dataframe(df: pd.DataFrame, cfg: dict[str, Any]) -> tuple[dict[str, Any], pd.DataFrame]:
    """Run statistical, missingness, physical-correlation, and NCAP/GRAP-IV exceedance audits."""
    target_col = cfg["data"]["target_col"]
    meteo_cols = list(cfg["data"]["meteo_features"])
    copoll_cols = list(cfg["data"]["copollutant_features"])
    all_num_cols = [target_col, cfg["data"]["optional_target_col"], *meteo_cols, *copoll_cols]
    present_cols = [c for c in all_num_cols if c in df.columns]

    grap_iv = float(cfg["physics"]["grap_iv_severe_pm25"])
    naaqs_24h = float(cfg["physics"]["naaqs_24h_pm25"])
    naaqs_annual = float(cfg["physics"]["naaqs_annual_pm25"])
    min_station_rows = int(cfg["data"]["min_station_valid_rows"])

    # Global missingness (%)
    missing_pct_global = {
        col: round(100.0 * float(df[col].isna().mean()), 2) for col in present_cols
    }

    # Missingness by cluster
    missing_pct_by_cluster: dict[str, dict[str, float]] = {}
    for cluster, grp in df.groupby("cluster", observed=True):
        missing_pct_by_cluster[str(cluster)] = {
            col: round(100.0 * float(grp[col].isna().mean()), 2) for col in present_cols
        }

    # Complete-case counts for target + wind + meteo + co-pollutants
    has_pm25_ws = df[target_col].notna() & df["ws"].notna()
    has_all_meteo = has_pm25_ws & df[meteo_cols].notna().all(axis=1)
    has_all_features = has_all_meteo & df[copoll_cols].notna().all(axis=1)

    # Yearly x cluster summary
    yearly_cluster: dict[str, dict[str, Any]] = {}
    for (cluster, yr), grp in df.groupby(["cluster", "year"], observed=True):
        pm = grp[target_col].dropna()
        ws = grp["ws"].dropna()
        key = f"{cluster}_{int(yr)}"
        yearly_cluster[key] = {
            "cluster": str(cluster),
            "year": int(yr),
            "total_hours": int(len(grp)),
            "valid_pm25_hours": int(len(pm)),
            "valid_pm25_ws_hours": int((grp[target_col].notna() & grp["ws"].notna()).sum()),
            "active_stations": int(grp["station_id"].nunique()),
            "pm25_mean": round(float(pm.mean()), 2) if not pm.empty else None,
            "pm25_median": round(float(pm.median()), 2) if not pm.empty else None,
            "pm25_p95": round(float(pm.quantile(0.95)), 2) if not pm.empty else None,
            "ws_mean": round(float(ws.mean()), 3) if not ws.empty else None,
            "pct_above_naaqs_24h": round(100.0 * float((pm > naaqs_24h).mean()), 2) if not pm.empty else None,
            "grap_iv_hours": int((pm > grap_iv).sum()),
            "pct_grap_iv": round(100.0 * float((pm > grap_iv).mean()), 3) if not pm.empty else None,
            "exceeds_naaqs_annual": bool(pm.mean() > naaqs_annual) if not pm.empty else None,
        }

    # Empirical wind-dilution check: Spearman corr(ws, pm25) per cluster
    wind_dilution_audit: dict[str, dict[str, float | int | None]] = {}
    for cluster, grp in df.groupby("cluster", observed=True):
        valid = grp[[target_col, "ws"]].dropna()
        if len(valid) >= 30:
            rho, pval = stats.spearmanr(valid["ws"].to_numpy(), valid[target_col].to_numpy())
            # Also compare low wind (<1 m/s) vs breezy (>3 m/s) median PM2.5
            calm = valid.loc[valid["ws"] < 1.0, target_col]
            breezy = valid.loc[valid["ws"] > 3.0, target_col]
            wind_dilution_audit[str(cluster)] = {
                "n_pairs": int(len(valid)),
                "spearman_rho": round(float(rho), 4),
                "p_value": float(pval),
                "calm_ws_lt1_median_pm25": round(float(calm.median()), 2) if not calm.empty else None,
                "breezy_ws_gt3_median_pm25": round(float(breezy.median()), 2) if not breezy.empty else None,
            }
        else:
            wind_dilution_audit[str(cluster)] = {"n_pairs": int(len(valid)), "spearman_rho": None, "p_value": None}

    # Station-level inventory
    station_rows: list[dict[str, Any]] = []
    for (cluster, city, sid, sname), grp in df.groupby(
        ["cluster", "city", "station_id", "station_name"], observed=True
    ):
        pm = grp[target_col].dropna()
        pm_ws = grp[[target_col, "ws"]].dropna()
        years_present = sorted(int(y) for y in grp["year"].unique())
        test_yr = int(cfg["splits"]["temporal_test_year"])
        has_test_yr = test_yr in years_present
        has_pre_test = any(y < test_yr for y in years_present)
        station_rows.append(
            {
                "cluster": str(cluster),
                "city": str(city),
                "station_id": str(sid),
                "station_name": str(sname),
                "total_hours": int(len(grp)),
                "valid_pm25_hours": int(len(pm)),
                "valid_pm25_ws_hours": int(len(pm_ws)),
                "years_active": len(years_present),
                "first_year": years_present[0],
                "last_year": years_present[-1],
                "has_pre_test_and_test": bool(has_pre_test and has_test_yr),
                "mean_pm25": round(float(pm.mean()), 2) if not pm.empty else np.nan,
                "p95_pm25": round(float(pm.quantile(0.95)), 2) if not pm.empty else np.nan,
                "grap_iv_hours": int((pm > grap_iv).sum()),
                "eligible_for_modeling": bool(len(pm_ws) >= min_station_rows),
            }
        )
    station_df = pd.DataFrame(station_rows).sort_values(
        ["cluster", "valid_pm25_ws_hours"], ascending=[True, False]
    ).reset_index(drop=True)

    report: dict[str, Any] = {
        "dataset_overview": {
            "total_hourly_rows": int(len(df)),
            "unique_stations": int(df["station_id"].nunique()),
            "eligible_stations": int(station_df["eligible_for_modeling"].sum()) if not station_df.empty else 0,
            "date_min_ist": str(df["timestamp_ist"].min()),
            "date_max_ist": str(df["timestamp_ist"].max()),
            "clusters": sorted(str(c) for c in df["cluster"].unique()),
            "cities": sorted(str(c) for c in df["city"].unique()),
            "valid_pm25_ws_rows": int(has_pm25_ws.sum()),
            "valid_all_meteo_rows": int(has_all_meteo.sum()),
            "valid_all_features_rows": int(has_all_features.sum()),
        },
        "missingness_pct_global": missing_pct_global,
        "missingness_pct_by_cluster": missing_pct_by_cluster,
        "pm25_distribution_by_cluster": {
            str(cluster): _dist_summary(grp[target_col])
            for cluster, grp in df.groupby("cluster", observed=True)
        },
        "ws_distribution_by_cluster": {
            str(cluster): _dist_summary(grp["ws"])
            for cluster, grp in df.groupby("cluster", observed=True)
        },
        "wind_dilution_empirical_check": wind_dilution_audit,
        "yearly_cluster_summary": yearly_cluster,
    }
    return report, station_df


def run_dataset_audit(cfg: dict[str, Any], dataset_path: Path | None = None) -> dict[str, Any]:
    """Load the unified hourly dataset, run full QA/QC audit, and persist reports."""
    processed_dir = resolve_path(cfg, cfg["paths"]["processed_dir"])
    reports_dir = resolve_path(cfg, cfg["paths"]["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)

    path = dataset_path if dataset_path is not None else processed_dir / "vayu_hourly_2019_2025.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"Unified dataset not found at {path}. Run `python main.py ingest` first."
        )

    df = pd.read_parquet(path)
    report, station_df = audit_dataframe(df, cfg)

    audit_path = reports_dir / "dataset_audit.json"
    with open(audit_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    inventory_path = reports_dir / "station_inventory.csv"
    station_df.to_csv(inventory_path, index=False)

    return report
