"""Meteorology-normalized 2024 NCAP compliance & GRAP-IV alert audit using PRAVAAH."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from src.config import resolve_path
from src.data.features import FEATURE_NAMES, METEO_COLS, LeakFreePreprocessor
from src.data.splits import build_temporal_split, load_modeling_panel
from src.deploy.onnx_bench import load_saved_pinn
from src.eval.metrics import evaluate_predictions
from src.models.pinn import predict_torch_batched


def run_ncap_2024_audit(cfg: dict[str, Any]) -> dict[str, Any]:
    """Separate 2024 weather stagnation/ventilation from emission trends across Pune, Nagpur, Delhi-NCR.

    Method (Counterfactual Meteorology Normalization):
      1. Compute 2019-2023 climatological median meteorology (ws, rh, at, sr) per (cluster, month, hour).
      2. Evaluate trained PravaahPINN on:
           (a) Actual 2024 features -> y_hat_2024_actual
           (b) 2024 non-meteo features + 2019-2023 climatological meteorology -> y_hat_2024_clim_meteo
      3. Weather Stagnation / Ventilation Effect = mean(y_hat_2024_actual - y_hat_2024_clim_meteo)
         (>0 means 2024 weather was more stagnant/unfavorable than 2019-2023; <0 means better ventilation).
      4. Meteorology-Normalized 2024 PM2.5 = Observed_2024 - Weather_Effect
         Emission/Source Trend vs 2019-2023 = Meteo_Normalized_2024 - Observed_2019_2023.
    """
    processed_dir = resolve_path(cfg, cfg["paths"]["processed_dir"])
    models_dir = resolve_path(cfg, cfg["paths"]["models_dir"])
    reports_dir = resolve_path(cfg, cfg["paths"]["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)

    panel = load_modeling_panel(str(processed_dir / "pravaah_hourly_2019_2025.parquet"), cfg)
    split = build_temporal_split(panel, cfg)
    prep = LeakFreePreprocessor.fit(split.train)
    model = load_saved_pinn(models_dir / "pravaah_temporal_best.pt")

    naaqs_annual = float(cfg["physics"]["naaqs_annual_pm25"])
    naaqs_24h = float(cfg["physics"]["naaqs_24h_pm25"])
    grap_iv = float(cfg["physics"]["grap_iv_severe_pm25"])
    target_col = cfg["data"]["target_col"]
    test_yr = int(cfg["splits"]["temporal_test_year"])

    df_base = panel.loc[panel["year"] < test_yr].copy()
    df_2024 = panel.loc[panel["year"] == test_yr].copy()

    # Build 2019-2023 climatological meteorology table by (cluster, month, hour)
    x_base_raw = prep.transform_raw(df_base)
    base_meteo_df = pd.DataFrame(x_base_raw[:, : len(METEO_COLS)], columns=METEO_COLS)
    base_meteo_df["cluster"] = df_base["cluster"].astype(str).to_numpy()
    base_meteo_df["month"] = df_base["month"].to_numpy()
    base_meteo_df["hour"] = df_base["hour"].to_numpy()
    clim = base_meteo_df.groupby(["cluster", "month", "hour"], as_index=False)[METEO_COLS].median()

    # Prepare 2024 actual and climatological-meteorology feature matrices
    x_2024_actual = prep.transform_raw(df_2024)
    keys_2024 = df_2024[["cluster", "month", "hour"]].copy()
    keys_2024["cluster"] = keys_2024["cluster"].astype(str)
    merged_clim = keys_2024.merge(clim, on=["cluster", "month", "hour"], how="left")

    x_2024_clim = x_2024_actual.copy()
    for idx, col in enumerate(METEO_COLS):
        vals = merged_clim[col].to_numpy(dtype=np.float32)
        valid = ~np.isnan(vals)
        x_2024_clim[valid, idx] = vals[valid]

    pred_actual = predict_torch_batched(model, x_2024_actual)
    pred_clim = predict_torch_batched(model, x_2024_clim)

    cluster_audits: dict[str, Any] = {}
    for cluster in ["Delhi-NCR", "Nagpur", "Chennai"]:
        b_mask = (df_base["cluster"].astype(str) == cluster).to_numpy()
        c_mask = (df_2024["cluster"].astype(str) == cluster).to_numpy()

        obs_base_mean = float(df_base.loc[b_mask, target_col].mean())
        obs_2024_arr = df_2024.loc[c_mask, target_col].to_numpy(dtype=np.float64)
        obs_2024_mean = float(obs_2024_arr.mean())

        ws_base_mean = float(df_base.loc[b_mask, "ws"].mean())
        ws_2024_mean = float(df_2024.loc[c_mask, "ws"].mean())

        p_act = pred_actual[c_mask]
        p_clm = pred_clim[c_mask]
        weather_effect = float(np.mean(p_act - p_clm))
        meteo_norm_2024 = obs_2024_mean - weather_effect
        emission_trend = meteo_norm_2024 - obs_base_mean
        raw_change = obs_2024_mean - obs_base_mean

        alert_metrics = evaluate_predictions(obs_2024_arr, p_act, grap_iv_threshold=grap_iv)

        # Monthly 2024 decomposition for plotting
        sub24 = df_2024.loc[c_mask].copy()
        sub24["_obs"] = obs_2024_arr
        sub24["_we"] = (p_act - p_clm).astype(np.float64)
        monthly = []
        for m_num, grp in sub24.groupby("month"):
            obs_m = float(grp["_obs"].mean())
            we_m = float(grp["_we"].mean())
            monthly.append(
                {
                    "month": int(m_num),
                    "obs_pm25": round(obs_m, 2),
                    "weather_effect": round(we_m, 2),
                    "meteo_norm_pm25": round(obs_m - we_m, 2),
                    "grap_iv_hours": int((grp["_obs"] > grap_iv).sum()),
                }
            )

        cluster_audits[cluster] = {
            "n_hours_2024": int(c_mask.sum()),
            "obs_2019_2023_mean_pm25": round(obs_base_mean, 2),
            "obs_2024_mean_pm25": round(obs_2024_mean, 2),
            "raw_delta_vs_baseline": round(raw_change, 2),
            "weather_stagnation_effect_ugm3": round(weather_effect, 2),
            "meteo_normalized_2024_pm25": round(meteo_norm_2024, 2),
            "emission_trend_vs_baseline_ugm3": round(emission_trend, 2),
            "ws_2019_2023_mean_ms": round(ws_base_mean, 3),
            "ws_2024_mean_ms": round(ws_2024_mean, 3),
            "naaqs_annual_compliant_raw": bool(obs_2024_mean <= naaqs_annual),
            "naaqs_annual_compliant_meteo_norm": bool(meteo_norm_2024 <= naaqs_annual),
            "pct_hours_above_naaqs_24h": round(100.0 * float(np.mean(obs_2024_arr > naaqs_24h)), 2),
            "grap_iv_observed_hours": int(np.sum(obs_2024_arr > grap_iv)),
            "grap_iv_predicted_hours": int(np.sum(p_act > grap_iv)),
            "model_2024_metrics": alert_metrics,
            "monthly_2024": monthly,
        }

    report = {
        "thresholds_ugm3": {
            "naaqs_annual": naaqs_annual,
            "naaqs_24h": naaqs_24h,
            "grap_iv_severe": grap_iv,
        },
        "feature_names_used": FEATURE_NAMES,
        "clusters": cluster_audits,
    }
    with open(reports_dir / "ncap_2024_audit.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report
