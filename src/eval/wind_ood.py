"""High-Wind OOD Extrapolation experiment (vis_1 analog) on real Delhi-NCR CPCB data.

Trains all models strictly on calm-to-moderate winds (WS <= 2.5 m/s, years <= 2023),
excludes a 2.5-3.0 m/s gap, and evaluates binned ground-truth vs. predicted PM2.5 across
the full 0-7 m/s wind spectrum in 2024 (including unseen OOD high winds WS > 3.0 m/s).
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
import torch

from src.config import resolve_path
from src.data.features import LeakFreePreprocessor
from src.data.splits import load_modeling_panel
from src.eval.metrics import evaluate_predictions
from src.models.baselines import UnconstrainedMLP, fit_hist_gbr
from src.models.physics_box import AtmosphericBoxModel
from src.models.pinn import VayuPINN, predict_torch_batched, train_torch_model


def run_wind_ood_extrapolation(
    cfg: dict[str, Any],
    train_ws_max: float = 2.5,
    test_ood_ws_min: float = 3.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Train on WS <= 2.5 m/s and evaluate binned extrapolation on real 2024 data up to 7 m/s."""
    processed_dir = resolve_path(cfg, cfg["paths"]["processed_dir"])
    reports_dir = resolve_path(cfg, cfg["paths"]["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)

    panel = load_modeling_panel(str(processed_dir / "vayu_hourly_2019_2025.parquet"), cfg)
    delhi = panel.loc[panel["cluster"] == "Delhi-NCR"].reset_index(drop=True)
    target_col = cfg["data"]["target_col"]
    grap_iv = float(cfg["physics"]["grap_iv_severe_pm25"])
    tr_end = int(cfg["splits"]["temporal_train_end_year"])
    val_yr = int(cfg["splits"]["temporal_val_year"])
    test_yr = int(cfg["splits"]["temporal_test_year"])

    train_pool = delhi.loc[(delhi["year"] <= tr_end) & (delhi["ws"] <= train_ws_max)]
    val_df = delhi.loc[(delhi["year"] == val_yr) & (delhi["ws"] <= train_ws_max)].reset_index(drop=True)
    eval_2024 = delhi.loc[delhi["year"] == test_yr].reset_index(drop=True)

    train_df = train_pool.sample(n=min(100_000, len(train_pool)), random_state=seed).reset_index(drop=True)

    # Fit preprocessor strictly on low-to-moderate wind training data
    prep = LeakFreePreprocessor.fit(train_df)
    x_tr = prep.transform_raw(train_df)
    y_tr = train_df[target_col].to_numpy(dtype=np.float32)
    x_va = prep.transform_raw(val_df)
    y_va = val_df[target_col].to_numpy(dtype=np.float32)
    x_ev = prep.transform_raw(eval_2024)
    y_ev = eval_2024[target_col].to_numpy(dtype=np.float32)

    feat_mean_t = torch.from_numpy(prep.mean_)
    feat_std_t = torch.from_numpy(prep.std_)
    hidden_dims = list(cfg["model"].get("hidden_dims", [64, 64, 32]))
    dropout = float(cfg["model"].get("dropout", 0.05))
    epochs = int(cfg["model"].get("epochs", 20))
    batch_size = int(cfg["model"].get("batch_size", 2048))
    lr = float(cfg["model"].get("lr", 2.5e-3))
    patience = int(cfg["model"].get("patience", 5))
    lam_mono = float(cfg["model"]["lam_mono_values"][-1])

    # 1. Physics Box Only
    box = AtmosphericBoxModel(feat_mean_t, feat_std_t)
    train_torch_model(
        box, x_tr, y_tr, x_va, y_va,
        epochs=epochs, batch_size=batch_size, lr=lr * 2.0, patience=patience, lam_mono=0.0, seed=seed,
    )
    pred_box = predict_torch_batched(box, x_ev)

    # 2. HistGradientBoosting
    gbr = fit_hist_gbr(x_tr, y_tr, seed=seed)
    pred_gbr = gbr.predict(x_ev).astype(np.float32)

    # 3. Unconstrained MLP
    mlp = UnconstrainedMLP(feat_mean_t, feat_std_t, hidden_dims=hidden_dims, dropout=dropout)
    train_torch_model(
        mlp, x_tr, y_tr, x_va, y_va,
        epochs=epochs, batch_size=batch_size, lr=lr, patience=patience, lam_mono=0.0, seed=seed,
    )
    pred_mlp = predict_torch_batched(mlp, x_ev)

    # 4. VAYU-PINN (lam_mono > 0)
    pinn = VayuPINN(feat_mean_t, feat_std_t, hidden_dims=hidden_dims, dropout=dropout)
    train_torch_model(
        pinn, x_tr, y_tr, x_va, y_va,
        epochs=epochs, batch_size=batch_size, lr=lr, patience=patience, lam_mono=lam_mono, seed=seed,
    )
    pred_pinn = predict_torch_batched(pinn, x_ev)

    preds_map = {
        "Actual Data": y_ev,
        "HistGBR": pred_gbr,
        "UnconstrainedMLP": pred_mlp,
        "PhysicsBox": pred_box,
        "VayuPINN_mono": pred_pinn,
    }

    # Evaluate OOD metrics strictly on WS > test_ood_ws_min in 2024
    ws_ev = eval_2024["ws"].to_numpy(dtype=np.float64)
    ood_mask = ws_ev > test_ood_ws_min
    ood_metrics: dict[str, Any] = {}
    for name in ["PhysicsBox", "HistGBR", "UnconstrainedMLP", "VayuPINN_mono"]:
        m = evaluate_predictions(y_ev[ood_mask], preds_map[name][ood_mask], grap_iv_threshold=grap_iv)
        m["mean_bias_ugm3"] = round(float(np.mean(preds_map[name][ood_mask] - y_ev[ood_mask])), 2)
        ood_metrics[name] = m

    # Compute binned means across 0.0 -> 7.0 m/s (0.5 m/s bins, >= 30 obs per bin)
    edges = np.arange(0.0, 7.5, 0.5)
    bin_centers: list[float] = []
    bin_counts: list[int] = []
    binned_curves: dict[str, list[float]] = {k: [] for k in preds_map}

    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (ws_ev >= lo) & (ws_ev < hi)
        cnt = int(m.sum())
        if cnt < 30:
            continue
        bin_centers.append(round(float(0.5 * (lo + hi)), 2))
        bin_counts.append(cnt)
        for k, arr in preds_map.items():
            binned_curves[k].append(round(float(np.mean(arr[m])), 2))

    report = {
        "cluster": "Delhi-NCR",
        "train_ws_max": train_ws_max,
        "test_ood_ws_min": test_ood_ws_min,
        "n_train_rows": int(len(train_df)),
        "n_eval_2024_rows": int(len(eval_2024)),
        "n_ood_high_wind_rows": int(ood_mask.sum()),
        "ood_metrics_ws_gt_3": ood_metrics,
        "bin_centers_ms": bin_centers,
        "bin_counts": bin_counts,
        "binned_mean_pm25": binned_curves,
    }

    with open(reports_dir / "wind_ood_extrapolation.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report
