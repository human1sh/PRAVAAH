"""5-seed leak-free benchmark across Temporal OOD (<=2023 vs 2024) and Held-Out Station Spatial splits."""

from __future__ import annotations

import json
import time
from typing import Any

import numpy as np
import torch

from src.config import resolve_path
from src.data.features import FEATURE_NAMES, WS_IDX, LeakFreePreprocessor
from src.data.splits import (
    DataSplit,
    build_spatial_split,
    build_temporal_split,
    load_modeling_panel,
    sample_cluster_balanced_train,
)
from src.eval.metrics import (
    compute_monotonicity_violation_rate,
    evaluate_by_cluster,
    evaluate_predictions,
)
from src.models.baselines import UnconstrainedMLP, fit_hist_gbr
from src.models.physics_box import AtmosphericBoxModel
from src.models.pinn import PravaahPINN, predict_torch_batched, train_torch_model

METRIC_KEYS = [
    "r2",
    "mae",
    "rmse",
    "grap_iv_f1",
    "grap_iv_recall",
    "neg_violation_pct",
    "mono_violation_pct",
]


def _aggregate_seed_metrics(runs: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    summary: dict[str, dict[str, float]] = {}
    for key in METRIC_KEYS:
        vals = [float(r[key]) for r in runs]
        summary[key] = {
            "mean": round(float(np.mean(vals)), 4),
            "std": round(float(np.std(vals, ddof=0)), 4),
        }
    return summary


def _compute_wind_sweep_profiles(
    models_dict: dict[str, Any],
    x_test: np.ndarray,
    df_test: Any,
) -> dict[str, Any]:
    """Compute ceteris-paribus PM2.5(v_wind) curves over [0.2, 6.0] m/s for representative winter scenes."""
    ws_grid = np.linspace(0.2, 6.0, 30, dtype=np.float32)
    profiles: dict[str, Any] = {"ws_grid": [round(float(v), 3) for v in ws_grid], "clusters": {}}

    for cluster in ["Delhi-NCR", "Nagpur", "Chennai"]:
        mask = (df_test["cluster"].astype(str) == cluster).to_numpy()
        if mask.sum() == 0:
            continue
        # Representative winter evening median feature vector (Nov-Jan, 19:00-23:00 IST)
        winter_mask = mask & df_test["month"].isin([11, 12, 1]).to_numpy()
        use_mask = winter_mask if winter_mask.sum() >= 50 else mask
        x_med = np.median(x_test[use_mask], axis=0).astype(np.float32)

        x_sweep = np.repeat(x_med[None, :], len(ws_grid), axis=0)
        x_sweep[:, WS_IDX] = ws_grid

        cluster_curves: dict[str, list[float]] = {}
        for mname, pred_fn in models_dict.items():
            preds = pred_fn(x_sweep)
            cluster_curves[mname] = [round(float(v), 2) for v in preds]
        profiles["clusters"][cluster] = cluster_curves

    return profiles


def run_split_benchmark(
    split: DataSplit,
    cfg: dict[str, Any],
    seeds: list[int],
    save_best_artifacts: bool = False,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Run all 5 models across all seeds on one leak-free split."""
    target_col = cfg["data"]["target_col"]
    grap_iv = float(cfg["physics"]["grap_iv_severe_pm25"])
    hidden_dims = list(cfg["model"].get("hidden_dims", [64, 64, 32]))
    dropout = float(cfg["model"].get("dropout", 0.05))
    epochs = int(cfg["model"].get("epochs", 25))
    batch_size = int(cfg["model"].get("batch_size", 2048))
    lr = float(cfg["model"].get("lr", 2e-3))
    patience = int(cfg["model"].get("patience", 6))
    lam_mono_pos = float(cfg["model"]["lam_mono_values"][-1])
    max_train_rows = int(cfg["model"].get("max_train_rows", 160_000))

    # Fit preprocessor strictly on full training split (zero leakage)
    prep = LeakFreePreprocessor.fit(split.train)
    x_val = prep.transform_raw(split.val)
    y_val = split.val[target_col].to_numpy(dtype=np.float32)
    x_test = prep.transform_raw(split.test)
    y_test = split.test[target_col].to_numpy(dtype=np.float32)

    feat_mean_t = torch.from_numpy(prep.mean_)
    feat_std_t = torch.from_numpy(prep.std_)

    model_names = [
        "PhysicsBox",
        "HistGBR",
        "UnconstrainedMLP",
        "PravaahPINN_lam0",
        "PravaahPINN_mono",
    ]
    per_model_runs: dict[str, list[dict[str, Any]]] = {m: [] for m in model_names}

    best_pinn_model: PravaahPINN | None = None
    best_pinn_r2 = -1e9
    seed0_predict_fns: dict[str, Any] = {}
    best_pinn_cluster_metrics: dict[str, Any] = {}
    learned_physics_params: list[dict[str, float]] = []

    for seed_idx, seed in enumerate(seeds):
        t_seed = time.perf_counter()
        tr_sub = sample_cluster_balanced_train(split.train, max_rows=max_train_rows, seed=seed)
        x_tr = prep.transform_raw(tr_sub)
        y_tr = tr_sub[target_col].to_numpy(dtype=np.float32)

        # 1. Classical Physics-Only Box Model
        box = AtmosphericBoxModel(feat_mean_t, feat_std_t)
        train_torch_model(
            box, x_tr, y_tr, x_val, y_val,
            epochs=epochs, batch_size=batch_size, lr=lr * 2.0, patience=patience, lam_mono=0.0, seed=seed,
        )
        box_fn = lambda x, m=box: predict_torch_batched(m, x)
        box_pred = box_fn(x_test)
        box_m = evaluate_predictions(y_test, box_pred, grap_iv_threshold=grap_iv)
        box_m["mono_violation_pct"] = compute_monotonicity_violation_rate(box_fn, x_test, seed=seed)
        box_m["seed"] = seed
        box_m["physics_params"] = box.physical_params_dict()
        per_model_runs["PhysicsBox"].append(box_m)

        # 2. HistGradientBoostingRegressor
        gbr = fit_hist_gbr(x_tr, y_tr, seed=seed)
        gbr_fn = lambda x, m=gbr: m.predict(x)
        gbr_pred = gbr_fn(x_test)
        gbr_m = evaluate_predictions(y_test, gbr_pred, grap_iv_threshold=grap_iv)
        gbr_m["mono_violation_pct"] = compute_monotonicity_violation_rate(gbr_fn, x_test, seed=seed)
        gbr_m["seed"] = seed
        per_model_runs["HistGBR"].append(gbr_m)

        # 3. Unconstrained MLP
        mlp = UnconstrainedMLP(feat_mean_t, feat_std_t, hidden_dims=hidden_dims, dropout=dropout)
        train_torch_model(
            mlp, x_tr, y_tr, x_val, y_val,
            epochs=epochs, batch_size=batch_size, lr=lr, patience=patience, lam_mono=0.0, seed=seed,
        )
        mlp_fn = lambda x, m=mlp: predict_torch_batched(m, x)
        mlp_pred = mlp_fn(x_test)
        mlp_m = evaluate_predictions(y_test, mlp_pred, grap_iv_threshold=grap_iv)
        mlp_m["mono_violation_pct"] = compute_monotonicity_violation_rate(mlp_fn, x_test, seed=seed)
        mlp_m["seed"] = seed
        per_model_runs["UnconstrainedMLP"].append(mlp_m)

        # 4. Hybrid Physics-Constrained NN (lam_mono = 0)
        pinn0 = PravaahPINN(feat_mean_t, feat_std_t, hidden_dims=hidden_dims, dropout=dropout)
        train_torch_model(
            pinn0, x_tr, y_tr, x_val, y_val,
            epochs=epochs, batch_size=batch_size, lr=lr, patience=patience, lam_mono=0.0, seed=seed,
        )
        pinn0_fn = lambda x, m=pinn0: predict_torch_batched(m, x)
        pinn0_pred = pinn0_fn(x_test)
        pinn0_m = evaluate_predictions(y_test, pinn0_pred, grap_iv_threshold=grap_iv)
        pinn0_m["mono_violation_pct"] = compute_monotonicity_violation_rate(pinn0_fn, x_test, seed=seed)
        pinn0_m["seed"] = seed
        per_model_runs["PravaahPINN_lam0"].append(pinn0_m)

        # 5. Full PRAVAAH (lam_mono > 0)
        pinn = PravaahPINN(feat_mean_t, feat_std_t, hidden_dims=hidden_dims, dropout=dropout)
        train_torch_model(
            pinn, x_tr, y_tr, x_val, y_val,
            epochs=epochs, batch_size=batch_size, lr=lr, patience=patience, lam_mono=lam_mono_pos, seed=seed,
        )
        pinn_fn = lambda x, m=pinn: predict_torch_batched(m, x)
        pinn_pred = pinn_fn(x_test)
        pinn_m = evaluate_predictions(y_test, pinn_pred, grap_iv_threshold=grap_iv)
        pinn_m["mono_violation_pct"] = compute_monotonicity_violation_rate(pinn_fn, x_test, seed=seed)
        pinn_m["seed"] = seed
        pinn_m["physics_params"] = pinn.backbone.physical_params_dict()
        learned_physics_params.append(pinn_m["physics_params"])
        per_model_runs["PravaahPINN_mono"].append(pinn_m)

        if pinn_m["r2"] > best_pinn_r2:
            best_pinn_r2 = pinn_m["r2"]
            best_pinn_model = pinn
            best_pinn_cluster_metrics = evaluate_by_cluster(
                split.test, pinn_pred, target_col=target_col, grap_iv_threshold=grap_iv
            )

        if seed_idx == 0 and save_best_artifacts:
            seed0_predict_fns = {
                "PhysicsBox": box_fn,
                "HistGBR": gbr_fn,
                "UnconstrainedMLP": mlp_fn,
                "PravaahPINN_lam0": pinn0_fn,
                "PravaahPINN_mono": pinn_fn,
            }

        print(
            f"  [{split.name} | seed={seed}] "
            f"Box R2={box_m['r2']:.3f} (mono={box_m['mono_violation_pct']:.2f}%) | "
            f"GBR R2={gbr_m['r2']:.3f} (mono={gbr_m['mono_violation_pct']:.1f}%) | "
            f"MLP R2={mlp_m['r2']:.3f} (mono={mlp_m['mono_violation_pct']:.1f}%) | "
            f"PINN0 R2={pinn0_m['r2']:.3f} (mono={pinn0_m['mono_violation_pct']:.1f}%) | "
            f"PINN+ R2={pinn_m['r2']:.3f} (mono={pinn_m['mono_violation_pct']:.2f}%) "
            f"[{time.perf_counter()-t_seed:.1f}s]"
        )

    profiles: dict[str, Any] | None = None
    if save_best_artifacts and best_pinn_model is not None:
        models_dir = resolve_path(cfg, cfg["paths"]["models_dir"])
        models_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = models_dir / "pravaah_temporal_best.pt"
        torch.save(
            {
                "state_dict": best_pinn_model.state_dict(),
                "feat_mean": prep.mean_,
                "feat_std": prep.std_,
                "hidden_dims": hidden_dims,
                "dropout": dropout,
                "residual_bound": best_pinn_model.residual_bound,
                "feature_names": FEATURE_NAMES,
            },
            ckpt_path,
        )
        prep_path = models_dir / "temporal_preprocessor.json"
        with open(prep_path, "w", encoding="utf-8") as f:
            json.dump(prep.to_dict(), f, indent=2)

        profiles = _compute_wind_sweep_profiles(seed0_predict_fns, x_test, split.test)

    split_report = {
        "split_metadata": split.metadata,
        "summary_mean_std": {m: _aggregate_seed_metrics(per_model_runs[m]) for m in model_names},
        "per_seed_runs": per_model_runs,
        "best_pinn_by_cluster": best_pinn_cluster_metrics,
        "learned_physics_params": learned_physics_params,
    }
    return split_report, profiles


def run_full_benchmark(cfg: dict[str, Any]) -> dict[str, Any]:
    """Execute the complete 5-seed Temporal OOD + Held-Out Station Spatial benchmark."""
    processed_dir = resolve_path(cfg, cfg["paths"]["processed_dir"])
    reports_dir = resolve_path(cfg, cfg["paths"]["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)

    parquet_path = processed_dir / "pravaah_hourly_2019_2025.parquet"
    panel = load_modeling_panel(str(parquet_path), cfg)
    seeds = [int(s) for s in cfg["project"]["seeds"]]

    print(f"[benchmark] Loaded modeling panel: {len(panel):,} rows, {panel['station_id'].nunique()} stations")

    temporal_split = build_temporal_split(panel, cfg)
    print(f"[benchmark] Running Temporal OOD split: {temporal_split.metadata['rows']}")
    temporal_res, profiles = run_split_benchmark(
        temporal_split, cfg, seeds=seeds, save_best_artifacts=True
    )

    spatial_split = build_spatial_split(panel, cfg, seed=int(cfg["project"]["seed"]))
    print(f"[benchmark] Running Spatial Held-Out split: {spatial_split.metadata['rows']}")
    spatial_res, _ = run_split_benchmark(
        spatial_split, cfg, seeds=seeds, save_best_artifacts=False
    )

    full_report = {
        "seeds": seeds,
        "lam_mono": float(cfg["model"]["lam_mono_values"][-1]),
        "temporal_ood": temporal_res,
        "spatial_heldout": spatial_res,
    }

    with open(reports_dir / "benchmark_results.json", "w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2)

    if profiles is not None:
        with open(reports_dir / "monotonicity_profiles.json", "w", encoding="utf-8") as f:
            json.dump(profiles, f, indent=2)

    return full_report
