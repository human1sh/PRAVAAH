"""Unit tests for physics guarantees, autograd monotonicity penalty, and leak-free splits."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from src.config import load_config
from src.data.features import FEATURE_NAMES, WS_IDX, LeakFreePreprocessor, add_engineered_features
from src.data.splits import build_spatial_split, build_temporal_split
from src.eval.metrics import compute_monotonicity_violation_rate, evaluate_predictions
from src.models.physics_box import AtmosphericBoxModel
from src.models.pinn import (
    PravaahPINN,
    build_optimizer_param_groups,
    compute_wind_monotonicity_penalty,
    predict_torch_batched,
)


def _dummy_features(n: int = 256, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 1.0, size=(n, len(FEATURE_NAMES))).astype(np.float32)
    x[:, WS_IDX] = rng.uniform(0.1, 8.0, size=n).astype(np.float32)
    x[:, 1] = rng.uniform(15.0, 95.0, size=n).astype(np.float32)
    return x


def test_atmospheric_box_model_strict_nonneg_and_monotonic() -> None:
    x = _dummy_features(512, seed=7)
    mean = torch.from_numpy(x.mean(axis=0))
    std = torch.from_numpy(np.maximum(x.std(axis=0), 1e-3))
    box = AtmosphericBoxModel(mean, std)

    preds = predict_torch_batched(box, x)
    assert np.all(preds >= 0.0), "Box model produced negative PM2.5!"

    viol = compute_monotonicity_violation_rate(lambda arr: predict_torch_batched(box, arr), x)
    assert viol == 0.0, f"Box model violated wind monotonicity: {viol}%"


def test_pravaah_nonneg_and_autograd_penalty_finite() -> None:
    x = _dummy_features(128, seed=11)
    mean = torch.from_numpy(x.mean(axis=0))
    std = torch.from_numpy(np.maximum(x.std(axis=0), 1e-3))
    model = PravaahPINN(mean, std, hidden_dims=[32, 16], dropout=0.0, residual_bound=0.35)

    x_t = torch.from_numpy(x)
    y_hat, mono_pen = compute_wind_monotonicity_penalty(model, x_t)
    assert torch.all(y_hat >= 0.0)
    assert torch.isfinite(mono_pen)
    assert float(mono_pen.item()) >= 0.0


def test_leak_free_temporal_and_spatial_splits() -> None:
    cfg = load_config()
    rows = []
    for cl, prefix in [("Delhi-NCR", "d"), ("Nagpur", "n"), ("Chennai", "c")]:
        for s in range(4):
            for yr in [2022, 2023, 2024, 2025]:
                rows.append(
                    {
                        "station_id": f"{prefix}_{s}",
                        "cluster": cl,
                        "year": yr,
                        "hour": 12,
                        "dayofyear": 15,
                        "dayofweek": 2,
                        "pm25": 60.0 + s,
                        "ws": 1.5,
                        "rh": 55.0,
                        "at": 22.0,
                        "sr": 200.0,
                        "no2": 30.0,
                        "so2": 10.0,
                        "co": 1.0,
                        "ozone": 35.0,
                    }
                )
    panel = add_engineered_features(pd.DataFrame(rows))

    t_split = build_temporal_split(panel, cfg)
    assert t_split.train["year"].max() <= 2023
    assert set(t_split.val["year"].unique()) == {2024}
    assert set(t_split.test["year"].unique()) == {2025}

    s_split = build_spatial_split(panel, cfg, seed=42)
    assert set(s_split.train["station_id"]).isdisjoint(s_split.val["station_id"])
    assert set(s_split.train["station_id"]).isdisjoint(s_split.test["station_id"])
    assert set(s_split.val["station_id"]).isdisjoint(s_split.test["station_id"])

    # Preprocessor fits only on train and transforms test without NaNs
    prep = LeakFreePreprocessor.fit(t_split.train)
    x_te = prep.transform_raw(t_split.test)
    assert x_te.shape == (len(t_split.test), len(FEATURE_NAMES))
    assert not np.isnan(x_te).any()


def test_evaluate_predictions_grap_iv_metrics() -> None:
    y_true = np.array([30.0, 80.0, 260.0, 310.0, 120.0])
    y_pred = np.array([35.0, 75.0, 270.0, 240.0, 115.0])
    m = evaluate_predictions(y_true, y_pred, grap_iv_threshold=250.0)
    assert m["neg_violation_pct"] == 0.0
    assert 0.0 <= m["grap_iv_recall"] <= 1.0
    assert m["grap_iv_recall"] == 0.5


def test_dual_optimizer_param_groups_separates_physics_and_mlp() -> None:
    x = _dummy_features(64, seed=3)
    mean = torch.from_numpy(x.mean(axis=0))
    std = torch.from_numpy(np.maximum(x.std(axis=0), 1e-3))
    model = PravaahPINN(mean, std, hidden_dims=[32, 16], dropout=0.0)
    groups = build_optimizer_param_groups(model, lr_nn=1e-3, lr_phys=5e-3, weight_decay=1e-4)
    assert len(groups) == 2
    assert groups[0]["lr"] == 5e-3 and groups[0]["weight_decay"] == 0.0
    assert groups[1]["lr"] == 1e-3 and groups[1]["weight_decay"] == 1e-4
